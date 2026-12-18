"""Shared training loop for the CharCNN and Transformer models.

Protocol:
* weights fitted on FIT only;
* after every epoch: metrics on FIT (training curve) and DEV_SEL (selection curve);
* checkpoint selection & early stopping use DEV_SEL multi-label macro-F1 at the DEV_SEL-best GLOBAL
  threshold (grid 0.10-0.90; ties -> lower DEV_SEL loss); the best weights are restored at the end.
  (Protocol v2. v1 used macro-F1 at a fixed 0.5 threshold, which stopped an unweighted CharCNN
  while its loss was still falling because uncalibrated probabilities rarely exceed 0.5; the v1
  attempt is archived in logs/protocol_v1_abandoned.) The final operating thresholds are NOT these:
  they are fitted later on DEV_CAL;
* after training, raw logits are saved for DEV_SEL and DEV_CAL only. Official-validation
  logits are NOT produced here; they are created later, only for frozen finalists.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn import metrics as skm

from .. import config
from . import p2config as C
from .models import CharCNN, CharVocab, JointTransformer, count_parameters, joint_loss
from .textprep import preprocess_many


@dataclass
class RunConfig:
    name: str
    arch: str                         # "charcnn" | "transformer"
    hf_key: str | None = None         # "xlmr" | "muril"
    preprocessing: str = "E0"
    seed: int = 42
    max_len: int = 192                # tokens (transformer) / characters (charcnn, set from data)
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    batch_size: int = 16
    grad_accum: int = 1
    max_epochs: int = 8
    patience: int = 2
    dropout: float = 0.1
    pos_weight: str = "none"          # "none" | "sqrt" | "full"
    w_bin: float = 1.0
    w_ml: float = 1.0
    clip_norm: float = 1.0
    bf16: bool = True
    eval_batch_size: int = 64
    extra: dict = field(default_factory=dict)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_pos_weight(y_ml: np.ndarray, mode: str):
    if mode == "none":
        return None
    pos = y_ml.sum(0)
    neg = len(y_ml) - pos
    w = neg / np.maximum(pos, 1)
    if mode == "sqrt":
        w = np.sqrt(w)
    elif mode != "full":
        raise ValueError(mode)
    return torch.tensor(w, dtype=torch.float32)


# ------------------------------------------------------------------------------------------
# Encoding
# ------------------------------------------------------------------------------------------
class Encoder:
    """Turns raw Banglish text into id sequences (tokenizer or character vocabulary)."""

    def __init__(self, cfg: RunConfig, fit_texts=None, tokenizer=None, vocab=None):
        self.cfg = cfg
        if cfg.arch == "transformer":
            if tokenizer is None:
                from .tokenization import load_tokenizer
                tokenizer = load_tokenizer(cfg.hf_key)
            self.tok = tokenizer
            self.pad_id = tokenizer.pad_token_id
        else:
            self.vocab = vocab or CharVocab.build(preprocess_many(fit_texts, cfg.preprocessing))
            self.pad_id = 0

    def encode(self, texts) -> list[list[int]]:
        texts = preprocess_many(texts, self.cfg.preprocessing)
        if self.cfg.arch == "transformer":
            return self.tok(texts, truncation=True, max_length=self.cfg.max_len)["input_ids"]
        return [self.vocab.encode(t, self.cfg.max_len) for t in texts]


def collate(seqs: list[list[int]], pad_id: int, device):
    """Dynamic padding: pad only to the longest sequence in this batch."""
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)


@torch.no_grad()
def predict_logits(model, seqs, pad_id, device, batch_size=64, bf16=True):
    model.eval()
    order = np.argsort([len(s) for s in seqs])          # length-sorted for speed, then un-sorted
    out_b = np.zeros(len(seqs), dtype=np.float32)
    out_m = np.zeros((len(seqs), model.multilabel_head.out_features), dtype=np.float32)
    use_amp = bf16 and device.type == "cuda"
    for i in range(0, len(seqs), batch_size):
        idx = order[i: i + batch_size]
        ids, mask = collate([seqs[j] for j in idx], pad_id, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            b, m = model(ids, mask)
        out_b[idx] = b.float().cpu().numpy()
        out_m[idx] = m.float().cpu().numpy()
    return out_b, out_m


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def quick_metrics(y_bin, y_ml, lb, lm) -> dict:
    pb, pm = sigmoid(lb), sigmoid(lm)
    bce_b = float(skm.log_loss(y_bin, np.clip(pb, 1e-7, 1 - 1e-7), labels=[0, 1]))
    bce_m = float(np.mean([skm.log_loss(y_ml[:, j], np.clip(pm[:, j], 1e-7, 1 - 1e-7), labels=[0, 1])
                           for j in range(y_ml.shape[1])]))
    return {
        "loss_binary": bce_b, "loss_multilabel": bce_m, "loss": bce_b + bce_m,
        "binary_macro_f1": float(skm.f1_score(y_bin, pb >= 0.5, average="macro", zero_division=0)),
        "binary_roc_auc": float(skm.roc_auc_score(y_bin, pb)),
        "ml_macro_f1": float(skm.f1_score(y_ml, pm >= 0.5, average="macro", zero_division=0)),
        "ml_macro_f1_bestglobal": float(max(skm.f1_score(y_ml, pm >= t, average="macro", zero_division=0)
                                            for t in C.THRESHOLD_GRID)),
        "ml_micro_f1": float(skm.f1_score(y_ml, pm >= 0.5, average="micro", zero_division=0)),
        "ml_macro_ap": float(np.mean([skm.average_precision_score(y_ml[:, j], pm[:, j])
                                      for j in range(y_ml.shape[1])])),
        **{f"f1_{lab}": float(skm.f1_score(y_ml[:, j], pm[:, j] >= 0.5, zero_division=0))
           for j, lab in enumerate(config.TOXIC_LABELS)},
    }


# ------------------------------------------------------------------------------------------
# Building
# ------------------------------------------------------------------------------------------
def build_model(cfg: RunConfig, encoder: Encoder):
    if cfg.arch == "charcnn":
        return CharCNN(len(encoder.vocab), dropout=cfg.dropout, **cfg.extra.get("charcnn", {}))
    from .tokenization import CANDIDATES
    spec = CANDIDATES[cfg.hf_key]
    return JointTransformer(spec["hf_id"], spec["revision"], dropout=cfg.dropout,
                            gradient_checkpointing=cfg.extra.get("gradient_checkpointing", False))


def _optimizer(model, cfg: RunConfig):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if (p.ndim == 1 or "LayerNorm" in n or "layer_norm" in n) else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)


def _scheduler(opt, total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


# ------------------------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------------------------
def train_run(cfg: RunConfig, d: dict, log=print, resume: bool = True) -> dict:
    """Trains one configuration. ``d`` is data.load_all(). Returns a result dictionary."""
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available - refusing to silently train on CPU")
    set_seed(cfg.seed)
    fit, dsel, dcal = d["fit"], d["dev_sel"], d["dev_cal"]
    assert set(fit["role"]) == {"fit"} and set(dsel["role"]) == {"dev_sel"} and set(dcal["role"]) == {"dev_cal"}
    enc = Encoder(cfg, fit_texts=fit[C.TEXT].tolist())          # char vocab from FIT only
    X = {k: enc.encode(df[C.TEXT].tolist()) for k, df in (("fit", fit), ("dev_sel", dsel), ("dev_cal", dcal))}
    Yb = {k: df[C.BINARY].values.astype(np.float32) for k, df in (("fit", fit), ("dev_sel", dsel), ("dev_cal", dcal))}
    Ym = {k: df[C.LABELS].values.astype(np.float32) for k, df in (("fit", fit), ("dev_sel", dsel), ("dev_cal", dcal))}

    model = build_model(cfg, enc).to(device)
    assert all(p.is_cuda for p in model.parameters()), "model parameters are not on the GPU"
    n_total, n_train = count_parameters(model)
    pw = compute_pos_weight(Ym["fit"], cfg.pos_weight)
    pw_dev = pw.to(device) if pw is not None else None

    steps_per_epoch = math.ceil(len(X["fit"]) / (cfg.batch_size * cfg.grad_accum))
    total_steps = steps_per_epoch * cfg.max_epochs
    opt = _optimizer(model, cfg)
    sched = _scheduler(opt, total_steps, int(cfg.warmup_ratio * total_steps))

    ck_dir = C.CHECKPOINTS / cfg.name
    ck_dir.mkdir(parents=True, exist_ok=True)
    state_path = ck_dir / "last.pt"
    history, start_epoch = [], 0
    best = {"score": -1.0, "loss": float("inf"), "epoch": -1, "state": None}
    bad_epochs = 0
    if resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        if st["cfg"] == asdict(cfg):
            model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
            history, start_epoch, bad_epochs = st["history"], st["epoch"] + 1, st["bad_epochs"]
            best = {**st["best_meta"], "state": torch.load(ck_dir / "best.pt", map_location="cpu", weights_only=True)}
            random.setstate(st["rng"]["py"]); np.random.set_state(st["rng"]["np"])
            torch.set_rng_state(st["rng"]["torch"]); torch.cuda.set_rng_state(st["rng"]["cuda"])
            log(f"[{cfg.name}] resumed from epoch {st['epoch']}")

    use_amp = cfg.bf16 and cfg.arch == "transformer"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    for _ in range(start_epoch):            # keep the batch order identical after resumption
        rng.permutation(len(X["fit"]))
    stopped_early = False
    for epoch in range(start_epoch, cfg.max_epochs):
        model.train()
        t0 = time.perf_counter()
        perm = rng.permutation(len(X["fit"]))
        run_loss, n_b = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for bi, i in enumerate(range(0, len(perm), cfg.batch_size)):
            idx = perm[i: i + cfg.batch_size]
            ids, mask = collate([X["fit"][j] for j in idx], enc.pad_id, device)
            yb = torch.tensor(Yb["fit"][idx], device=device)
            ym = torch.tensor(Ym["fit"][idx], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                lb, lm = model(ids, mask)
            loss, _, _ = joint_loss(lb, lm, yb, ym, pw_dev, cfg.w_bin, cfg.w_ml)
            (loss / cfg.grad_accum).backward()
            if (bi + 1) % cfg.grad_accum == 0 or i + cfg.batch_size >= len(perm):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            run_loss += loss.item(); n_b += 1
        train_secs = time.perf_counter() - t0
        row = {"epoch": epoch + 1, "train_objective": run_loss / n_b, "epoch_seconds": train_secs,
               "lr_end": sched.get_last_lr()[0]}
        for split in ("fit", "dev_sel"):
            lb_, lm_ = predict_logits(model, X[split], enc.pad_id, device, cfg.eval_batch_size, use_amp)
            for k, v in quick_metrics(Yb[split], Ym[split], lb_, lm_).items():
                row[f"{split}_{k}"] = v
        history.append(row)
        score, dloss = row["dev_sel_ml_macro_f1_bestglobal"], row["dev_sel_loss"]
        improved = score > best["score"] + 1e-9 or (abs(score - best["score"]) <= 1e-9 and dloss < best["loss"])
        if improved:
            best = {"score": score, "loss": dloss, "epoch": epoch + 1,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            torch.save(best["state"], ck_dir / "best.pt")
            bad_epochs = 0
        else:
            bad_epochs += 1
        log(f"[{cfg.name}] epoch {epoch + 1}: obj {row['train_objective']:.4f} | fit mlF1 {row['fit_ml_macro_f1']:.3f} "
            f"| dev_sel loss {dloss:.4f} binF1 {row['dev_sel_binary_macro_f1']:.3f} mlF1@.5 {row['dev_sel_ml_macro_f1']:.3f} mlF1@g {score:.3f} "
            f"AP {row['dev_sel_ml_macro_ap']:.3f} | {train_secs:.0f}s{' *' if improved else ''}")
        torch.save({"cfg": asdict(cfg), "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch, "history": history, "bad_epochs": bad_epochs,
                    "best_meta": {k: v for k, v in best.items() if k != "state"},
                    "rng": {"py": random.getstate(), "np": np.random.get_state(),
                            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}}, state_path)
        if bad_epochs >= cfg.patience:
            stopped_early = epoch + 1 < cfg.max_epochs
            break
    train_seconds = time.perf_counter() - t_start
    peak_mib = torch.cuda.max_memory_allocated() / 2**20

    model.load_state_dict(best["state"])            # best-checkpoint restoration
    logits = {}
    t0 = time.perf_counter()
    for split in ("dev_sel", "dev_cal"):
        logits[split] = predict_logits(model, X[split], enc.pad_id, device, cfg.eval_batch_size, use_amp)
    infer_secs = (time.perf_counter() - t0) / (len(X["dev_sel"]) + len(X["dev_cal"]))
    final = {split: quick_metrics(Yb[split], Ym[split], *logits[split]) for split in logits}

    result = {"config": asdict(cfg), "best_epoch": best["epoch"], "epochs_run": len(history),
              "stopped_early": stopped_early, "train_seconds": train_seconds, "peak_gpu_mib": peak_mib,
              "gpu_inference_seconds_per_comment": infer_secs, "n_params_total": n_total,
              "n_params_trainable": n_train, "pos_weight": None if pw is None else pw.tolist(),
              "n_fit": len(X["fit"]), "dev_sel_final": final["dev_sel"], "dev_cal_final": final["dev_cal"],
              "status": "completed"}
    if cfg.arch == "charcnn":
        result["char_vocab_size"] = len(enc.vocab)
    save_run(cfg, model, enc, history, logits, d, result)
    # Large optimiser state is only needed to resume an interrupted run.
    for p in (state_path, ck_dir / "best.pt"):
        p.unlink(missing_ok=True)
    return result


def save_run(cfg, model, enc, history, logits, d, result):
    from safetensors.torch import save_file
    out = C.MODELS / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))
    arch_cfg = {"arch": cfg.arch, "model_config": model.config, "preprocessing": cfg.preprocessing,
                "max_len": cfg.max_len, "labels": C.LABELS, "binary_target": C.BINARY,
                "binary_definition": "1 if any of the nine toxic labels is 1",
                "text_input": C.TEXT, "split_fingerprint": C.SPLIT_FINGERPRINT,
                "train_config": asdict(cfg), "seed": cfg.seed, "model_version": f"modelA-{cfg.name}",
                "torch": torch.__version__}
    if cfg.arch == "transformer":
        import transformers
        arch_cfg["transformers"] = transformers.__version__
        enc.tok.save_pretrained(out / "tokenizer")
    else:
        (out / "char_vocab.json").write_text(enc.vocab.to_json(), encoding="utf-8")
    (out / "model_config.json").write_text(json.dumps(arch_cfg, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(history).to_csv(C.METRICS / f"history__{cfg.name}.csv", index=False)
    pdir = C.PREDICTIONS / cfg.name
    pdir.mkdir(parents=True, exist_ok=True)
    for split, (lb, lm) in logits.items():
        np.savez(pdir / f"{split}_logits.npz", pair_id=d[split]["pair_id"].values.astype(str), binary=lb, multilabel=lm)
    (C.METRICS / f"run__{cfg.name}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
