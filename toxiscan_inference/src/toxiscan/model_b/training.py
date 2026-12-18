"""Model B neural training loop (adapted from Model A's verified loop; Model A's module is not modified).

Protocol (DEV_PROTOCOL.md section 8):
* weights fitted on FIT only; CharCNN vocabulary from FIT only;
* after each epoch: FIT metrics (training curve) and DEV_SEL metrics (selection curve);
* best epoch = highest DEV_SEL multi-label macro-F1 at the DEV_SEL-best global threshold
  (ties -> lower DEV_SEL loss); early stopping with ``patience``; best weights restored;
* raw logits saved for DEV_SEL and DEV_CAL only. Official-validation logits are produced later, only for
  frozen finalists. Test data never exists in this process.
* CUDA is mandatory: the run raises instead of falling back to CPU; parameter and input tensor devices are
  asserted at the first step of every epoch.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn import metrics as skm

from ..phase2.train import collate, quick_metrics  # read-only reuse (dynamic padding, metric definitions)
from . import mb_config as C
from . import unicode_prep as U
from .neural import CharCNN, CharVocab, JointEncoder, count_parameters, joint_loss


@dataclass
class RunConfig:
    name: str
    arch: str                          # "charcnn" | "transformer"
    hf_key: str | None = None          # "xlmr" | "banglabert"
    prep: str = "P1"
    emoji: str = "E0"
    seed: int = 42
    max_len: int = 128
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    batch_size: int = 16
    grad_accum: int = 1
    max_epochs: int = 8
    patience: int = 2
    dropout: float = 0.1
    pos_weight: str = "none"           # "none" | "sqrt"
    w_bin: float = 1.0
    w_ml: float = 1.0
    clip_norm: float = 1.0
    bf16: bool = True
    eval_batch_size: int = 64
    extra: dict = field(default_factory=dict)


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def compute_pos_weight(y_ml: np.ndarray, mode: str):
    if mode == "none":
        return None
    pos = y_ml.sum(0)
    w = (len(y_ml) - pos) / np.maximum(pos, 1)
    if mode == "sqrt":
        w = np.sqrt(w)
    else:
        raise ValueError(mode)
    return torch.tensor(w, dtype=torch.float32)


class Encoder:
    """Bangla text -> id sequences. Preprocessing (prep + emoji) is part of the encoder."""

    def __init__(self, cfg: RunConfig, fit_texts=None, tokenizer=None, vocab=None):
        self.cfg = cfg
        if cfg.arch == "transformer":
            if tokenizer is None:
                from .tokenization import load_tokenizer
                tokenizer = load_tokenizer(cfg.hf_key)
            self.tok = tokenizer
            self.pad_id = tokenizer.pad_token_id
        else:
            self.vocab = vocab or CharVocab.build(U.preprocess_many(fit_texts, cfg.prep, cfg.emoji))
            self.pad_id = 0

    def prep(self, texts) -> list[str]:
        return U.preprocess_many(texts, self.cfg.prep, self.cfg.emoji)

    def encode(self, texts) -> list[list[int]]:
        texts = self.prep(texts)
        if self.cfg.arch == "transformer":
            return self.tok(texts, truncation=True, max_length=self.cfg.max_len)["input_ids"]
        return [self.vocab.encode(t, self.cfg.max_len) for t in texts]

    def n_truncated(self, texts) -> int:
        texts = self.prep(texts)
        if self.cfg.arch == "transformer":
            lens = [len(x) for x in self.tok(texts, truncation=False)["input_ids"]]
        else:
            lens = [len(CharVocab.normalise(t, self.vocab.lowercase)) for t in texts]
        return int(sum(L > self.cfg.max_len for L in lens))


@torch.no_grad()
def predict_logits(model, seqs, pad_id, device, batch_size=64, amp=True):
    model.eval()
    order = np.argsort([len(s) for s in seqs])
    out_b = np.zeros(len(seqs), dtype=np.float32)
    out_m = np.zeros((len(seqs), model.multilabel_head.out_features), dtype=np.float32)
    use_amp = amp and device.type == "cuda"
    for i in range(0, len(seqs), batch_size):
        idx = order[i: i + batch_size]
        ids, mask = collate([seqs[j] for j in idx], pad_id, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            b, m = model(ids, mask)
        out_b[idx] = b.float().cpu().numpy()
        out_m[idx] = m.float().cpu().numpy()
    return out_b, out_m


def build_model(cfg: RunConfig, enc: Encoder):
    if cfg.arch == "charcnn":
        return CharCNN(len(enc.vocab), dropout=cfg.dropout, **cfg.extra.get("charcnn", {}))
    return JointEncoder(cfg.hf_key, dropout=cfg.dropout)


def _optimizer(model, cfg):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if (p.ndim == 1 or "LayerNorm" in n or "layer_norm" in n) else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)


def _scheduler(opt, total, warm):
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))


def train_run(cfg: RunConfig, d: dict, log=print) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available - refusing to train on CPU")
    device = torch.device("cuda")
    set_seed(cfg.seed)
    fit, dsel, dcal = d["fit"], d["dev_sel"], d["dev_cal"]
    assert set(fit.role) == {"fit"} and set(dsel.role) == {"dev_sel"} and set(dcal.role) == {"dev_cal"}
    for df in (fit, dsel, dcal):
        assert "test" not in set(df.partition)
    enc = Encoder(cfg, fit_texts=fit[C.TEXT].tolist())
    splits = {"fit": fit, "dev_sel": dsel, "dev_cal": dcal}
    X = {k: enc.encode(df[C.TEXT].tolist()) for k, df in splits.items()}
    trunc = {k: enc.n_truncated(df[C.TEXT].tolist()) for k, df in splits.items()}
    Yb = {k: df[C.BINARY].values.astype(np.float32) for k, df in splits.items()}
    Ym = {k: df[C.LABELS].values.astype(np.float32) for k, df in splits.items()}

    model = build_model(cfg, enc).to(device)
    assert all(p.is_cuda for p in model.parameters()), "model parameters are not on the GPU"
    n_total, n_train = count_parameters(model)
    pw = compute_pos_weight(Ym["fit"], cfg.pos_weight)
    pw_dev = pw.to(device) if pw is not None else None
    steps_per_epoch = math.ceil(len(X["fit"]) / (cfg.batch_size * cfg.grad_accum))
    total = steps_per_epoch * cfg.max_epochs
    opt = _optimizer(model, cfg)
    sched = _scheduler(opt, total, int(cfg.warmup_ratio * total))
    use_amp = cfg.bf16 and cfg.arch == "transformer"
    ck = C.CHECKPOINTS / cfg.name
    ck.mkdir(parents=True, exist_ok=True)
    history, best, bad = [], {"score": -1.0, "loss": float("inf"), "epoch": -1, "state": None}, 0
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(cfg.seed)
    t_start = time.perf_counter()
    stopped_early, device_checks = False, []
    for epoch in range(cfg.max_epochs):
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
            if bi == 0:
                chk = {"epoch": epoch + 1, "input_ids": str(ids.device), "mask": str(mask.device), "y": str(yb.device),
                       "param": str(next(model.parameters()).device)}
                assert ids.is_cuda and mask.is_cuda and yb.is_cuda and ym.is_cuda, chk
                device_checks.append(chk)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                lb, lm = model(ids, mask)
            loss, _, _ = joint_loss(lb, lm, yb, ym, pw_dev, cfg.w_bin, cfg.w_ml)     # inputs are LOGITS
            (loss / cfg.grad_accum).backward()
            if (bi + 1) % cfg.grad_accum == 0 or i + cfg.batch_size >= len(perm):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            run_loss += loss.item(); n_b += 1
        secs = time.perf_counter() - t0
        row = {"epoch": epoch + 1, "train_objective": run_loss / n_b, "epoch_seconds": secs, "lr_end": sched.get_last_lr()[0]}
        for split in ("fit", "dev_sel"):
            lb_, lm_ = predict_logits(model, X[split], enc.pad_id, device, cfg.eval_batch_size, use_amp)
            for k, v in quick_metrics(Yb[split], Ym[split], lb_, lm_).items():
                row[f"{split}_{k}"] = v
        row["peak_gpu_mib_so_far"] = torch.cuda.max_memory_allocated() / 2**20
        history.append(row)
        score, dloss = row["dev_sel_ml_macro_f1_bestglobal"], row["dev_sel_loss"]
        improved = score > best["score"] + 1e-9 or (abs(score - best["score"]) <= 1e-9 and dloss < best["loss"])
        if improved:
            best = {"score": score, "loss": dloss, "epoch": epoch + 1,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
        log(f"[{cfg.name}] ep {epoch + 1}: obj {row['train_objective']:.4f} | fit mlF1 {row['fit_ml_macro_f1']:.3f} | "
            f"dev_sel loss {dloss:.4f} binF1 {row['dev_sel_binary_macro_f1']:.3f} mlF1@.5 {row['dev_sel_ml_macro_f1']:.3f} "
            f"mlF1@g {score:.3f} AP {row['dev_sel_ml_macro_ap']:.3f} | {secs:.0f}s{' *' if improved else ''}")
        if bad >= cfg.patience:
            stopped_early = epoch + 1 < cfg.max_epochs
            break
    train_seconds = time.perf_counter() - t_start
    peak = torch.cuda.max_memory_allocated() / 2**20
    model.load_state_dict(best["state"])
    logits = {}
    t0 = time.perf_counter()
    for split in ("dev_sel", "dev_cal"):
        logits[split] = predict_logits(model, X[split], enc.pad_id, device, cfg.eval_batch_size, use_amp)
    infer = (time.perf_counter() - t0) / (len(X["dev_sel"]) + len(X["dev_cal"]))
    final = {s: quick_metrics(Yb[s], Ym[s], *logits[s]) for s in logits}
    result = {"config": asdict(cfg), "best_epoch": best["epoch"], "epochs_run": len(history),
              "stopped_early": stopped_early, "train_seconds": train_seconds, "peak_gpu_mib": peak,
              "gpu_inference_seconds_per_comment": infer, "n_params_total": n_total, "n_params_trainable": n_train,
              "pos_weight": None if pw is None else pw.tolist(), "n_fit": len(X["fit"]),
              "n_dev_sel": len(X["dev_sel"]), "n_dev_cal": len(X["dev_cal"]), "truncated_comments": trunc,
              "device_checks": device_checks, "dev_sel_final": final["dev_sel"], "dev_cal_final": final["dev_cal"],
              "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "status": "completed"}
    if cfg.arch == "charcnn":
        result["char_vocab_size"] = len(enc.vocab)
    save_run(cfg, model, enc, history, logits, d, result)
    del model, opt
    torch.cuda.empty_cache()
    return result


def save_run(cfg, model, enc, history, logits, d, result):
    from safetensors.torch import save_file
    out = C.MODELS / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))
    arch_cfg = {"arch": cfg.arch, "model_config": model.config, "prep": cfg.prep, "emoji": cfg.emoji,
                "max_len": cfg.max_len, "labels": C.LABELS, "binary_target": C.BINARY,
                "binary_definition": "1 if any of the nine toxic labels is 1", "text_input": C.TEXT,
                "split_fingerprint": C.SPLIT_FINGERPRINT, "train_config": asdict(cfg), "seed": cfg.seed,
                "model_version": f"modelB-{cfg.name}", "torch": torch.__version__,
                "fitting_data": "FIT (5,653)", "selection_data": "DEV_SEL (722)", "calibration_data": "DEV_CAL (717)",
                "truncation_policy": f"inputs longer than {cfg.max_len} {'tokens' if cfg.arch == 'transformer' else 'characters'} are truncated (counted in run json)"}
    if cfg.arch == "transformer":
        import transformers
        arch_cfg["transformers"] = transformers.__version__
        enc.tok.save_pretrained(out / "tokenizer")
        model.encoder.config.save_pretrained(out / "encoder_config")
    else:
        (out / "char_vocab.json").write_text(enc.vocab.to_json(), encoding="utf-8")
    (out / "model_config.json").write_text(json.dumps(arch_cfg, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(history).to_csv(C.METRICS / f"history__{cfg.name}.csv", index=False)
    pdir = C.PREDICTIONS / cfg.name
    pdir.mkdir(parents=True, exist_ok=True)
    for split, (lb, lm) in logits.items():
        np.savez(pdir / f"{split}_logits.npz", pair_id=np.asarray(d[split]["pair_id"].values, dtype="U"), binary=lb, multilabel=lm)
    (C.METRICS / f"run__{cfg.name}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")


# ---- recipes (DEV_PROTOCOL.md s8) ------------------------------------------------------------
def charcnn_cfg(pw="none", seed=42, prep="P1", emoji="E0", max_len=300) -> RunConfig:
    return RunConfig(name=f"mb_charcnn_{prep}{emoji}_pw-{pw}_s{seed}", arch="charcnn", prep=prep, emoji=emoji,
                     seed=seed, max_len=max_len, lr=2e-3, weight_decay=0.01, warmup_ratio=0.05, batch_size=64,
                     max_epochs=40, patience=6, dropout=0.4, pos_weight=pw, bf16=False, eval_batch_size=256)


def transformer_cfg(hf_key, pw="none", seed=42, prep="P1", emoji="E0", max_len=128, lr=2e-5) -> RunConfig:
    tag = "" if lr == 2e-5 else f"_lr{lr:g}"
    return RunConfig(name=f"mb_{hf_key}_{prep}{emoji}_pw-{pw}_s{seed}{tag}", arch="transformer", hf_key=hf_key,
                     prep=prep, emoji=emoji, seed=seed, max_len=max_len, lr=lr, pos_weight=pw)
