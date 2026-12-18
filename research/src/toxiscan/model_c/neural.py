"""Model C neural training (CUDA only), adapted from Model B's verified loop (Model B's module is not modified).

Re-used read-only: Model B ``training.Encoder`` (preprocessing + tokeniser / char vocabulary), ``build_model``
(CharCNN or JointEncoder with 1 binary + 9 category heads), optimiser/scheduler factories, ``predict_logits``;
Model A ``collate`` (dynamic padding) and ``joint_loss`` (BCEWithLogits on LOGITS).

Model C specifics (dev_protocol.json "neural"):
* condition T3 (both instances of every FIT pair), T1 (Banglish only), T2 (Bangla only), T4 (one instance per pair,
  script-balanced). An epoch is ALWAYS 11,306 sampled instances: T1/T2/T4 make 2 passes over their 5,653 instances,
  so every XLM-R run has the same updates per epoch, LR schedule and evaluation points;
* epoch selection = DEV_SEL balanced-script ML macro-F1 at the best single global threshold (ties -> lower loss);
* optional paired-consistency term (pair batches; FIT pairs only; alignment-suspect pairs excluded from the term);
* every epoch asserts that parameters and input tensors are on CUDA; no CPU fallback.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn import metrics as skm

from ..model_b import training as TB
from ..phase2.models import joint_loss
from ..phase2.train import collate
from . import cfg as C
from . import data as D
from . import declog as L

GRID = [round(0.10 + 0.05 * i, 2) for i in range(17)]
EPOCH_INSTANCES = 11306


@dataclass
class MCRunConfig:
    name: str
    arch: str                          # charcnn | transformer
    hf_key: str | None = None
    condition: str = "T3"              # T1 | T2 | T3 | T4
    prep: str = "P1"
    emoji: str = "E0"
    seed: int = 42
    max_len: int = 128
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    batch_size: int = 16
    grad_accum: int = 1
    max_epochs: int = 10
    patience: int = 3
    dropout: float = 0.1
    pos_weight: str = "none"
    w_bin: float = 1.0
    w_ml: float = 1.0
    clip_norm: float = 1.0
    bf16: bool = True
    eval_batch_size: int = 64
    consistency_lambda: float = 0.0
    fit_eval_n: int = 2000
    run_id: str = ""
    extra: dict = field(default_factory=dict)


def recipe(run_id: str) -> MCRunConfig:
    tok = json.loads((C.TOKENIZATION / "tokenizer_decisions.json").read_text(encoding="utf-8"))
    xl = dict(arch="transformer", hf_key="xlmr", max_len=tok["xlmr_max_len"], run_id=run_id)
    table = {
        "R1": MCRunConfig(name="mc_charcnn_T3_pw-sqrt_s42", arch="charcnn", condition="T3", max_len=tok["charcnn_max_len"],
                          lr=2e-3, warmup_ratio=0.05, batch_size=64, max_epochs=40, patience=6, dropout=0.4,
                          pos_weight="sqrt", bf16=False, eval_batch_size=256, run_id=run_id),
        "R2": MCRunConfig(name="mc_xlmr_T3_s42", condition="T3", **xl),
        "R4": MCRunConfig(name="mc_xlmr_T1_s42", condition="T1", **xl),
        "R5": MCRunConfig(name="mc_xlmr_T2_s42", condition="T2", **xl),
        "R6": MCRunConfig(name="mc_xlmr_T4_s42", condition="T4", **xl),
        "R7cons": MCRunConfig(name="mc_xlmr_T3_cons0.5_s42", condition="T3", consistency_lambda=0.5, **xl),
        "R7pw": MCRunConfig(name="mc_xlmr_T3_pw-sqrt_s42", condition="T3", pos_weight="sqrt", **xl),
        "R8": MCRunConfig(name="mc_xlmr_T3_s17", condition="T3", seed=17, **xl),
    }
    return table[run_id]


# ------------------------------------------------------------------------------------------ data
def fitting_instances(d: dict, cond: str) -> pd.DataFrame:
    fit = d["fit"]
    if cond == "T3":
        return fit
    if cond == "T1":
        return fit[fit.script == "banglish"].reset_index(drop=True)
    if cond == "T2":
        return fit[fit.script == "bangla"].reset_index(drop=True)
    if cond == "T4":
        from .classical import t4_assignment
        t4 = t4_assignment(d["pairs_train"])
        return fit[t4.loc[fit.pair_id].values == fit.script.values].reset_index(drop=True)
    raise ValueError(cond)


def balanced_bestglobal(Y, P, script) -> tuple[float, float, dict]:
    best, bt, per = -1.0, 0.5, {}
    for t in GRID:
        f = {s: skm.f1_score(Y[script == s], P[script == s] >= t, average="macro", zero_division=0) for s in C.SCRIPTS}
        v = (f["banglish"] + f["bangla"]) / 2
        if v > best + 1e-12:
            best, bt, per = v, t, f
    return float(best), float(bt), per


def epoch_metrics(yb, Ym, lb, lm, script) -> dict:
    pb, pm = 1 / (1 + np.exp(-lb.astype(np.float64))), 1 / (1 + np.exp(-lm.astype(np.float64)))
    q = TB.quick_metrics(yb, Ym, lb, lm)
    r = {k: q[k] for k in ("loss", "loss_binary", "loss_multilabel", "binary_macro_f1", "ml_macro_f1", "ml_macro_ap",
                           "ml_macro_f1_bestglobal")}
    for s in C.SCRIPTS:
        m = script == s
        if m.any():
            r[f"ml_macro_f1_{s}"] = float(skm.f1_score(Ym[m], pm[m] >= 0.5, average="macro", zero_division=0))
            r[f"binary_macro_f1_{s}"] = float(skm.f1_score(yb[m], pb[m] >= 0.5, average="macro", zero_division=0))
    if set(np.unique(script)) == set(C.SCRIPTS):
        r["ml_balanced_bestglobal"], r["bestglobal_t"], per = balanced_bestglobal(Ym, pm, script)
        r.update({f"ml_bestglobal_{s}": v for s, v in per.items()})
        r["binary_disagreement_pairs"] = None
    return r


def pair_disagreement(df: pd.DataFrame, lb: np.ndarray) -> dict:
    p = pd.Series(1 / (1 + np.exp(-lb.astype(np.float64))), index=df.index)
    w = pd.DataFrame({"pair": df.pair_id.values, "script": df.script.values, "p": p.values}).pivot(index="pair", columns="script", values="p")
    return {"binary_decision_disagreement": float(((w.banglish >= 0.5) != (w.bangla >= 0.5)).mean()),
            "mean_abs_dp_binary": float((w.banglish - w.bangla).abs().mean())}


# ------------------------------------------------------------------------------------------ training
def train_run(cfg: MCRunConfig, log=print) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available - refusing to train on CPU")
    device = torch.device("cuda")
    TB.set_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    d = D.load()
    fit_all, dsel, dcal = d["fit"], d["dev_sel"], d["dev_cal"]
    for df in (fit_all, dsel, dcal):
        assert "test" not in set(df.partition) and "validation" not in set(df.partition)
    assert set(fit_all.role) == {"fit"} and set(dsel.role) == {"dev_sel"} and set(dcal.role) == {"dev_cal"}
    fit = fitting_instances(d, cfg.condition)
    passes = max(1, round(EPOCH_INSTANCES / len(fit)))
    smoke = int(cfg.extra.get("smoke_n", 0))
    if smoke:                                   # code-path check only: tiny subsets, nothing saved
        keep = pd.Series(fit.pair_id.unique()).sample(smoke // 2, random_state=0)
        fit = fit[fit.pair_id.isin(set(keep))].reset_index(drop=True)
        dsel, dcal = dsel.head(64).reset_index(drop=True), dcal.head(64).reset_index(drop=True)
        d = {**d, "dev_sel": dsel, "dev_cal": dcal}
    enc = TB.Encoder(cfg, fit_texts=fit.text.tolist())
    rng = np.random.default_rng(cfg.seed)
    fe_idx = np.sort(rng.choice(len(fit), size=min(cfg.fit_eval_n, len(fit)), replace=False))
    fit_eval = fit.iloc[fe_idx].reset_index(drop=True)
    splits = {"fit": fit, "fit_eval": fit_eval, "dev_sel": dsel, "dev_cal": dcal}
    X = {k: enc.encode(v.text.tolist()) for k, v in splits.items()}
    trunc = {k: {s: enc.n_truncated(v[v.script == s].text.tolist()) for s in C.SCRIPTS if (v.script == s).any()}
             for k, v in splits.items() if k != "fit_eval"}
    Yb = {k: v[C.BINARY].values.astype(np.float32) for k, v in splits.items()}
    Ym = {k: v[C.LABELS].values.astype(np.float32) for k, v in splits.items()}
    lens = np.array([len(x) for x in X["fit"]])
    model = TB.build_model(cfg, enc).to(device)
    assert all(p.is_cuda for p in model.parameters()), "model parameters are not on the GPU"
    n_total = sum(p.numel() for p in model.parameters())
    pw = TB.compute_pos_weight(Ym["fit"], cfg.pos_weight)
    pw_dev = pw.to(device) if pw is not None else None
    # epoch order
    if cfg.consistency_lambda > 0:
        assert cfg.condition == "T3"
        pairs = fit.pair_id.values
        pos = {s: pd.Series(np.flatnonzero(fit.script.values == s), index=pairs[fit.script.values == s]) for s in C.SCRIPTS}
        pair_ids = np.array(sorted(set(pairs)))
        suspect = set(fit[fit.flag_alignment_suspect].pair_id)
        n_steps = math.ceil(len(pair_ids) / (cfg.batch_size // 2))
    else:
        n_steps = math.ceil(len(fit) * passes / cfg.batch_size)
    total = n_steps * cfg.max_epochs // cfg.grad_accum
    opt = TB._optimizer(model, cfg)
    sched = TB._scheduler(opt, total, int(cfg.warmup_ratio * total))
    use_amp = cfg.bf16 and cfg.arch == "transformer"
    history, best, bad = [], {"score": -1.0, "loss": float("inf"), "epoch": -1, "state": None}, 0
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    device_checks, updates, tokens_seen, stopped_early = [], 0, 0, False
    for epoch in range(cfg.max_epochs):
        model.train()
        t0 = time.perf_counter()
        if cfg.consistency_lambda > 0:
            perm_p = rng.permutation(pair_ids)
            h = cfg.batch_size // 2
            batches = [np.concatenate([pos["banglish"].loc[perm_p[i:i + h]].values, pos["bangla"].loc[perm_p[i:i + h]].values])
                       for i in range(0, len(perm_p), h)]
        else:
            order = np.concatenate([rng.permutation(len(fit)) for _ in range(passes)])
            batches = [order[i:i + cfg.batch_size] for i in range(0, len(order), cfg.batch_size)]
        run_loss = run_cons = 0.0
        opt.zero_grad(set_to_none=True)
        for bi, idx in enumerate(batches):
            ids, mask = collate([X["fit"][j] for j in idx], enc.pad_id, device)
            yb = torch.tensor(Yb["fit"][idx], device=device)
            ym = torch.tensor(Ym["fit"][idx], device=device)
            if bi == 0:
                chk = {"epoch": epoch + 1, "input_ids": str(ids.device), "mask": str(mask.device), "y": str(yb.device),
                       "param": str(next(model.parameters()).device)}
                assert ids.is_cuda and mask.is_cuda and yb.is_cuda and ym.is_cuda and next(model.parameters()).is_cuda, chk
                device_checks.append(chk)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                lb, lm = model(ids, mask)
            loss, _, _ = joint_loss(lb, lm, yb, ym, pw_dev, cfg.w_bin, cfg.w_ml)       # inputs are LOGITS
            if cfg.consistency_lambda > 0:
                h = len(idx) // 2
                pr = torch.sigmoid(torch.cat([lb.float()[:, None], lm.float()], 1))
                keep = torch.tensor([fit.pair_id.values[j] not in suspect for j in idx[:h]], device=device)
                if keep.any():
                    cons = ((pr[:h] - pr[h:]) ** 2).mean(1)[keep].mean()
                    loss = loss + cfg.consistency_lambda * cons
                    run_cons += cons.item()
            (loss / cfg.grad_accum).backward()
            if (bi + 1) % cfg.grad_accum == 0 or bi == len(batches) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                updates += 1
            tokens_seen += int(lens[idx].sum())
            run_loss += loss.item()
        secs = time.perf_counter() - t0
        row = {"epoch": epoch + 1, "train_objective": run_loss / len(batches), "consistency_term": run_cons / len(batches),
               "epoch_seconds": secs, "lr_end": sched.get_last_lr()[0], "updates_cumulative": updates,
               "tokens_seen_cumulative": tokens_seen, "instances_seen_cumulative": int(sum(len(b) for b in batches) * (epoch + 1))}
        for split in ("fit_eval", "dev_sel"):
            lb_, lm_ = TB.predict_logits(model, X[split], enc.pad_id, device, cfg.eval_batch_size, use_amp)
            for k, v in epoch_metrics(Yb[split], Ym[split], lb_, lm_, splits[split].script.values).items():
                row[f"{split}_{k}"] = v
            if split == "dev_sel":
                row.update({f"dev_sel_{k}": v for k, v in pair_disagreement(dsel, lb_).items()})
        row["peak_gpu_mib_so_far"] = torch.cuda.max_memory_allocated() / 2**20
        history.append(row)
        score, dloss = row["dev_sel_ml_balanced_bestglobal"], row["dev_sel_loss"]
        improved = score > best["score"] + 1e-9 or (abs(score - best["score"]) <= 1e-9 and dloss < best["loss"])
        if improved:
            best = {"score": score, "loss": dloss, "epoch": epoch + 1, "updates": updates, "tokens": tokens_seen,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
        log(f"[{cfg.run_id} {cfg.name}] ep {epoch + 1}: obj {row['train_objective']:.4f} | dev_sel loss {dloss:.4f} "
            f"binF1 {row['dev_sel_binary_macro_f1']:.3f} mlF1 bl {row['dev_sel_ml_macro_f1_banglish']:.3f} "
            f"bn {row['dev_sel_ml_macro_f1_bangla']:.3f} | balanced@g {score:.4f} | disagree {row['dev_sel_binary_decision_disagreement']:.3f} "
            f"| {secs:.0f}s{' *' if improved else ''}")
        if bad >= cfg.patience:
            stopped_early = epoch + 1 < cfg.max_epochs
            break
    train_seconds = time.perf_counter() - t_start
    peak = torch.cuda.max_memory_allocated() / 2**20
    model.load_state_dict(best["state"])
    logits = {s: TB.predict_logits(model, X[s], enc.pad_id, device, cfg.eval_batch_size, use_amp) for s in ("dev_sel", "dev_cal")}
    sel_final = epoch_metrics(Yb["dev_sel"], Ym["dev_sel"], *logits["dev_sel"], dsel.script.values)
    exposure = {"condition": cfg.condition, "unique_source_pairs": int(fit.pair_id.nunique()), "text_instances": int(len(fit)),
                "instances_by_script": fit.script.value_counts().to_dict(), "passes_per_epoch": passes,
                "updates_per_epoch": n_steps // cfg.grad_accum, "effective_batch_size": cfg.batch_size * cfg.grad_accum,
                "epochs_run": len(history), "selected_epoch": best["epoch"], "updates_to_selected_epoch": best["updates"],
                "updates_total": updates, "tokens_seen_to_selected_epoch": best["tokens"], "tokens_seen_total": tokens_seen,
                "mean_tokens_per_instance": float(lens.mean())}
    result = {"run_id": cfg.run_id, "config": asdict(cfg), "best_epoch": best["epoch"], "epochs_run": len(history),
              "stopped_early": stopped_early, "train_seconds": train_seconds, "peak_gpu_mib": peak, "n_params_total": n_total,
              "pos_weight": None if pw is None else pw.tolist(), "exposure": exposure, "truncated_instances": trunc,
              "device_checks": device_checks, "dev_sel_final_gpu": sel_final,
              "dev_sel_disagreement_final": pair_disagreement(dsel, logits["dev_sel"][0]),
              "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "status": "completed"}
    if cfg.arch == "charcnn":
        result["char_vocab_size"] = len(enc.vocab)
    if smoke:
        result["status"] = "smoke_test_not_saved"
        del model, opt
        torch.cuda.empty_cache()
        return result
    save_run(cfg, model, enc, history, logits, d, result)
    del model, opt
    torch.cuda.empty_cache()
    return result


def save_run(cfg, model, enc, history, logits, d, result):
    from safetensors.torch import save_file
    out = C.CHECKPOINTS / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))
    arch_cfg = {"arch": cfg.arch, "model_config": model.config, "prep": cfg.prep, "emoji": cfg.emoji, "max_len": cfg.max_len,
                "labels": C.LABELS, "binary_target": C.BINARY, "binary_definition": "1 if any of the nine toxic labels is 1",
                "text_input": "one text instance (any script)", "condition": cfg.condition,
                "split_fingerprint": C.SPLIT_FINGERPRINT, "train_config": asdict(cfg), "seed": cfg.seed,
                "model_version": f"modelC-{cfg.name}", "torch": torch.__version__,
                "fitting_data": f"FIT condition {cfg.condition} ({result['exposure']['text_instances']} instances / "
                                f"{result['exposure']['unique_source_pairs']} pairs)",
                "selection_data": "DEV_SEL (1,444 instances / 722 pairs)", "calibration_data": "DEV_CAL (CPU fp32 logits)"}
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
        np.savez(pdir / f"{split}_logits_gpu_train_precision.npz", instance_id=np.asarray(d[split].instance_id.values, dtype="U"),
                 binary=lb, multilabel=lm)
    (C.METRICS / f"run__{cfg.name}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
