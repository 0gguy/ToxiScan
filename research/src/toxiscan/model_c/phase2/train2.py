"""R9 / R10 neural runs (hard maximum: 2 additional full runs) using Prompt 1's verified training loop read-only.

``neural.train_run`` is called unchanged; only its ``save_run`` destination is redirected to artifacts/model_c/phase2
(Prompt 1 directories are never written). Recipes are R2's with max_epochs 16 / patience 4 (frozen protocol).
"""
from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from .. import neural as N
from . import cfg as C
from . import declog as L

BUDGET = 2
NAMES = {"R9": "mc2_xlmr_T3_ep16_s42", "R10": "mc2_xlmr_T3_ep16_s17"}


def recipe(run_id: str) -> N.MCRunConfig:
    cfg = N.recipe("R2")
    cfg.name, cfg.run_id, cfg.max_epochs, cfg.patience = NAMES[run_id], run_id, 16, 4
    cfg.seed = 42 if run_id == "R9" else 17
    return cfg


def save_run_p2(cfg, model, enc, history, logits, d, result):
    import torch
    from safetensors.torch import save_file
    out = C.CHECKPOINTS / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))
    import transformers
    arch_cfg = {"arch": cfg.arch, "model_config": model.config, "prep": cfg.prep, "emoji": cfg.emoji, "max_len": cfg.max_len,
                "labels": C.LABELS, "binary_target": C.BINARY, "binary_definition": "1 if any of the nine toxic labels is 1",
                "text_input": "one text instance (any script)", "condition": cfg.condition, "split_fingerprint": C.SPLIT_FINGERPRINT,
                "train_config": asdict(cfg), "seed": cfg.seed, "model_version": f"modelC-{cfg.name}", "torch": torch.__version__,
                "transformers": transformers.__version__,
                "fitting_data": f"FIT condition {cfg.condition} ({result['exposure']['text_instances']} instances / "
                                f"{result['exposure']['unique_source_pairs']} pairs)",
                "selection_data": "DEV_SEL (1,444 instances / 722 pairs)", "calibration_data": "DEV_CAL (CPU fp32 logits)",
                "initialisation": "original pretrained XLM-R base (pinned revision); not resumed from R2"}
    enc.tok.save_pretrained(out / "tokenizer")
    model.encoder.config.save_pretrained(out / "encoder_config")
    (out / "model_config.json").write_text(json.dumps(arch_cfg, indent=2, default=str), encoding="utf-8")
    C.METRICS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(C.METRICS / f"history__{cfg.name}.csv", index=False)
    pdir = C.PREDICTIONS / cfg.name
    pdir.mkdir(parents=True, exist_ok=True)
    for split, (lb, lm) in logits.items():
        np.savez(pdir / f"{split}_logits_gpu_train_precision.npz", instance_id=np.asarray(d[split].instance_id.values, dtype="U"),
                 binary=lb, multilabel=lm)
    (C.METRICS / f"run__{cfg.name}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")


def completed() -> dict:
    return {e["run"]: e for e in L.read("neural_runs.jsonl") if e["event"] == "completed"}


def attempted() -> list:
    return [e for e in L.read("neural_runs.jsonl") if e["event"] == "started"]


def r10_trigger() -> dict:
    """Frozen rule (dev_protocol.json neural.R10_trigger / R9_adopt), evaluated on DEV_SEL only."""
    p1 = json.loads((C.P1 / "metrics" / "run__mc_xlmr_T3_s42.json").read_text(encoding="utf-8"))["dev_sel_final_gpu"]
    r9 = json.loads((C.METRICS / f"run__{NAMES['R9']}.json").read_text(encoding="utf-8"))["dev_sel_final_gpu"]
    worst = lambda r: min(r["ml_bestglobal_banglish"], r["ml_bestglobal_bangla"])  # noqa: E731
    gain = r9["ml_balanced_bestglobal"] - p1["ml_balanced_bestglobal"]
    wd = worst(r9) - worst(p1)
    trig = bool(gain >= 0.005 and wd >= -0.005)
    return {"R2_dev_sel_balanced": p1["ml_balanced_bestglobal"], "R9_dev_sel_balanced": r9["ml_balanced_bestglobal"],
            "balanced_gain": gain, "R2_worst": worst(p1), "R9_worst": worst(r9), "worst_change": wd,
            "R2_per_script": {s: p1[f"ml_bestglobal_{s}"] for s in C.SCRIPTS}, "R9_per_script": {s: r9[f"ml_bestglobal_{s}"] for s in C.SCRIPTS},
            "triggered_R10_and_R9_adopted": trig}


def run(run_id: str, smoke: bool = False):
    if run_id not in NAMES:
        raise SystemExit(f"unknown run {run_id}")
    cfg = recipe(run_id)
    if smoke:
        cfg.extra = {"smoke_n": 256}
        cfg.max_epochs, cfg.fit_eval_n = 1, 64
        return N.train_run(cfg)
    done = completed()
    if run_id in done:
        raise SystemExit(f"{run_id} already completed")
    if len(attempted()) >= BUDGET:
        raise SystemExit("REFUSED: the 2-run Prompt 2 neural budget is exhausted")
    if run_id == "R10":
        t = r10_trigger()
        L.decision("MC2-DEC-R10", f"R10 trigger evaluated: {t}")
        if not t["triggered_R10_and_R9_adopted"]:
            raise SystemExit("REFUSED: R10 trigger not met (frozen rule)")
    N.save_run = save_run_p2                      # redirect outputs to Prompt 2 (Prompt 1 dirs never written)
    L.run_event(run_id, "started", name=cfg.name, config=asdict(cfg))
    try:
        res = N.train_run(cfg)
    except Exception as e:
        import traceback
        L.run_event(run_id, "failed", name=cfg.name, error=repr(e), trace=traceback.format_exc()[-2000:])
        raise
    L.run_event(run_id, "completed", name=cfg.name, best_epoch=res["best_epoch"], epochs_run=res["epochs_run"],
                stopped_early=res["stopped_early"], train_seconds=round(res["train_seconds"], 1), peak_gpu_mib=round(res["peak_gpu_mib"]),
                dev_sel_balanced=res["dev_sel_final_gpu"]["ml_balanced_bestglobal"])
    return res
