"""CPU-fp32 calibration of new neural runs (R9; R10 never becomes a candidate but is calibrated as a reference if run).

Reuses Prompt 1's verified functions read-only (``postcal.fit_post`` / ``dev_cal_parts`` / ``_write_post``): DEV_CAL logits are
recomputed on CPU fp32 with the deployment window policy, temperature + thresholds are cross-fitted over 4 group-disjoint
DEV_CAL quarters (both representations of a pair together), K0 shared policy (K1 only under the frozen rule). CPU fp32 vs
GPU fp32 vs GPU bf16 are compared on DEV_CAL. Never touches validation data.
"""
from __future__ import annotations

import json
import shutil
import time

import numpy as np

from ...phase2 import calibration as cal
from .. import data as D
from .. import postcal as PC
from ..scoring import NeuralScorer, sha256
from . import cfg as C
from . import declog as L
from .io import save_json
from .train2 import NAMES, completed


def precision_compare(ck, texts) -> tuple[dict, tuple]:
    import torch
    t0 = time.perf_counter()
    cpu = NeuralScorer(ck, "cpu", "fp32").logits(texts)
    out = {"cpu_fp32_seconds": time.perf_counter() - t0, "n": len(texts), "n_chunked_inputs": int((cpu[2] > 1).sum())}
    pc = cal.sigmoid(np.column_stack([cpu[0], cpu[1]]))
    for prec in ("fp32", "bf16"):
        s = NeuralScorer(ck, "cuda", prec)
        t0 = time.perf_counter()
        g = s.logits(texts)
        secs = time.perf_counter() - t0
        del s
        torch.cuda.empty_cache()
        pg = cal.sigmoid(np.column_stack([g[0], g[1]]))
        out[f"gpu_{prec}"] = {"seconds": secs, "max_abs_dp": float(np.abs(pc - pg).max()), "mean_abs_dp": float(np.abs(pc - pg).mean()),
                              "binary_decision_changes_at_0.5": int(((pc[:, 0] >= .5) != (pg[:, 0] >= .5)).sum()),
                              "category_decision_changes_at_0.5": int(((pc[:, 1:] >= .5) != (pg[:, 1:] >= .5)).sum())}
    f = out["gpu_fp32"]
    out["gpu_fp32_allowed_for_acceleration"] = bool(f["max_abs_dp"] <= 1e-3 and f["binary_decision_changes_at_0.5"] <= 0.005 * len(texts))
    return out, cpu


def stage_neural_post2():
    d = D.load()
    dc = d["dev_cal"]
    parts = PC.dev_cal_parts(d).loc[dc.pair_id].values
    rows = {}
    for rid, e in completed().items():
        name = e["name"]
        ck = C.CHECKPOINTS / name
        prec, (sb, sm, nw) = precision_compare(ck, dc.text.tolist())
        np.savez(C.PREDICTIONS / name / "dev_cal_logits_cpu_fp32.npz", instance_id=np.asarray(dc.instance_id.values, dtype="U"),
                 binary=sb, multilabel=sm, n_windows=nw)
        res = PC.fit_post(sb, dc[C.BINARY].values, sm, dc[C.LABELS].values, parts, "temperature", "logit", dc.script.values, unified=True)
        out = C.MODELS / name
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        shutil.copy2(ck / "model_config.json", out / "model_config.json")
        for sub in ("tokenizer", "encoder_config"):
            shutil.copytree(ck / sub, out / sub)
        w = ck / "model.safetensors"
        (out / "WEIGHTS_REFERENCE.json").write_text(json.dumps({
            "weights": w.relative_to(C.ROOT).as_posix(), "sha256": sha256(w), "bytes": w.stat().st_size,
            "note": "weights kept once in checkpoints/; loaders verify this checksum before loading"}, indent=1), encoding="utf-8")
        PC._write_post(out, res, {"run_id": rid, "arch": "transformer", "precision_comparison_dev_cal": prec})
        rows[rid] = {"name": name, "policy": res["policy"], "K1_rule": res.get("K1_rule"), "precision": prec,
                     "calibrator": res["calibrator"], "binary_threshold": res["thresholds"]["binary_threshold"],
                     "multilabel_policy": res["thresholds"]["multilabel_policy"],
                     "crossfit_by_script_K0": res["crossfit_by_script_K0"], "raw_by_script": res.get("raw_by_script")}
        L.decision(f"MC2-DEC-POST-{rid}", f"{rid} calibrated on CPU-fp32 DEV_CAL logits (policy {res['policy']})",
                   gpu_fp32_allowed=prec["gpu_fp32_allowed_for_acceleration"])
    save_json(rows, C.METRICS / "neural_postproc_prompt2.json")
    return {k: {"policy": v["policy"], "K1": v["K1_rule"], "gpu_fp32": v["precision"]["gpu_fp32"], "gpu_bf16": v["precision"]["gpu_bf16"],
                "allowed": v["precision"]["gpu_fp32_allowed_for_acceleration"],
                "K0_balanced": v["crossfit_by_script_K0"]["balanced_ml_macro_f1"]} for k, v in rows.items()}
