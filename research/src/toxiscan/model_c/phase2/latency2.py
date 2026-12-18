"""Pre-selection CPU latency / memory for the Prompt 2 candidate pool (fresh subprocess each; Prompt 1 child reused read-only).

Measured on DEV_SEL texts (permitted development inputs) with the development predictor pipeline (input policy +
preprocessing + scoring + calibration + JSON) - the 'complete inference' figure used by the frozen eligibility rule
(<= 50 ms median per single comment). Network is not physically disconnected; children run with HF offline flags and
CUDA hidden.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from .. import data as D
from ..latency import bundle_size_mib
from . import cfg as C
from .io import csv, save_json


def pool() -> dict:
    out = {"C3": C.P1 / "models/modelC_union_lr", "C4": C.P1 / "models/modelC_union_svm", "R2": C.P1 / "models/mc_xlmr_T3_s42"}
    if (C.MODELS / "modelC_union_lr_aug").exists():
        out["C3aug"] = C.MODELS / "modelC_union_lr_aug"
    if (C.MODELS / "mc2_xlmr_T3_ep16_s42").exists():
        out["R9"] = C.MODELS / "mc2_xlmr_T3_ep16_s42"
    return out


def stage_latency_preselection():
    d = D.load()
    ds = d["dev_sel"]
    texts = {s: ds[ds.script == s].text.tolist()[:150] for s in C.SCRIPTS}
    rows = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("TEMP")) as td:
        tp = Path(td) / "texts.json"
        tp.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
        for k, b in pool().items():
            op = Path(td) / f"{k}.json"
            code = ("import sys; sys.path.insert(0, r'%s'); from toxiscan.model_c.latency import child; child(r'%s', r'%s', r'%s')"
                    % (C.ROOT / "src", b, tp, op))
            env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""}
            res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=3600)
            if res.returncode != 0:
                rows.append({"candidate": k, "error": res.stderr[-1500:]})
                continue
            r = json.loads(op.read_text(encoding="utf-8"))
            rows.append({"candidate": k, "bundle": b.relative_to(C.ROOT).as_posix(), "bundle_mib_incl_weights": bundle_size_mib(b), **r,
                         "additional_rss_on_load_mib": r["rss_after_load_mib"] - r["rss_after_imports_mib"],
                         "complete_single_median_ms": max(r["banglish_pipeline_median_ms"], r["bangla_pipeline_median_ms"])})
    save_json(rows, C.METRICS / "latency_preselection.json")
    t = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in rows])
    csv(t, C.METRICS / "latency_preselection.csv")
    cols = [c for c in ("candidate", "bundle_mib_incl_weights", "load_seconds", "banglish_pipeline_median_ms", "bangla_pipeline_median_ms",
                        "banglish_bare_median_ms", "batch_throughput_per_s", "additional_rss_on_load_mib", "peak_working_set_mib", "error") if c in t]
    return t[cols].round(2).to_dict("records")
