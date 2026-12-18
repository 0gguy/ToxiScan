"""Selects and freezes the ensemble configuration on DEV_CAL (both members held out).
    .venv\Scripts\python.exe scripts\p3_build_ensemble.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.phase2 import data as d2  # noqa: E402
from toxiscan.phase2 import postproc as pp  # noqa: E402
from toxiscan.phase2.inference import ToxiScanPredictor  # noqa: E402
from toxiscan.phase2.train import predict_logits  # noqa: E402
from toxiscan.phase3 import ensemble as EN, p3config as C  # noqa: E402

if __name__ == "__main__":
    d = d2.load_all()
    dc = d["dev_cal"]
    texts = dc[C.TEXT].tolist()
    yb, Ym = dc[C.BINARY].values, dc[C.LABELS].values
    parts = pp.calibration_parts(dc)
    pcl = ToxiScanPredictor(C.P2_MODELS / "classical_B3_matched")
    raw_c = pcl.raw_scores(texts)
    px = ToxiScanPredictor(C.P2_MODELS / "xlmr_E0_pw-sqrt_s42", device="cuda")
    assert next(px.model.parameters()).device.type == "cuda"
    raw_n = predict_logits(px.model, px.encoder.encode(texts), px.encoder.pad_id, torch.device("cuda"), 64, bf16=False)
    raw_n = (raw_n[0].astype(float), raw_n[1].astype(float))
    sel = EN.select(raw_c, raw_n, yb, Ym, parts)
    pc, Pc = pp.apply_calibrator(pcl.calibrator, *raw_c)
    pn, Pn = pp.apply_calibrator(px.calibrator, *raw_n)
    cfg = EN.final_config(sel, pc, Pc, pn, Pn, yb, Ym, parts)
    out = C.MODELS / "ensemble_B3m_xlmr"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ensemble_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in cfg.items() if k != "thresholds"}, indent=1))
    print("thresholds", cfg["thresholds"]["binary_threshold"], cfg["thresholds"]["multilabel_policy"])
