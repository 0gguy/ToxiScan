"""Phase 2 review correction E: XLM-R CPU float32 vs GPU bf16 / float32 on DEV_CAL (development rows only).

Writes artifacts/phase3/audit/xlmr_precision_*.{csv,json}.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.phase2 import data as d2  # noqa: E402
from toxiscan.phase2.inference import ToxiScanPredictor  # noqa: E402
from toxiscan.phase2.postproc import apply_calibrator  # noqa: E402
from toxiscan.phase2.train import predict_logits  # noqa: E402
from toxiscan.phase3 import io, p3config as C  # noqa: E402


def main():
    import torch
    d = d2.load_all()
    dc = d["dev_cal"]
    texts = dc[C.TEXT].tolist()
    bundle = C.P2_MODELS / "xlmr_E0_pw-sqrt_s42"
    saved = io.load_scores(ROOT / "artifacts/phase2/predictions/xlmr_E0_pw-sqrt_s42/dev_cal_logits.npz",
                           expected_ids=dc.pair_id)
    runs = {"gpu_bf16_saved_at_training": (saved["binary"], saved["multilabel"], None)}
    for dev, bf16 in (("cuda", True), ("cuda", False), ("cpu", False)):
        p = ToxiScanPredictor(bundle, device=dev)
        seqs = p.encoder.encode(texts)
        t = time.time()
        lb, lm = predict_logits(p.model, seqs, p.encoder.pad_id, torch.device(dev), 32, bf16)
        runs[f"{dev}_{'bf16' if bf16 else 'fp32'}"] = (lb, lm, time.time() - t)
        assert next(p.model.parameters()).device.type == dev
        del p
        torch.cuda.empty_cache()
    ref = runs["cpu_fp32"]
    p_ref = ToxiScanPredictor.__new__(ToxiScanPredictor)
    pr = ToxiScanPredictor(bundle, device="cpu")
    calib, tb, tm = pr.calibrator, pr.t_bin, pr.t_ml
    pb_ref, Pm_ref = apply_calibrator(calib, ref[0], ref[1])
    rows, sens = [], []
    for name, (lb, lm, secs) in runs.items():
        pb, Pm = apply_calibrator(calib, lb, lm)
        db, Dm = pb >= tb, Pm >= tm[None, :]
        rows.append({"variant": name, "seconds": secs,
                     "max_abs_logit_diff_binary_vs_cpu_fp32": float(np.abs(lb - ref[0]).max()),
                     "max_abs_dprob_binary_vs_cpu_fp32": float(np.abs(pb - pb_ref).max()),
                     "mean_abs_dprob_binary_vs_cpu_fp32": float(np.abs(pb - pb_ref).mean()),
                     "max_abs_dprob_labels_vs_cpu_fp32": float(np.abs(Pm - Pm_ref).max()),
                     "binary_decision_agreement": float((db == (pb_ref >= tb)).mean()),
                     "label_decision_agreement": float((Dm == (Pm_ref >= tm[None, :])).mean()),
                     "n_binary_decision_changes": int((db != (pb_ref >= tb)).sum()),
                     "n_label_decision_changes": int((Dm != (Pm_ref >= tm[None, :])).sum())})
        if name == "gpu_bf16_saved_at_training":
            dp = np.abs(pb - pb_ref)
            for i in np.argsort(-dp)[:15]:
                sens.append({"pair_id": dc.pair_id.iloc[i], "p_cpu_fp32": float(pb_ref[i]), "p_gpu_bf16": float(pb[i]),
                             "abs_diff": float(dp[i]), "binary_threshold": tb,
                             "dist_to_threshold_cpu": float(abs(pb_ref[i] - tb)),
                             "decision_changed": bool((pb[i] >= tb) != (pb_ref[i] >= tb))})
    out = pd.DataFrame(rows)
    out.to_csv(C.AUDIT / "xlmr_precision_comparison_dev_cal.csv", index=False)
    pd.DataFrame(sens).to_csv(C.AUDIT / "xlmr_precision_largest_differences_dev_cal.csv", index=False)
    print(out.round(5).to_string())
    print(pd.DataFrame(sens).round(4).head(10).to_string())


if __name__ == "__main__":
    main()
