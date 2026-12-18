"""Freeze the Model B development protocol (before any model is fitted).

    .venv\\Scripts\\python.exe scripts\\model_b_freeze_protocol.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.model_b import mb_config as C  # noqa: E402
from toxiscan.utils import sha256_file  # noqa: E402

PROTOCOL = {
    "model": "Model B (Bangla script)", "prompt": "1 of 2", "text_input": C.TEXT, "labels": C.LABELS,
    "binary_target": C.BINARY, "tie_margin": C.TIE_MARGIN, "seeds": {"primary": 42, "stability": [17, 123]},
    "split": {"manifest_sha256": C.MANIFEST_SHA256, "fingerprint": C.SPLIT_FINGERPRINT, "inner": C.EXPECTED_INNER},
    "preprocessing": {"candidates": ["P0", "P1"], "banglabert_only": "P2", "emoji": ["E0", "E1", "E2"],
                      "rule": "P1 unless P0 better by > tie margin (B3 CV ML macro-F1); E0 unless E1/E2 better by > tie margin"},
    "max_len_rule": {"transformer": "smallest of [128,192,256] with <=1% training truncation",
                     "charcnn": "smallest of [300,400,500,600] chars with <=1% training truncation"},
    "classical": {"grid_lr": {"C": [1, 4, 16], "class_weight": [None, "balanced"]},
                  "grid_svm": {"C": [0.1, 0.3, 1], "class_weight": [None, "balanced"]},
                  "b3_binary_extension_if_C16": [16, 32, 64], "cv_folds": 5,
                  "diagnostics": ["B1 default token pattern", "B2g grapheme 1-4 LR"]},
    "neural_runs_max": 10, "neural_plan": ["R1 charcnn none", "R2 xlmr none", "R3 banglabert none",
                                           "R4 charcnn sqrt", "R5 leader sqrt", "R6 leader E1",
                                           "R7 leader seed17", "R8 leader seed123", "R9 reserved retry", "R10 reserved OOM"],
    "checkpoints": {k: {"hf_id": v["hf_id"], "revision": v["revision"]} for k, v in C.HF_CANDIDATES.items()},
    "calibration": {"classical": "Platt on OOF (5 folds)", "neural": "temperature on DEV_CAL", "matched": "Platt on DEV_CAL"},
    "thresholds": "binary F1-opt grid 0.10-0.90; ML policy default/global/per_label via cross-fitting, simplest within 0.003",
    "primary_comparisons_holm": ["C1 F4 vs best classical", "C2 BanglaBERT vs XLM-R", "C3 F1 vs matched", "C4 F4 vs CharCNN"],
    "n_boot": C.N_BOOT, "test_access": "none in Prompt 1",
}


def main():
    C.ensure_dirs()
    md = C.CONFIGS / "DEV_PROTOCOL.md"
    rec = {**PROTOCOL, "protocol_md_sha256": sha256_file(md), "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    out = C.CONFIGS / "dev_protocol.json"
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    entry = {"timestamp": rec["frozen_at"], "event": "protocol_frozen", "DEV_PROTOCOL.md": rec["protocol_md_sha256"],
             "dev_protocol.json": sha256_file(out), "models_fitted_before_freeze": 0}
    with open(C.LOGS / "protocol_freeze.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry, indent=1))


if __name__ == "__main__":
    main()
