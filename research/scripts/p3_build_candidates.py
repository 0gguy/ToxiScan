"""Builds Phase 3 classical candidates B3n (experiment E) and B3aug (experiment F).
    .venv\Scripts\python.exe scripts\p3_build_candidates.py [B3n] [B3aug]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.phase2 import data as d2  # noqa: E402
from toxiscan.phase3 import train_classical as TC  # noqa: E402

if __name__ == "__main__":
    which = sys.argv[1:] or ["B3n", "B3aug"]
    train = d2.load_dev()[0].reset_index(drop=True)
    for w in which:
        print("building", w, flush=True)
        if w == "B3n":
            s = TC.build_candidate("classical_B3n", train, TC.prep_normalised("N2"), "N2")
        else:
            s = TC.build_candidate("classical_B3aug", train, TC.prep_augmented(), None)
        print(json.dumps(s, indent=1), flush=True)
