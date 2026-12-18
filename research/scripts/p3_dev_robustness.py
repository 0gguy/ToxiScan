"""Development (validation) robustness run for frozen Phase 2 models: conditions A-D with N1 and N2.

    .venv\\Scripts\\python.exe scripts\\p3_dev_robustness.py [--models B3o,B4cal,...]

Writes artifacts/phase3/{predictions/dev_validation, metrics}/... . Never reads test data.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.phase2 import data as d2  # noqa: E402
from toxiscan.phase3 import dictionary as D, evaluate as E, p3config as C  # noqa: E402
from toxiscan.phase3.normalise import Normaliser  # noqa: E402
from toxiscan.phase3.scoring import P2BundleScorer  # noqa: E402

FROZEN = {"B3o": ("classical_B3o", "cpu"), "B4cal": ("classical_B4cal", "cpu"), "B2a": ("classical_B2a", "cpu"),
          "B3_matched": ("classical_B3_matched", "cpu"), "XLMR": ("xlmr_E0_pw-sqrt_s42", "cuda")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(FROZEN))
    a = ap.parse_args()
    val = d2.load_dev()[1].reset_index(drop=True)
    bench = pd.read_csv(C.PERTURBATIONS / "validation_perturbations.csv", encoding="utf-8-sig", keep_default_na=False)
    dfull = D.load(C.DICTIONARIES / "dict_full_train.json")
    norms = {"N1": Normaliser(dfull, "N1"), "N2": Normaliser(dfull, "N2")}
    out = C.PREDICTIONS / "dev_validation"
    longs, summs = [], []
    for key in a.models.split(","):
        bundle, dev = FROZEN[key]
        t = time.time()
        sc = P2BundleScorer(C.P2_MODELS / bundle, device=dev, fp32=True)
        P = E.collect(sc, val, bench, norms)
        E.save_preds(out, key, val, bench, P)
        lg, sm = E.summarise(key, P, val, bench, list(norms))
        longs.append(lg); summs.append(sm)
        print(f"{key}: {time.time() - t:.0f}s, unique texts scored {len(sc._cache)}", flush=True)
        del sc
    pd.concat(longs).to_csv(C.METRICS / "dev_validation_metrics_long__frozen.csv", index=False, encoding="utf-8-sig")
    pd.concat(summs).to_csv(C.METRICS / "dev_validation_robustness__frozen.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
