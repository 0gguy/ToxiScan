"""Development (validation) robustness for the new Phase 3 candidates: B3n, B3aug, ENS.
    .venv\Scripts\python.exe scripts\p3_dev_candidates.py"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.phase2 import data as d2  # noqa: E402
from toxiscan.phase3 import dictionary as D, evaluate as E, p3config as C  # noqa: E402
from toxiscan.phase3.normalise import Normaliser  # noqa: E402
from toxiscan.phase3.scoring import EnsembleScorer, P2BundleScorer, P3ClassicalScorer  # noqa: E402

if __name__ == "__main__":
    val = d2.load_dev()[1].reset_index(drop=True)
    bench = pd.read_csv(C.PERTURBATIONS / "validation_perturbations.csv", encoding="utf-8-sig", keep_default_na=False)
    n2 = {"N2": Normaliser(D.load(C.DICTIONARIES / "dict_full_train.json"), "N2")}
    ens_cfg = json.loads((C.MODELS / "ensemble_B3m_xlmr" / "ensemble_config.json").read_text())
    cands = {
        "B3n": (lambda: P3ClassicalScorer(C.MODELS / "classical_B3n"), {}),
        "B3aug": (lambda: P3ClassicalScorer(C.MODELS / "classical_B3aug"), n2),
        "ENS": (lambda: EnsembleScorer(P2BundleScorer(C.P2_MODELS / "classical_B3_matched"),
                                       P2BundleScorer(C.P2_MODELS / "xlmr_E0_pw-sqrt_s42", "cuda"), ens_cfg), n2),
    }
    longs, summs = [], []
    for key, (mk, norms) in cands.items():
        t = time.time()
        sc = mk()
        P = E.collect(sc, val, bench, norms)
        E.save_preds(C.PREDICTIONS / "dev_validation", key, val, bench, P)
        lg, sm = E.summarise(key, P, val, bench, list(norms))
        longs.append(lg); summs.append(sm)
        print(f"{key}: {time.time() - t:.0f}s", flush=True)
    pd.concat(longs).to_csv(C.METRICS / "dev_validation_metrics_long__new.csv", index=False, encoding="utf-8-sig")
    pd.concat(summs).to_csv(C.METRICS / "dev_validation_robustness__new.csv", index=False, encoding="utf-8-sig")
