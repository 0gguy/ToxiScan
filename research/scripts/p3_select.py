"""Applies the pre-declared ensemble-retention rule (protocol s8) and the provisional deployment selection
rule (protocol s9) to DEVELOPMENT (validation) results only. Writes
artifacts/phase3/configs/provisional_model_selection.json.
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
from toxiscan.phase3 import p3config as C  # noqa: E402
from toxiscan.phase3.scoring import EnsembleScorer, P2BundleScorer, P3ClassicalScorer  # noqa: E402

S2 = ["NAT-S2", "SYN-S2", "TYP-S2"]
ORDER = ["B3o", "B4cal", "B3n", "B3aug", "ENS", "XLMR"]


def latency_ms(scorer, texts, n=100):
    xs = []
    for t in texts[:n]:
        t0 = time.perf_counter(); scorer._compute([t]); xs.append((time.perf_counter() - t0) * 1000)
    return float(np.median(xs))


def main():
    L = pd.concat([pd.read_csv(C.METRICS / f"dev_validation_metrics_long__{k}.csv", encoding="utf-8-sig")
                   for k in ("frozen", "new")])
    clean = L[(L.condition == "CLEAN_ALL") & (L.version == "orig")].set_index("model")
    robust = L[L.condition.isin(S2) & (L.version == "B")].groupby("model").ml_macro_f1.mean()
    rec = {}
    # ---- ensemble retention (s8) ---------------------------------------------------------------
    d_clean = clean.loc["ENS", "ml_macro_f1"] - clean.loc["B3o", "ml_macro_f1"]
    d_rob = robust["ENS"] - robust["B3o"]
    keep = (d_clean >= 0.01) or (d_rob >= 0.01 and d_clean >= -0.005)
    rec["ensemble_retention"] = {"delta_clean_ml_vs_B3o": d_clean, "delta_robust_ml_vs_B3o": d_rob,
                                 "retained": bool(keep),
                                 "rule": "clean +0.01, or robust +0.01 with clean loss <= 0.005"}
    # ---- latency (CPU, development comments) --------------------------------------------------
    texts = d2.load_all()["dev_cal"][C.TEXT].tolist()
    mk = {"B3o": lambda: P2BundleScorer(C.P2_MODELS / "classical_B3o"),
          "B4cal": lambda: P2BundleScorer(C.P2_MODELS / "classical_B4cal"),
          "B3n": lambda: P3ClassicalScorer(C.MODELS / "classical_B3n"),
          "B3aug": lambda: P3ClassicalScorer(C.MODELS / "classical_B3aug"),
          "XLMR": lambda: P2BundleScorer(C.P2_MODELS / "xlmr_E0_pw-sqrt_s42", "cpu")}
    lat = {}
    for k, f in mk.items():
        s = f(); s._compute(texts[:4]); lat[k] = latency_ms(s, texts)
    ens_cfg = json.loads((C.MODELS / "ensemble_B3m_xlmr" / "ensemble_config.json").read_text())
    s = EnsembleScorer(P2BundleScorer(C.P2_MODELS / "classical_B3_matched"),
                       P2BundleScorer(C.P2_MODELS / "xlmr_E0_pw-sqrt_s42", "cpu"), ens_cfg)
    s._compute(texts[:4]); lat["ENS"] = latency_ms(s, texts)
    # ---- selection (s9) ---------------------------------------------------------------------------
    elig = [m for m in ORDER if m != "ENS" or keep]
    tab = pd.DataFrame({"clean_ml_macro_f1": clean.loc[elig, "ml_macro_f1"],
                        "robust_ml_macro_f1_meanS2": robust[elig],
                        "clean_binary_macro_f1": clean.loc[elig, "binary_macro_f1"],
                        "clean_binary_ece": clean.loc[elig, "binary_ece"],
                        "cpu_single_ms_median": pd.Series(lat)[elig]})
    bc, br, bb = tab.clean_ml_macro_f1.max(), tab.robust_ml_macro_f1_meanS2.max(), tab.clean_binary_macro_f1.max()
    tab["comparable"] = (tab.clean_ml_macro_f1 >= bc - 0.01) & (tab.robust_ml_macro_f1_meanS2 >= br - 0.01)
    tab["constraints_ok"] = ((tab.clean_binary_macro_f1 >= bb - 0.01) & (tab.clean_binary_ece <= 0.03)
                             & (tab.cpu_single_ms_median <= 50))
    tab["simplicity_rank"] = [ORDER.index(m) for m in tab.index]
    ok = tab[tab.comparable & tab.constraints_ok].sort_values("simplicity_rank")
    if len(ok):
        winner, how = ok.index[0], "simplest practically comparable candidate meeting constraints"
    else:
        c2 = tab[tab.constraints_ok].sort_values("clean_ml_macro_f1", ascending=False)
        winner, how = c2.index[0], "fallback: highest clean ML macro-F1 meeting constraints"
    rec.update({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "evidence": "development only (validation + OOF + DEV_CAL)",
                "best_clean": bc, "best_robust": br, "best_binary": bb, "table": tab.reset_index(names="model").to_dict("records"),
                "provisional_winner": winner, "selection_path": how,
                "bundle": {"B3o": "phase2/models/classical_B3o", "B4cal": "phase2/models/classical_B4cal",
                           "B3n": "phase3/models/classical_B3n", "B3aug": "phase3/models/classical_B3aug",
                           "XLMR": "phase2/models/xlmr_E0_pw-sqrt_s42", "ENS": "phase3/models/ensemble_B3m_xlmr"}[winner]})
    (C.CONFIGS / "provisional_model_selection.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
    print(tab.round(4).to_string())
    print(json.dumps({k: rec[k] for k in ("ensemble_retention", "provisional_winner", "selection_path")}, indent=1, default=float))


if __name__ == "__main__":
    main()
