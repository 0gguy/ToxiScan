"""Final recommendation (spec section 23) from SAVED results only.

The deployment candidate is fixed by the pre-declared development rule (provisional_model_selection.json).
Test results are reported per role (best clean / most robust / best calibrated / most efficient) and may
qualify the recommendation in words, but they never change the selected model or its settings.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.phase3 import p3config as C  # noqa: E402

MAIN = ["B3o", "B4cal", "B3n", "B3aug", "XLMR", "ENS"]


def rd(p):
    return pd.read_csv(p, encoding="utf-8-sig")


def table(L: pd.DataFrame, rob: pd.DataFrame) -> pd.DataFrame:
    c = L[(L.condition == "CLEAN_ALL") & (L.version == "orig")].set_index("model")
    s2 = L[L.condition.isin(["NAT-S2", "SYN-S2", "TYP-S2"]) & (L.version == "B")]
    rr = rob[(rob.task == "multilabel") & rob.condition.isin(["NAT-S2", "SYN-S2", "TYP-S2"])]
    t = pd.DataFrame({"clean_ml_macro_f1": c.ml_macro_f1, "clean_binary_macro_f1": c.binary_macro_f1,
                      "clean_binary_ece": c.binary_ece, "clean_ml_macro_ece": c.ml_macro_ece,
                      "robust_ml_macro_f1_meanS2": s2.groupby("model").ml_macro_f1.mean(),
                      "robust_binary_macro_f1_meanS2": s2.groupby("model").binary_macro_f1.mean(),
                      "perturbed_binary_ece_meanS2": s2.groupby("model").binary_ece.mean(),
                      "mean_relative_ml_degradation_S2": rr.groupby("model").relative_degradation.mean()})
    return t.loc[[m for m in MAIN if m in t.index]]


def main():
    prov = json.loads((C.CONFIGS / "provisional_model_selection.json").read_text())
    lat = {r["model"]: r["cpu_single_ms_median"] for r in prov["table"]}
    dev = table(pd.concat([rd(C.METRICS / f"dev_validation_metrics_long__{k}.csv") for k in ("frozen", "new")]),
                pd.concat([rd(C.METRICS / f"dev_validation_robustness__{k}.csv") for k in ("frozen", "new")]))
    test = table(rd(C.TEST / "test_metrics_long.csv"), rd(C.TEST / "test_robustness.csv"))
    test["cpu_single_ms_median_dev"] = pd.Series(lat)
    ext = rd(C.EXTERNAL / "results" / "external_binary_results.csv")
    ext = ext[ext.version == "raw"].groupby("model").binary_macro_f1.mean()
    test["external_binary_macro_f1_mean"] = ext
    winner = prov["provisional_winner"]

    def best(col, high=True, frame=test):
        s = frame[col].dropna()
        return s.idxmax() if high else s.idxmin()

    roles = {
        "best_clean": {"model": best("clean_ml_macro_f1"), "evidence": "test clean multi-label macro-F1",
                       "value": float(test.clean_ml_macro_f1.max()),
                       "dev_choice": best("clean_ml_macro_f1", frame=dev)},
        "best_clean_binary": {"model": best("clean_binary_macro_f1"), "evidence": "test clean binary macro-F1",
                              "value": float(test.clean_binary_macro_f1.max()),
                              "dev_choice": best("clean_binary_macro_f1", frame=dev)},
        "most_robust": {"model": best("robust_ml_macro_f1_meanS2"), "evidence": "test mean ML macro-F1 under S2 noise",
                        "value": float(test.robust_ml_macro_f1_meanS2.max()),
                        "dev_choice": best("robust_ml_macro_f1_meanS2", frame=dev)},
        "smallest_relative_degradation": {"model": best("mean_relative_ml_degradation_S2", high=False),
                                          "evidence": "test mean relative ML degradation (S2)",
                                          "value": float(test.mean_relative_ml_degradation_S2.min()),
                                          "dev_choice": best("mean_relative_ml_degradation_S2", high=False, frame=dev)},
        "best_calibrated": {"model": best("clean_binary_ece", high=False), "evidence": "test clean binary ECE",
                            "value": float(test.clean_binary_ece.min()),
                            "dev_choice": best("clean_binary_ece", high=False, frame=dev)},
        "most_efficient": {"model": best("cpu_single_ms_median_dev", high=False),
                           "evidence": "median CPU single-comment latency (development comments)",
                           "value": float(test.cpu_single_ms_median_dev.min()), "dev_choice": None},
        "best_external": {"model": ext.idxmax(), "evidence": "mean external binary macro-F1 (exploratory)",
                          "value": float(ext.max()), "dev_choice": None},
    }
    w = test.loc[winner]
    gaps = {"clean_ml_gap_to_best": float(test.clean_ml_macro_f1.max() - w.clean_ml_macro_f1),
            "robust_ml_gap_to_best": float(test.robust_ml_macro_f1_meanS2.max() - w.robust_ml_macro_f1_meanS2),
            "binary_gap_to_best": float(test.clean_binary_macro_f1.max() - w.clean_binary_macro_f1)}
    rec = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
           "deployment_candidate": winner,
           "deployment_configuration": "classical_B4cal on original text (decision path) + N2 normalised path reported for information",
           "selected_by": "pre-declared development rule (protocol s9); not changed after test access",
           "status": "PROVISIONAL - pending owner review: human review of perturbations, fresh-data check and Django integration tests",
           "winner_test_gaps": gaps,
           "winner_within_0.01_of_best_on_test": {k: v <= 0.01 for k, v in gaps.items()},
           "roles": roles, "test_table": test.reset_index(names="model").to_dict("records"),
           "dev_table": dev.reset_index(names="model").to_dict("records"),
           "not_claimed": ["production safety", "fairness across groups", "robustness to real (non-synthetic) spelling drift",
                           "suitability for automatic moderation"]}
    (C.CONFIGS / "final_recommendation.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(test.round(4).to_string())
    print(json.dumps({k: v["model"] for k, v in roles.items()}, indent=1))
    print("deployment:", winner, gaps)


if __name__ == "__main__":
    main()
