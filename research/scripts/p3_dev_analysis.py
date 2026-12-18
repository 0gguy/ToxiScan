"""Development (validation) statistics from saved predictions: Holm-corrected primary comparisons,
calibration before/after perturbation, per-category robustness.

    .venv\\Scripts\\python.exe scripts\\p3_dev_analysis.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.phase2 import data as d2  # noqa: E402
from toxiscan.phase3 import analysis as A, p3config as C  # noqa: E402


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    val = d2.load_dev()[1].reset_index(drop=True)
    bench = pd.read_csv(C.PERTURBATIONS / "validation_perturbations.csv", encoding="utf-8-sig", keep_default_na=False)
    prim = A.primary(C.PREDICTIONS / "dev_validation", val, bench)
    prim.to_csv(C.METRICS / "dev_primary_comparisons_holm.csv", index=False, encoding="utf-8-sig")
    print(prim.round(4).to_string())
    long = pd.concat([pd.read_csv(C.METRICS / f"dev_validation_metrics_long__{k}.csv", encoding="utf-8-sig")
                      for k in ("frozen", "new")])
    cal = A.calibration_shift(long)
    cal.to_csv(C.METRICS / "dev_calibration_before_after.csv", index=False, encoding="utf-8-sig")
    print(cal[cal.condition == "SYN-S2"][["model", "condition", "binary_ece_A", "binary_ece_B", "binary_brier_A",
                                          "binary_brier_B", "ml_macro_ece_A", "ml_macro_ece_B"]].round(4).to_string())
    pc = A.per_category(long)
    pc.to_csv(C.METRICS / "dev_per_category_robustness.csv", index=False, encoding="utf-8-sig")
    print(pc[(pc.condition == "SYN-S2") & pc.model.isin(["B3o", "B4cal", "XLMR", "B3n"])]
          .pivot_table(index="label", columns="model", values="degradation").round(3).to_string())


if __name__ == "__main__":
    main()
