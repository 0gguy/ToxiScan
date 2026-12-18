"""Calibration + threshold fitting with honest (cross-fitted) development estimates.

Input: raw scores on a calibration set that the model was NOT fitted on
  * neural models: DEV_CAL logits (parts = 4 group-disjoint quarters of DEV_CAL)
  * classical models: out-of-fold training scores (parts = the 5 CV folds)
Procedure
  1. cross-fitting estimate: for each part k, fit calibrator + thresholds on the other parts and
     apply them to part k -> metrics computed on held-out decisions only;
  2. final calibrator + thresholds fitted on ALL calibration data (frozen for validation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .. import config
from ..splitting import group_iterative_stratification
from . import calibration as cal
from . import p2config as C
from . import thresholds as th


def calibration_parts(df: pd.DataFrame, n_parts: int = 4) -> np.ndarray:
    cols = config.TOXIC_LABELS + [config.NON_TOXIC_COL, config.BINARY_TARGET]
    a = group_iterative_stratification(df, "group_id", cols, {f"q{k}": 1 / n_parts for k in range(n_parts)}, C.SEED)
    return df["group_id"].map(a).str[1:].astype(int).values


def make_calibrator(method: str):
    return cal.TemperatureScaler() if method == "temperature" else cal.PlattScaler()


def fit_calibrator(method, sb, yb, Sm, Ym):
    if method == "temperature":
        return cal.TemperatureScaler().fit(sb, yb, Sm, Ym)
    return cal.PlattScaler().fit(np.column_stack([sb, Sm]), np.column_stack([yb, Ym]))


def apply_calibrator(c, sb, Sm):
    if isinstance(c, cal.TemperatureScaler):
        return c.transform(sb, Sm)
    P = c.transform(np.column_stack([sb, Sm]))
    return P[:, 0], P[:, 1:]


def raw_probs(sb, Sm, score_type: str):
    """Uncalibrated probabilities: sigmoid(logit) for neural / LR log-odds; undefined for SVM margins."""
    if score_type == "margin":
        return None, None
    return cal.sigmoid(sb), cal.sigmoid(Sm)


def assess_and_fit(sb, yb, Sm, Ym, parts, method: str, score_type: str) -> dict:
    sb, yb, Sm, Ym = map(np.asarray, (sb, yb, Sm, Ym))
    n_labels = Ym.shape[1]
    pb_cf, Pm_cf = np.zeros(len(yb)), np.zeros_like(Sm, dtype=float)
    db_cf, Dm_cf = np.zeros(len(yb), int), np.zeros_like(Sm, dtype=int)
    for k in np.unique(parts):
        tr, te = parts != k, parts == k
        c = fit_calibrator(method, sb[tr], yb[tr], Sm[tr], Ym[tr])
        pb_tr, Pm_tr = apply_calibrator(c, sb[tr], Sm[tr])
        t = th.fit_thresholds(yb[tr], pb_tr, Ym[tr], Pm_tr, parts[tr])
        pb_te, Pm_te = apply_calibrator(c, sb[te], Sm[te])
        pb_cf[te], Pm_cf[te] = pb_te, Pm_te
        db_cf[te] = (pb_te >= t["binary_threshold"]).astype(int)
        Dm_cf[te] = th.apply(Pm_te, [t["multilabel_thresholds"][l] for l in C.LABELS])
    rb, Rm = raw_probs(sb, Sm, score_type)
    est = {
        "crossfit_calibrated": cal.calibration_summary(yb, pb_cf, Ym, Pm_cf),
        "crossfit_tuned_binary_macro_f1": float(f1_score(yb, db_cf, average="macro")),
        "crossfit_tuned_ml_macro_f1": float(f1_score(Ym, Dm_cf, average="macro", zero_division=0)),
        "crossfit_calibrated_default_ml_macro_f1": float(f1_score(Ym, Pm_cf >= 0.5, average="macro", zero_division=0)),
    }
    if rb is not None:
        est["raw"] = cal.calibration_summary(yb, rb, Ym, Rm)
        est["raw_default_binary_macro_f1"] = float(f1_score(yb, rb >= 0.5, average="macro"))
        est["raw_default_ml_macro_f1"] = float(f1_score(Ym, Rm >= 0.5, average="macro", zero_division=0))
    final_c = fit_calibrator(method, sb, yb, Sm, Ym)
    pb, Pm = apply_calibrator(final_c, sb, Sm)
    final_t = th.fit_thresholds(yb, pb, Ym, Pm, parts)
    return {"calibrator": final_c.to_dict(), "thresholds": final_t, "development_estimates": est,
            "n_calibration": int(len(yb)), "n_parts": int(len(np.unique(parts))), "score_type": score_type}


def calibrator_from_dict(d):
    return (cal.TemperatureScaler.from_dict(d) if d["method"] == "temperature_scaling"
            else cal.PlattScaler.from_dict(d))
