"""Metrics for the coordinated evaluation (pure functions of labels and saved predictions).

Definitions (frozen in the protocol):
  balanced_ml_f1  = (ML_F1_banglish + ML_F1_bangla) / 2        (pooled = one F1 over all instances, labelled separately)
  worst-script    = min over scripts; gap = |banglish - bangla|
  absolute degradation = clean F1 - perturbed F1 (same eligible changed pairs); relative = absolute / clean F1
  normalisation recovery = F1(N(perturbed)) - F1(perturbed); clean-text cost = F1(clean) - F1(N(clean))
  recovery fraction = recovery / degradation, only when degradation > 0 (never clipped)
"""
from __future__ import annotations

import numpy as np

MIN_SUPPORT = 30           # changed pairs needed before a script-condition cell is reported (else 'insufficient support')


def f1_from_counts(tp, fp, fn):
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0.0)


def w_ml_f1(Y, D, w=None) -> float:
    """Weighted multilabel macro-F1 (zero_division=0, identical to sklearn when w is integer multiplicities)."""
    Y, D = np.asarray(Y, bool), np.asarray(D, bool)
    w = np.ones(len(Y)) if w is None else np.asarray(w, float)
    tp = (w[:, None] * (Y & D)).sum(0)
    fp = (w[:, None] * (~Y & D)).sum(0)
    fn = (w[:, None] * (Y & ~D)).sum(0)
    return float(f1_from_counts(tp, fp, fn).mean())


def w_bin_f1(y, d, w=None) -> float:
    """Weighted binary macro-F1 (mean of the two class F1s)."""
    y, d = np.asarray(y, bool), np.asarray(d, bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    tp, fp, fn, tn = (w * (y & d)).sum(), (w * (~y & d)).sum(), (w * (y & ~d)).sum(), (w * (~y & ~d)).sum()
    return float((f1_from_counts(tp, fp, fn) + f1_from_counts(tn, fn, fp)) / 2)


def full(yb, Y, P) -> dict:
    """Complete clean metric set (Model A's full_metrics: binary + ML + per-category + calibration) + disagreement."""
    from ...phase3.robust import full_metrics
    m = full_metrics(yb, Y, P["pb"], P["Pm"], P["db"], P["Dm"])
    m["binary_category_disagreement"] = float(np.mean((np.asarray(P["db"]) == 1) != (np.asarray(P["Dm"]).sum(1) > 0)))
    return m


def script_summary(per_script: dict, key: str) -> dict:
    bl, bn = per_script["banglish"][key], per_script["bangla"][key]
    return {"banglish": bl, "bangla": bn, "balanced": (bl + bn) / 2, "worst": min(bl, bn), "gap": abs(bl - bn)}


def robustness_cell(Y, yb, clean, pert, n1_clean=None, n1_pert=None) -> dict:
    """Matched-cohort robustness for ONE (model, script, condition): rows already restricted to changed pairs."""
    r = {"n_pairs": int(len(Y))}
    r["insufficient_support"] = len(Y) < MIN_SUPPORT
    if len(Y) == 0:
        return r
    for task, fn, ytrue, key in (("ml", w_ml_f1, Y, "Dm"), ("bin", w_bin_f1, yb, "db")):
        c, p = fn(ytrue, clean[key]), fn(ytrue, pert[key])
        r[f"{task}_f1_clean"], r[f"{task}_f1_pert"] = c, p
        r[f"{task}_abs_degradation"] = c - p
        r[f"{task}_rel_degradation"] = (c - p) / c if c > 0 else None
        if n1_pert is not None:
            rec = fn(ytrue, n1_pert[key]) - p
            r[f"{task}_f1_N1_pert"] = fn(ytrue, n1_pert[key])
            r[f"{task}_N1_recovery"] = rec
            r[f"{task}_N1_recovery_fraction"] = rec / (c - p) if (c - p) > 0 else None
        if n1_clean is not None:
            r[f"{task}_f1_N1_clean"] = fn(ytrue, n1_clean[key])
            r[f"{task}_N1_clean_text_cost"] = c - fn(ytrue, n1_clean[key])
    r["binary_flip_rate"] = float(np.mean(np.asarray(clean["db"]) != np.asarray(pert["db"])))
    r["category_change_rate"] = float(np.mean((np.asarray(clean["Dm"]) != np.asarray(pert["Dm"])).any(1)))
    return r


def consistency(db_bl, Dm_bl, db_bn, Dm_bn, yb=None) -> dict:
    """Cross-script consistency of decisions for the SAME pairs (not correctness)."""
    db_bl, db_bn = np.asarray(db_bl).astype(bool), np.asarray(db_bn).astype(bool)
    A, B = np.asarray(Dm_bl).astype(bool), np.asarray(Dm_bn).astype(bool)
    inter, union = (A & B).sum(1), (A | B).sum(1)
    jac = np.where(union > 0, inter / np.where(union > 0, union, 1), 1.0)
    out = {"n_pairs": int(len(db_bl)), "binary_agreement": float(np.mean(db_bl == db_bn)),
           "binary_disagreement": float(np.mean(db_bl != db_bn)), "category_jaccard_mean": float(jac.mean()),
           "exact_category_agreement": float(np.mean((A == B).all(1)))}
    if yb is not None:
        yb = np.asarray(yb).astype(bool)
        out["both_wrong_binary"] = float(np.mean((db_bl != yb) & (db_bn != yb)))
    return out
