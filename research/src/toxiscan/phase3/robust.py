"""Metrics, robustness quantities and paired (source-comment) bootstrap for Phase 3."""
from __future__ import annotations

import numpy as np
from sklearn import metrics as skm

from ..phase2 import calibration as cal
from . import p3config as C


# ------------------------------------------------------------------------------------------
# Full metric set
# ------------------------------------------------------------------------------------------
def full_metrics(yb, Y, pb, Pm, db, Dm) -> dict:
    yb, Y, pb, Pm, db, Dm = map(np.asarray, (yb, Y, pb, Pm, db, Dm))
    tn, fp, fn, tp = skm.confusion_matrix(yb, db, labels=[0, 1]).ravel()
    out = {"n": int(len(yb)), "n_toxic": int(yb.sum()),
           "binary_accuracy": skm.accuracy_score(yb, db),
           "binary_macro_f1": skm.f1_score(yb, db, average="macro", zero_division=0),
           "binary_precision": skm.precision_score(yb, db, zero_division=0),
           "binary_recall": skm.recall_score(yb, db, zero_division=0),
           "binary_f1": skm.f1_score(yb, db, zero_division=0),
           "binary_balanced_accuracy": skm.balanced_accuracy_score(yb, db),
           "binary_fpr": fp / max(fp + tn, 1), "binary_fnr": fn / max(fn + tp, 1),
           "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
           "binary_brier": cal.brier(yb, pb), "binary_log_loss": cal.log_loss(yb, pb), "binary_ece": cal.ece(yb, pb)}
    if len(np.unique(yb)) == 2:
        out["binary_roc_auc"] = skm.roc_auc_score(yb, pb)
        out["binary_average_precision"] = skm.average_precision_score(yb, pb)
    out.update({
        "ml_macro_f1": skm.f1_score(Y, Dm, average="macro", zero_division=0),
        "ml_micro_f1": skm.f1_score(Y, Dm, average="micro", zero_division=0),
        "ml_samples_f1": skm.f1_score(Y, Dm, average="samples", zero_division=0),
        "ml_hamming_loss": skm.hamming_loss(Y, Dm), "ml_subset_accuracy": skm.accuracy_score(Y, Dm),
        "ml_pred_cardinality": float(Dm.sum(1).mean()), "ml_true_cardinality": float(Y.sum(1).mean()),
        "ml_macro_brier": float(np.mean([cal.brier(Y[:, j], Pm[:, j]) for j in range(Y.shape[1])])),
        "ml_macro_ece": float(np.mean([cal.ece(Y[:, j], Pm[:, j]) for j in range(Y.shape[1])])),
    })
    aps = [skm.average_precision_score(Y[:, j], Pm[:, j]) for j in range(Y.shape[1]) if Y[:, j].any()]
    out["ml_macro_ap"] = float(np.mean(aps)) if aps else np.nan
    tox = yb == 1
    if tox.any():
        out["ml_toxic_only_macro_f1"] = skm.f1_score(Y[tox], Dm[tox], average="macro", zero_division=0)
    for j, l in enumerate(C.LABELS):
        out[f"f1_{l}"] = skm.f1_score(Y[:, j], Dm[:, j], zero_division=0)
        out[f"precision_{l}"] = skm.precision_score(Y[:, j], Dm[:, j], zero_division=0)
        out[f"recall_{l}"] = skm.recall_score(Y[:, j], Dm[:, j], zero_division=0)
        out[f"support_{l}"] = int(Y[:, j].sum())
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def change_metrics(yb, pb_a, pb_b, db_a, db_b, Dm_a, Dm_b, Y) -> dict:
    """Prediction consistency between two text versions of the same comments (not correctness)."""
    dp = np.abs(np.asarray(pb_b) - np.asarray(pb_a))
    cat_change = (Dm_a != Dm_b)
    fp_a, fp_b = ((Dm_a == 1) & (Y == 0)).sum(), ((Dm_b == 1) & (Y == 0)).sum()
    fn_a, fn_b = ((Dm_a == 0) & (Y == 1)).sum(), ((Dm_b == 0) & (Y == 1)).sum()
    dis = lambda db, Dm: float(np.mean(((db == 1) & (Dm.sum(1) == 0)) | ((db == 0) & (Dm.sum(1) > 0))))  # noqa: E731
    return {"binary_flip_rate": float(np.mean(db_a != db_b)),
            "flip_toxic_to_nontoxic": int(((db_a == 1) & (db_b == 0)).sum()),
            "flip_nontoxic_to_toxic": int(((db_a == 0) & (db_b == 1)).sum()),
            "mean_abs_dp": float(dp.mean()), "median_abs_dp": float(np.median(dp)),
            "comments_with_category_change": float(cat_change.any(1).mean()),
            "category_decision_changes": int(cat_change.sum()),
            "category_fp_change": int(fp_b - fp_a), "category_fn_change": int(fn_b - fn_a),
            "disagreement_rate_a": dis(db_a, Dm_a), "disagreement_rate_b": dis(db_b, Dm_b)}


def robustness(f_a, f_b, f_c=None, f_d=None) -> dict:
    deg = f_a - f_b
    out = {"absolute_degradation": deg, "relative_degradation": deg / f_a if f_a else np.nan}
    if f_d is not None:
        rec = f_d - f_b
        out["normalisation_recovery"] = rec
        out["recovery_fraction"] = rec / deg if deg > 0 else np.nan     # n/a when no degradation; never clipped
    if f_c is not None:
        out["clean_text_cost"] = f_a - f_c
    return out


# ------------------------------------------------------------------------------------------
# Vectorised paired bootstrap (resampling source comments; all versions of a comment stay together)
# ------------------------------------------------------------------------------------------
def boot_weights(n: int, n_boot: int = C.N_BOOT, seed: int = C.SEED, clusters=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if clusters is None:
        return rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(np.float64)
    uniq, inv = np.unique(clusters, return_inverse=True)
    cw = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot).astype(np.float64)
    return cw[:, inv]


def _wf1(W, y, d):
    """Weighted F1 of the positive class for every bootstrap row. y, d: (n,) 0/1."""
    tp = W @ (y * d); fp = W @ ((1 - y) * d); fn = W @ (y * (1 - d))
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)


def boot_binary_macro_f1(W, y, d):
    return 0.5 * (_wf1(W, y, d) + _wf1(W, 1 - y, 1 - d))


def boot_ml_macro_f1(W, Y, D):
    return np.mean([_wf1(W, Y[:, j], D[:, j]) for j in range(Y.shape[1])], axis=0)


def ci(x, alpha=0.05) -> tuple[float, float]:
    return float(np.percentile(x, 100 * alpha / 2)), float(np.percentile(x, 100 * (1 - alpha / 2)))


def paired_diff(W, fn, a_args, b_args) -> dict:
    """Bootstrap distribution of metric(a) - metric(b) on the same resampled comments."""
    diff = fn(W, *a_args) - fn(W, *b_args)
    lo, hi = ci(diff)
    return {"diff_boot_mean": float(diff.mean()), "ci_low": lo, "ci_high": hi,
            "p_two_sided": float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out
