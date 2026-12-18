"""Metric functions for the binary and multi-label tasks.

Undefined-metric policy (applies everywhere):
* precision / recall / F1 use ``zero_division=0``: if a model predicts no
  positives for a label, its precision for that label is reported as 0 (and
  counted in ``n_labels_without_predicted_positives``).
* ROC-AUC and average precision are reported as NaN when the true labels
  contain only one class (cannot happen with the current validation set, where
  every label has >= 92 positives).
* For LinearSVC models ``score`` is the signed distance to the hyperplane
  (decision_function), NOT a probability. Ranking metrics (ROC-AUC, AP) are
  valid for such scores; probability-based metrics are not computed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics as skm


def _safe(fn, *args, **kw):
    try:
        if len(np.unique(args[0])) < 2:
            return np.nan
        return float(fn(*args, **kw))
    except ValueError:
        return np.nan


def binary_metrics(y_true, y_pred, score=None) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": skm.accuracy_score(y_true, y_pred),
        "balanced_accuracy": skm.balanced_accuracy_score(y_true, y_pred),
        "precision_toxic": skm.precision_score(y_true, y_pred, zero_division=0),
        "recall_toxic": skm.recall_score(y_true, y_pred, zero_division=0),
        "f1_toxic": skm.f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": skm.f1_score(y_true, y_pred, average="macro", zero_division=0),
        "roc_auc": _safe(skm.roc_auc_score, y_true, score) if score is not None else np.nan,
        "average_precision": _safe(skm.average_precision_score, y_true, score) if score is not None else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def multilabel_metrics(Y_true, Y_pred, S=None, label_names=None) -> tuple[dict, pd.DataFrame]:
    """Returns (summary dict, per-label table)."""
    Y_true = np.asarray(Y_true).astype(int)
    Y_pred = np.asarray(Y_pred).astype(int)
    k = Y_true.shape[1]
    label_names = label_names or [f"label_{i}" for i in range(k)]
    p, r, f, sup = skm.precision_recall_fscore_support(Y_true, Y_pred, average=None, zero_division=0)
    per = pd.DataFrame({"label": label_names, "precision": p, "recall": r, "f1": f, "support": sup,
                        "predicted_positive": Y_pred.sum(axis=0)})
    cm = skm.multilabel_confusion_matrix(Y_true, Y_pred)
    per["tn"], per["fp"], per["fn"], per["tp"] = cm[:, 0, 0], cm[:, 0, 1], cm[:, 1, 0], cm[:, 1, 1]
    if S is not None:
        S = np.asarray(S)
        per["average_precision"] = [_safe(skm.average_precision_score, Y_true[:, j], S[:, j]) for j in range(k)]
        per["roc_auc"] = [_safe(skm.roc_auc_score, Y_true[:, j], S[:, j]) for j in range(k)]
    summary = {
        "macro_f1": skm.f1_score(Y_true, Y_pred, average="macro", zero_division=0),
        "micro_f1": skm.f1_score(Y_true, Y_pred, average="micro", zero_division=0),
        "weighted_f1": skm.f1_score(Y_true, Y_pred, average="weighted", zero_division=0),
        "macro_precision": skm.precision_score(Y_true, Y_pred, average="macro", zero_division=0),
        "macro_recall": skm.recall_score(Y_true, Y_pred, average="macro", zero_division=0),
        "hamming_loss": skm.hamming_loss(Y_true, Y_pred),
        "subset_accuracy": skm.accuracy_score(Y_true, Y_pred),
        "macro_average_precision": float(np.nanmean(per["average_precision"])) if S is not None else np.nan,
        "macro_roc_auc": float(np.nanmean(per["roc_auc"])) if S is not None else np.nan,
        "n_labels_without_predicted_positives": int((per["predicted_positive"] == 0).sum()),
    }
    summary = {k2: float(v) if isinstance(v, (np.floating, float)) else v for k2, v in summary.items()}
    return summary, per


def bootstrap_ci(metric_fn, y_true, y_pred, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI for a metric computed over resampled validation rows."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = metric_fn(y_true[idx], y_pred[idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap_diff(metric_fn, y_true, pred_a, pred_b, n_boot: int = 1000, seed: int = 0):
    """Bootstrap distribution of metric(A) - metric(B) on the same resampled rows."""
    rng = np.random.default_rng(seed)
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    n = len(y_true)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = metric_fn(y_true[idx], pred_a[idx]) - metric_fn(y_true[idx], pred_b[idx])
    return {"mean_diff": float(diffs.mean()), "ci_low": float(np.quantile(diffs, 0.025)),
            "ci_high": float(np.quantile(diffs, 0.975)), "p_a_not_better": float((diffs <= 0).mean())}


def macro_f1_ml(Y_true, Y_pred):
    return skm.f1_score(Y_true, Y_pred, average="macro", zero_division=0)


def macro_f1_bin(y_true, y_pred):
    return skm.f1_score(y_true, y_pred, average="macro", zero_division=0)
