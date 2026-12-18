"""Probability calibration and calibration metrics.

ECE definition used throughout: 15 equal-width bins on [0, 1];
ECE = sum_b (n_b / N) * |mean(y in b) - mean(p in b)|.  For the nine labels each label is
evaluated separately (one-vs-rest) and the macro average is reported.

Calibrators (all low-capacity, chosen to avoid over-fitting small calibration subsets):
* TemperatureScaler  p = sigmoid(logit / T); one T for the binary head and ONE shared T for
                     all nine label logits (neural models).
* PlattScaler        p = sigmoid(a * s + b) per output column (classical LR log-odds or SVM margins).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

from . import p2config as C

EPS = 1e-7


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(y, p) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    y = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_table(y, p, n_bins: int = C.ECE_BINS):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    rows = []
    for k in range(n_bins):
        m = b == k
        rows.append({"bin": k, "lo": edges[k], "hi": edges[k + 1], "n": int(m.sum()),
                     "mean_pred": float(p[m].mean()) if m.any() else np.nan,
                     "frac_pos": float(y[m].mean()) if m.any() else np.nan})
    return rows


def ece(y, p, n_bins: int = C.ECE_BINS) -> float:
    rows = reliability_table(y, p, n_bins)
    n = len(np.asarray(y))
    return float(sum(r["n"] / n * abs(r["frac_pos"] - r["mean_pred"]) for r in rows if r["n"] > 0))


def calibration_summary(y_bin, p_bin, Y_ml, P_ml, labels=C.LABELS) -> dict:
    out = {"binary_brier": brier(y_bin, p_bin), "binary_log_loss": log_loss(y_bin, p_bin),
           "binary_ece": ece(y_bin, p_bin)}
    per = {lab: {"brier": brier(Y_ml[:, j], P_ml[:, j]), "log_loss": log_loss(Y_ml[:, j], P_ml[:, j]),
                 "ece": ece(Y_ml[:, j], P_ml[:, j]), "support": int(Y_ml[:, j].sum())}
           for j, lab in enumerate(labels)}
    out["ml_macro_brier"] = float(np.mean([v["brier"] for v in per.values()]))
    out["ml_macro_log_loss"] = float(np.mean([v["log_loss"] for v in per.values()]))
    out["ml_macro_ece"] = float(np.mean([v["ece"] for v in per.values()]))
    out["per_label"] = per
    return out


# ------------------------------------------------------------------------------------------
class TemperatureScaler:
    """One temperature for the binary logit, one shared temperature for the nine label logits."""

    def __init__(self, t_bin: float = 1.0, t_ml: float = 1.0):
        self.t_bin, self.t_ml = t_bin, t_ml

    @staticmethod
    def _fit_t(z, y):
        z, y = np.asarray(z, float).ravel(), np.asarray(y, float).ravel()

        def nll(log_t):
            return log_loss(y, sigmoid(z / np.exp(log_t)))
        r = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
        return float(np.exp(r.x))

    def fit(self, z_bin, y_bin, Z_ml, Y_ml):
        self.t_bin = self._fit_t(z_bin, y_bin)
        self.t_ml = self._fit_t(Z_ml, Y_ml)
        return self

    def transform(self, z_bin, Z_ml):
        return sigmoid(np.asarray(z_bin) / self.t_bin), sigmoid(np.asarray(Z_ml) / self.t_ml)

    def to_dict(self):
        return {"method": "temperature_scaling", "t_binary": self.t_bin, "t_multilabel_shared": self.t_ml,
                "formula": "p = sigmoid(logit / T)"}

    @classmethod
    def from_dict(cls, d):
        return cls(d["t_binary"], d["t_multilabel_shared"])


class PlattScaler:
    """Per-column logistic map p = sigmoid(a*s + b). Columns: [binary, label_1..label_9]."""

    def __init__(self, a=None, b=None):
        self.a, self.b = a, b

    def fit(self, S, Y):
        S, Y = np.atleast_2d(np.asarray(S, float).T).T, np.atleast_2d(np.asarray(Y).T).T
        self.a, self.b = [], []
        for j in range(S.shape[1]):
            lr = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000)
            lr.fit(S[:, [j]], Y[:, j].astype(int))
            self.a.append(float(lr.coef_[0, 0])); self.b.append(float(lr.intercept_[0]))
        return self

    def transform(self, S):
        S = np.asarray(S, float)
        squeeze = S.ndim == 1
        S = S.reshape(-1, 1) if squeeze else S
        P = sigmoid(S * np.asarray(self.a)[None, :] + np.asarray(self.b)[None, :])
        return P.ravel() if squeeze else P

    def to_dict(self):
        return {"method": "platt_scaling", "a": self.a, "b": self.b, "formula": "p = sigmoid(a * score + b)"}

    @classmethod
    def from_dict(cls, d):
        return cls(d["a"], d["b"])
