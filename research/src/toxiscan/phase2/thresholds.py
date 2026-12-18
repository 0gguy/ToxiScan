"""Decision-threshold selection (development data only).

Pre-declared objectives
* binary: maximise binary macro-F1 over the grid 0.10..0.90 (step 0.05); ties -> closest to 0.5.
* multi-label policies:
    default    0.5 for every label
    global     one threshold for all nine labels maximising multi-label macro-F1
    per_label  per-label F1-optimal threshold, SHRUNK towards the global threshold with weight
               w_j = n_pos_j / (n_pos_j + K) (K = 50) to avoid unstable thresholds for rare labels.
* the policy is chosen by group-disjoint cross-fitting inside the calibration data (fit the thresholds
  on one part, score them on the other), so the choice is not made on the data that fitted it.
  Ties within 0.003 -> the simpler policy (default < global < per_label).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from . import p2config as C

GRID = np.array(C.THRESHOLD_GRID)
POLICY_ORDER = ["default", "global", "per_label"]


def _closest_half(cands):
    cands = np.asarray(cands)
    return float(cands[np.argmin(np.abs(cands - 0.5))])


def select_binary(y, p) -> float:
    scores = np.array([f1_score(y, p >= t, average="macro", zero_division=0) for t in GRID])
    return _closest_half(GRID[np.isclose(scores, scores.max())])


def select_global(Y, P) -> float:
    scores = np.array([f1_score(Y, P >= t, average="macro", zero_division=0) for t in GRID])
    return _closest_half(GRID[np.isclose(scores, scores.max())])


def select_per_label(Y, P, k: int = C.THRESHOLD_SHRINK_K):
    g = select_global(Y, P)
    out = []
    for j in range(Y.shape[1]):
        s = np.array([f1_score(Y[:, j], P[:, j] >= t, zero_division=0) for t in GRID])
        raw = _closest_half(GRID[np.isclose(s, s.max())])
        n_pos = Y[:, j].sum()
        w = n_pos / (n_pos + k)
        out.append(round(float(w * raw + (1 - w) * g), 3))
    return np.array(out), g


def thresholds_for(policy: str, Y, P):
    if policy == "default":
        return np.full(Y.shape[1], 0.5)
    if policy == "global":
        return np.full(Y.shape[1], select_global(Y, P))
    if policy == "per_label":
        return select_per_label(Y, P)[0]
    raise ValueError(policy)


def apply(P, t):
    return (np.asarray(P) >= np.asarray(t)[None, :]).astype(int)


def choose_policy(Y, P, parts: np.ndarray) -> tuple[str, dict]:
    """Cross-fitting over the integer ``parts`` labels (group-disjoint). Returns (policy, scores)."""
    scores = {}
    for pol in POLICY_ORDER:
        vals = []
        for k in np.unique(parts):
            tr, te = parts != k, parts == k
            t = thresholds_for(pol, Y[tr], P[tr])
            vals.append(f1_score(Y[te], apply(P[te], t), average="macro", zero_division=0))
        scores[pol] = float(np.mean(vals))
    best = max(scores.values())
    for pol in POLICY_ORDER:            # simplest policy within 0.003 of the best
        if scores[pol] >= best - 0.003:
            return pol, scores
    return POLICY_ORDER[0], scores


def fit_thresholds(y_bin, p_bin, Y, P, parts) -> dict:
    policy, cv_scores = choose_policy(Y, P, parts)
    t_ml = thresholds_for(policy, Y, P)
    t_bin = select_binary(y_bin, p_bin)
    return {"binary_threshold": t_bin, "multilabel_policy": policy,
            "multilabel_thresholds": dict(zip(C.LABELS, map(float, t_ml))),
            "policy_crossfit_macro_f1": cv_scores, "grid": GRID.tolist(),
            "shrinkage_k": C.THRESHOLD_SHRINK_K}
