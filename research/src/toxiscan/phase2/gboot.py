"""Group-aware (cluster) bootstrap.

Whole leakage groups are resampled with replacement, so correlated near-duplicate comments are
kept together. ``cluster`` can also be a coarser unit (e.g. original 500-row source block) for a
sensitivity analysis of collection-batch correlation.
"""
from __future__ import annotations

import numpy as np


def _group_index(groups):
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    return members


def _resample(members, rng):
    pick = rng.integers(0, len(members), len(members))
    return np.concatenate([members[g] for g in pick])


def group_bootstrap(metric_fn, arrays: list, groups, n_boot: int = 2000, seed: int = 0) -> dict:
    """metric_fn(*[a[idx] for a in arrays]) -> float. Returns point estimate and percentile CI."""
    members = _group_index(groups)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = _resample(members, rng)
        vals[b] = metric_fn(*[np.asarray(a)[idx] for a in arrays])
    point = metric_fn(*[np.asarray(a) for a in arrays])
    return {"estimate": float(point), "ci_low": float(np.nanquantile(vals, 0.025)),
            "ci_high": float(np.nanquantile(vals, 0.975)), "n_clusters": len(members), "n_boot": n_boot}


def paired_group_bootstrap(metric_fn, y, pred_a, pred_b, groups, n_boot: int = 2000, seed: int = 0) -> dict:
    """Distribution of metric(A) - metric(B) using the SAME resampled groups for both models."""
    members = _group_index(groups)
    rng = np.random.default_rng(seed)
    y, pred_a, pred_b = map(np.asarray, (y, pred_a, pred_b))
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = _resample(members, rng)
        diffs[b] = metric_fn(y[idx], pred_a[idx]) - metric_fn(y[idx], pred_b[idx])
    point = metric_fn(y, pred_a) - metric_fn(y, pred_b)
    return {"diff": float(point), "ci_low": float(np.quantile(diffs, 0.025)),
            "ci_high": float(np.quantile(diffs, 0.975)), "prop_boot_diff_le_0": float((diffs <= 0).mean()),
            "n_clusters": len(members), "n_boot": n_boot}
