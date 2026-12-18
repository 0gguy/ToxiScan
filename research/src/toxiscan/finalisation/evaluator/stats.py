"""Paired cluster bootstrap and Holm correction for the frozen coordinated comparison family.

Resampling unit: held-out LEAKAGE GROUPS (every pair of a group, both script instances and every perturbed variant of a pair move
together; multiplicities are per pair). Sensitivity: contiguous source-row blocks (source_row // 500). Two-sided bootstrap p =
min(1, 2 * min(P(d <= 0), P(d >= 0))). Intervals: 2.5 / 97.5 percentiles. Bootstrap intervals cover evaluation-sample variation
only, NOT training-seed variance; non-significance does not establish equivalence.
"""
from __future__ import annotations

import numpy as np

from .metrics import w_bin_f1, w_ml_f1


def holm(p: dict) -> dict:
    items = sorted(p.items(), key=lambda kv: kv[1])
    out, run, m = {}, 0.0, len(items)
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


class ClusterBoot:
    def __init__(self, pair_ids, cluster_of_pair: dict, n_boot: int, seed: int):
        self.pairs = list(pair_ids)
        key = np.array([cluster_of_pair[p] for p in self.pairs])
        uniq, inv = np.unique(key, return_inverse=True)
        rng = np.random.default_rng(seed)
        cnt = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(n_boot)])
        self.mult = cnt[:, inv].astype(float)                    # (n_boot, n_pairs)
        self.pidx = {p: i for i, p in enumerate(self.pairs)}
        self.n_clusters, self.n_boot = len(uniq), n_boot
        self._idx = {}

    def weights(self, b, pair_ids):
        """Per-row multiplicity for rows identified by pair id (b=None -> all ones). Index arrays cached per row list."""
        if b is None:
            return np.ones(len(pair_ids))
        k = id(pair_ids)
        if k not in self._idx:
            self._idx[k] = (pair_ids, np.array([self.pidx[p] for p in pair_ids], int))   # keep a reference: id stays valid
        return self.mult[b, self._idx[k][1]]


TASK = {"ml_macro_f1": ("Y", "Dm", w_ml_f1), "binary_macro_f1": ("yb", "db", w_bin_f1)}


def cell_f1(cell: dict, version: str, metric: str, w) -> float:
    ykey, dkey, fn = TASK[metric]
    return fn(cell[ykey], cell[version][dkey], w)


def estimate(spec: dict, cells: dict, boot: ClusterBoot | None, b) -> float:
    """cells[(system, script, condition)] = {'pairs', 'Y', 'yb', 'clean': Pred, 'pert': Pred (conditions only)}.
    system = a candidate name (e.g. 'C3aug') or 'SPEC' (A+B specialist reference: Model A on Banglish, Model B on Bangla).
    Estimand sign: a - b (for degradation: degradation(a) - degradation(b); positive = a degrades MORE)."""
    m, t, A, B = spec["metric"], spec["type"], spec["a"], spec["b"]

    def f(sys_, script, cond, version):
        c = cells[(sys_, script, cond)]
        return cell_f1(c, version, m, boot.weights(b, c["pairs"]) if boot else None)

    if t == "clean_diff":
        return f(A, spec["script"], "CLEAN", "clean") - f(B, spec["script"], "CLEAN", "clean")
    if t == "balanced_clean_diff":
        return np.mean([f(A, s, "CLEAN", "clean") for s in ("banglish", "bangla")]) -             np.mean([f(B, s, "CLEAN", "clean") for s in ("banglish", "bangla")])
    if t == "worst_clean_diff":
        return min(f(A, s, "CLEAN", "clean") for s in ("banglish", "bangla")) -             min(f(B, s, "CLEAN", "clean") for s in ("banglish", "bangla"))
    if t == "degradation_diff":
        s, cond = spec["script"], spec["condition"]
        return (f(A, s, cond, "clean") - f(A, s, cond, "pert")) - (f(B, s, cond, "clean") - f(B, s, cond, "pert"))
    if t == "rbal_diff":
        cs = [(s, c) for s in ("banglish", "bangla") for c in spec["conditions"]]
        return np.mean([f(A, s, c, "pert") for s, c in cs]) - np.mean([f(B, s, c, "pert") for s, c in cs])
    raise ValueError(t)


def run_family(specs: list[dict], cells: dict, group_boot: ClusterBoot, block_boot: ClusterBoot, holm_family: bool = True,
               p_values: bool = True) -> list[dict]:
    rows, praw = [], {}
    for sp in specs:
        est = float(estimate(sp, cells, None, None))
        vg = np.array([estimate(sp, cells, group_boot, b) for b in range(group_boot.n_boot)])
        vb = np.array([estimate(sp, cells, block_boot, b) for b in range(block_boot.n_boot)])
        p = float(min(1.0, 2 * min((vg <= 0).mean(), (vg >= 0).mean()))) if p_values else None
        if p_values:
            praw[sp["id"]] = p
        rows.append({**{k: v for k, v in sp.items() if k != "conditions"}, "conditions": ",".join(sp.get("conditions", [])),
                     "estimate": est, "group_ci_low": float(np.quantile(vg, .025)), "group_ci_high": float(np.quantile(vg, .975)),
                     "block_ci_low": float(np.quantile(vb, .025)), "block_ci_high": float(np.quantile(vb, .975)),
                     "p_two_sided_boot": p, "n_group_clusters": group_boot.n_clusters, "n_block_clusters": block_boot.n_clusters,
                     "n_boot": group_boot.n_boot})
    if holm_family and p_values:
        adj = holm(praw)
        for r in rows:
            r["p_holm"] = adj[r["id"]]
    return rows
