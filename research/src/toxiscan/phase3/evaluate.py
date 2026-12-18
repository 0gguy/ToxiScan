"""Condition matrix A-D for any set of pipelines on one partition + perturbation benchmark.

A original text · B perturbed text · C normalised original · D normalised perturbed.
Every pipeline sees the identical source cohort and identical perturbed strings. A pipeline that already
contains its own normaliser (B3n, B3aug) has C/D = not applicable.
The same code is used for development (validation) and for the single frozen test evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import io, p3config as C
from . import robust as R
from .scoring import NormalisedScorer


def collect(scorer, base: pd.DataFrame, bench: pd.DataFrame, normalisers: dict) -> dict:
    texts = base[C.TEXT].tolist()
    out = {"orig": scorer.proba(texts), "pert": scorer.proba(bench["perturbed"].tolist())}
    for nname, nm in normalisers.items():
        ns = NormalisedScorer(scorer, nm)
        out[f"orig_{nname}"] = ns.proba(texts)
        out[f"pert_{nname}"] = ns.proba(bench["perturbed"].tolist())
    out["thresholds"] = (scorer.t_bin, scorer.t_ml)
    return out


def save_preds(path, name, base, bench, P: dict):
    arrays = {}
    for k, v in P.items():
        if k == "thresholds":
            continue
        arrays[f"{k}__pb"], arrays[f"{k}__pm"] = v[0].astype(np.float32), v[1].astype(np.float32)
    base_keys = [k for k in arrays if k.startswith("orig")]
    io.save_scores(path / f"{name}__base.npz", base["pair_id"], **{k: arrays[k] for k in base_keys})
    io.save_scores(path / f"{name}__bench.npz", bench["pair_id"],
                   **{k: arrays[k] for k in arrays if k.startswith("pert")})


def summarise(name: str, P: dict, base: pd.DataFrame, bench: pd.DataFrame, normalisers: list[str],
              n_boot: int = C.N_BOOT, block_col: str | None = "source_row") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (metrics_long, robustness_summary)."""
    t_bin, t_ml = P["thresholds"]
    idx = pd.Series(np.arange(len(base)), index=base["pair_id"].values)
    yb_all, Y_all = base[C.BINARY].values.astype(int), base[C.LABELS].values.astype(int)
    dec = lambda pb, Pm: ((pb >= t_bin).astype(int), (Pm >= t_ml[None, :]).astype(int))  # noqa: E731
    long_rows, summ = [], []
    # clean full-partition rows
    for ver in ["orig"] + [f"orig_{n}" for n in normalisers]:
        if ver not in P:
            continue
        pb, Pm = P[ver]
        long_rows.append({"model": name, "condition": "CLEAN_ALL", "version": ver,
                          **R.full_metrics(yb_all, Y_all, pb, Pm, *dec(pb, Pm))})
    for cond, g in bench.groupby("condition", sort=False):
        g = g[g.status != "unchanged"]
        if g.empty:
            continue
        rows = g.index.values
        ii = idx.loc[g.pair_id].values
        yb, Y = yb_all[ii], Y_all[ii]
        versions = {"A": P["orig"], "B": tuple(a[rows] for a in P["pert"])}
        versions = {"A": tuple(a[ii] for a in P["orig"]), "B": tuple(a[rows] for a in P["pert"])}
        for n in normalisers:
            if f"orig_{n}" in P:
                versions[f"C_{n}"] = tuple(a[ii] for a in P[f"orig_{n}"])
                versions[f"D_{n}"] = tuple(a[rows] for a in P[f"pert_{n}"])
        decs = {k: dec(*v) for k, v in versions.items()}
        mets = {k: R.full_metrics(yb, Y, *versions[k], *decs[k]) for k in versions}
        for k, m in mets.items():
            long_rows.append({"model": name, "condition": cond, "version": k, **m})
        W = R.boot_weights(len(ii), n_boot)
        Wb = R.boot_weights(len(ii), n_boot, clusters=(base[block_col].values[ii] // 500)) if block_col else None
        chg = R.change_metrics(yb, versions["A"][0], versions["B"][0], decs["A"][0], decs["B"][0],
                               decs["A"][1], decs["B"][1], Y)
        for task, fn, key, targ in (("binary", R.boot_binary_macro_f1, "binary_macro_f1", yb),
                                    ("multilabel", R.boot_ml_macro_f1, "ml_macro_f1", Y)):
            j = 0 if task == "binary" else 1
            rec = {"model": name, "condition": cond, "task": task, "n_cohort": len(ii),
                   "n_partial": int((g.status == "partial").sum()),
                   "F1_A": mets["A"][key], "F1_B": mets["B"][key]}
            deg = R.paired_diff(W, fn, (targ, decs["A"][j]), (targ, decs["B"][j]))
            rec.update({"degradation": mets["A"][key] - mets["B"][key], "degradation_ci_low": deg["ci_low"],
                        "degradation_ci_high": deg["ci_high"], "degradation_p": deg["p_two_sided"],
                        "relative_degradation": (mets["A"][key] - mets["B"][key]) / mets["A"][key]})
            if Wb is not None:
                db_ = R.paired_diff(Wb, fn, (targ, decs["A"][j]), (targ, decs["B"][j]))
                rec.update({"degradation_block_ci_low": db_["ci_low"], "degradation_block_ci_high": db_["ci_high"]})
            for n in normalisers:
                if f"C_{n}" not in mets:
                    continue
                rob = R.robustness(mets["A"][key], mets["B"][key], mets[f"C_{n}"][key], mets[f"D_{n}"][key])
                rc = R.paired_diff(W, fn, (targ, decs[f"D_{n}"][j]), (targ, decs["B"][j]))
                cc = R.paired_diff(W, fn, (targ, decs["A"][j]), (targ, decs[f"C_{n}"][j]))
                rec.update({f"F1_C_{n}": mets[f"C_{n}"][key], f"F1_D_{n}": mets[f"D_{n}"][key],
                            f"recovery_{n}": rob["normalisation_recovery"], f"recovery_{n}_ci_low": rc["ci_low"],
                            f"recovery_{n}_ci_high": rc["ci_high"], f"recovery_{n}_p": rc["p_two_sided"],
                            f"recovery_fraction_{n}": rob["recovery_fraction"],
                            f"clean_cost_{n}": rob["clean_text_cost"], f"clean_cost_{n}_ci_low": cc["ci_low"],
                            f"clean_cost_{n}_ci_high": cc["ci_high"]})
            if task == "binary":
                rec.update(chg)
            summ.append(rec)
    return pd.DataFrame(long_rows), pd.DataFrame(summ)
