"""Protocol-s6 analyses on SAVED prediction files (no model is run): the six Holm-corrected primary
comparisons, calibration before/after perturbation, and per-category robustness tables.
Identical code is used for development (validation) and for the frozen test evaluation.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import io, p3config as C
from . import robust as R

BUNDLES = {"B3o": C.P2_MODELS / "classical_B3o", "B4cal": C.P2_MODELS / "classical_B4cal",
           "B2a": C.P2_MODELS / "classical_B2a", "B3_matched": C.P2_MODELS / "classical_B3_matched",
           "XLMR": C.P2_MODELS / "xlmr_E0_pw-sqrt_s42", "B3n": C.MODELS / "classical_B3n",
           "B3aug": C.MODELS / "classical_B3aug", "ENS": C.MODELS / "ensemble_B3m_xlmr"}


def thresholds(model: str) -> tuple[float, np.ndarray]:
    d = BUNDLES[model]
    t = (json.loads((d / "ensemble_config.json").read_text())["thresholds"] if model == "ENS"
         else json.loads((d / "thresholds.json").read_text()))
    return float(t["binary_threshold"]), np.array([t["multilabel_thresholds"][l] for l in C.LABELS], float)


def load(pred_dir, model: str, base: pd.DataFrame, bench: pd.DataFrame) -> dict:
    b = io.load_scores(pred_dir / f"{model}__base.npz", expected_ids=base.pair_id)
    p = io.load_scores(pred_dir / f"{model}__bench.npz", expected_ids=bench.pair_id)
    return {**b, **p, "thr": thresholds(model)}


def _dec(P, ver, rows=None):
    tb, tm = P["thr"]
    pb, pm = P[f"{ver}__pb"], P[f"{ver}__pm"]
    if rows is not None:
        pb, pm = pb[rows], pm[rows]
    return (pb >= tb).astype(int), (pm >= tm[None, :]).astype(int)


def cohort(base, bench, cond):
    g = bench[(bench.condition == cond) & (bench.status != "unchanged")]
    idx = pd.Series(np.arange(len(base)), index=base.pair_id.values)
    return g.index.values, idx.loc[g.pair_id].values


def primary(pred_dir, base, bench, n_boot=C.N_BOOT) -> pd.DataFrame:
    Y_all = base[C.LABELS].values.astype(int)
    P = {m: load(pred_dir, m, base, bench) for m in ("B3o", "XLMR", "B3n", "ENS")}
    rows = []
    # 1-2: relative ML degradation, B3o vs XLM-R (paired: same cohort, same resampled comments)
    for k, cond in ((1, "SYN-S2"), (2, "TYP-S2")):
        r, ii = cohort(base, bench, cond)
        Y = Y_all[ii]
        W = R.boot_weights(len(ii), n_boot)
        rel = {}
        point = {}
        for m in ("B3o", "XLMR"):
            fa = R.boot_ml_macro_f1(W, Y, _dec(P[m], "orig", ii)[1])
            fb = R.boot_ml_macro_f1(W, Y, _dec(P[m], "pert", r)[1])
            rel[m] = (fa - fb) / fa
            pa = R.boot_ml_macro_f1(np.ones((1, len(ii))), Y, _dec(P[m], "orig", ii)[1])[0]
            pb_ = R.boot_ml_macro_f1(np.ones((1, len(ii))), Y, _dec(P[m], "pert", r)[1])[0]
            point[m] = (pa - pb_) / pa
        d = rel["B3o"] - rel["XLMR"]
        rows.append({"id": k, "comparison": f"relative ML degradation B3o - XLM-R, {cond}",
                     "estimate": point["B3o"] - point["XLMR"], "ci_low": R.ci(d)[0], "ci_high": R.ci(d)[1],
                     "p_two_sided": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))), "n": len(ii)})
    # 3-4: N1 recovery (D_N1 - B), SYN-S2
    r, ii = cohort(base, bench, "SYN-S2")
    Y = Y_all[ii]
    W = R.boot_weights(len(ii), n_boot)
    for k, m in ((3, "B3o"), (4, "XLMR")):
        dd, db = _dec(P[m], "pert_N1", r)[1], _dec(P[m], "pert", r)[1]
        pd_ = R.paired_diff(W, R.boot_ml_macro_f1, (Y, dd), (Y, db))
        est = R.boot_ml_macro_f1(np.ones((1, len(r))), Y, dd)[0] - R.boot_ml_macro_f1(np.ones((1, len(r))), Y, db)[0]
        rows.append({"id": k, "comparison": f"N1 recovery (ML F1 D_N1 - B), {m}, SYN-S2", "estimate": est,
                     "ci_low": pd_["ci_low"], "ci_high": pd_["ci_high"], "p_two_sided": pd_["p_two_sided"], "n": len(r)})
    # 5-6: clean ML F1 vs B3o on the whole partition
    W = R.boot_weights(len(base), n_boot)
    for k, m in ((5, "B3n"), (6, "ENS")):
        da, db = _dec(P[m], "orig")[1], _dec(P["B3o"], "orig")[1]
        pd_ = R.paired_diff(W, R.boot_ml_macro_f1, (Y_all, da), (Y_all, db))
        one = np.ones((1, len(base)))
        est = R.boot_ml_macro_f1(one, Y_all, da)[0] - R.boot_ml_macro_f1(one, Y_all, db)[0]
        rows.append({"id": k, "comparison": f"clean ML F1 {m} - B3o", "estimate": est, "ci_low": pd_["ci_low"],
                     "ci_high": pd_["ci_high"], "p_two_sided": pd_["p_two_sided"], "n": len(base)})
    out = pd.DataFrame(rows)
    hp = R.holm(dict(zip(out.id, out.p_two_sided)))
    out["p_holm"] = out.id.map(hp)
    out["significant_holm_0.05"] = out.p_holm < 0.05
    out["practical"] = np.where(out.estimate.abs() < 0.005, "negligible",
                                np.where(out.estimate.abs() >= 0.01, "meaningful", "small"))
    return out


def subgroup_masks(texts, train_texts) -> dict:
    """Same subgroup definitions as the development diagnostics (identity terms, emoji, length, OOV)."""
    import re

    import emoji

    from ..phase2.analysis import _ID
    tok = re.compile(r"[a-z]+")
    vocab = {w for t in train_texts for w in tok.findall(str(t).lower())}
    toks = [tok.findall(str(t).lower()) for t in texts]
    oov = np.array([np.mean([w not in vocab for w in ws]) if ws else 0 for ws in toks])
    ntok = np.array([len(ws) for ws in toks])
    ident = np.array([bool(_ID.search(str(t))) for t in texts])
    emo = np.array([emoji.emoji_count(str(t)) > 0 for t in texts])
    return {"identity_or_political_term": ident, "no_identity_term": ~ident, "emoji_present": emo,
            "no_emoji": ~emo, "short_<=8_tokens": ntok <= 8, "long_>8_tokens": ntok > 8,
            "oov_0%": oov == 0, "oov_0-20%": (oov > 0) & (oov <= .2), "oov_>20%": oov > .2}


def subgroups(pred_dir, models, base, bench, train_texts, conds=("SYN-S2", "TYP-S2", "NAT-S2")) -> pd.DataFrame:
    masks = subgroup_masks(base[C.TEXT].tolist(), train_texts)
    yb_all = base[C.BINARY].values.astype(int)
    masks.update({"toxic": yb_all == 1, "non_toxic": yb_all == 0})
    Y_all = base[C.LABELS].values.astype(int)
    rows = []
    for m in models:
        P = load(pred_dir, m, base, bench)
        for cond in conds:
            r, ii = cohort(base, bench, cond)
            for sg, mk in masks.items():
                mm = mk[ii]
                if mm.sum() < 20:
                    continue
                yb, Y = yb_all[ii][mm], Y_all[ii][mm]
                res = {}
                for v, rows_ in (("A", ii), ("B", r)):
                    ver = "orig" if v == "A" else "pert"
                    pb, pm = P[f"{ver}__pb"][rows_][mm], P[f"{ver}__pm"][rows_][mm]
                    db, Dm = _dec(P, ver, rows_)
                    res[v] = R.full_metrics(yb, Y, pb, pm, db[mm], Dm[mm])
                rows.append({"model": m, "condition": cond, "subgroup": sg, "n": int(mm.sum()), "n_toxic": int(yb.sum()),
                             "unstable_lt30_positives": bool(yb.sum() < 30 or (len(yb) - yb.sum()) < 30),
                             **{f"{k}_{v}": res[v][k] for v in "AB" for k in
                                ("binary_macro_f1", "ml_macro_f1", "binary_fpr", "binary_fnr")}})
    return pd.DataFrame(rows)


def calibration_shift(long: pd.DataFrame, conds=("NAT-S2", "SYN-S2", "TYP-S2", "SYN-S3", "TYP-S3")) -> pd.DataFrame:
    L = long[long.condition.isin(conds) & long.version.isin(["A", "B", "D_N2"])]
    cols = ["binary_ece", "binary_brier", "binary_log_loss", "ml_macro_ece", "ml_macro_brier"]
    w = L.pivot_table(index=["model", "condition"], columns="version", values=cols)
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    for c in cols:
        w[f"{c}_change_B_minus_A"] = w[f"{c}_B"] - w[f"{c}_A"]
    return w.reset_index()


def per_category(long: pd.DataFrame, conds=("NAT-S2", "SYN-S2", "TYP-S2")) -> pd.DataFrame:
    L = long[long.condition.isin(conds) & long.version.isin(["A", "B", "D_N2"])]
    rows = []
    for (m, c), g in L.groupby(["model", "condition"]):
        g = g.set_index("version")
        for l in C.LABELS:
            r = {"model": m, "condition": c, "label": l, "support": int(g.loc["A", f"support_{l}"]),
                 "f1_A": g.loc["A", f"f1_{l}"], "f1_B": g.loc["B", f"f1_{l}"]}
            r["degradation"] = r["f1_A"] - r["f1_B"]
            if "D_N2" in g.index:
                r["f1_D_N2"] = g.loc["D_N2", f"f1_{l}"]
                r["recovery_N2"] = r["f1_D_N2"] - r["f1_B"]
            r["unstable_lt30_positives"] = r["support"] < 30
            rows.append(r)
    return pd.DataFrame(rows)
