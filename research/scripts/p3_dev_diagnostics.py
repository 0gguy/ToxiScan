"""Development diagnostics (validation / training only): counterfactual sensitivity, subgroup robustness,
block-held-out P1 for the normalisation-aware candidate, and toxic vs non-toxic effects.

    .venv\\Scripts\\python.exe scripts\\p3_dev_diagnostics.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import emoji  # noqa: E402

from toxiscan import baselines as bs  # noqa: E402
from toxiscan.phase2 import counterfactual as cf  # noqa: E402
from toxiscan.phase2 import data as d2  # noqa: E402
from toxiscan.phase2 import diagnostics as dg  # noqa: E402
from toxiscan.phase2.analysis import _ID  # noqa: E402
from toxiscan.phase3 import dictionary as D, io, p3config as C  # noqa: E402
from toxiscan.phase3 import robust as R  # noqa: E402
from toxiscan.phase3 import train_classical as TC  # noqa: E402
from toxiscan.phase3.normalise import Normaliser  # noqa: E402
from toxiscan.phase3.scoring import EnsembleScorer, NormalisedScorer, P2BundleScorer, P3ClassicalScorer  # noqa: E402

TOK = re.compile(r"[a-z]+")


def scorers():
    n2 = Normaliser(D.load(C.DICTIONARIES / "dict_full_train.json"), "N2")
    ens_cfg = json.loads((C.MODELS / "ensemble_B3m_xlmr" / "ensemble_config.json").read_text())
    b4 = P2BundleScorer(C.P2_MODELS / "classical_B4cal")
    x = P2BundleScorer(C.P2_MODELS / "xlmr_E0_pw-sqrt_s42", "cuda")
    return {"B3o": P2BundleScorer(C.P2_MODELS / "classical_B3o"), "B4cal": b4,
            "B4cal+N2": NormalisedScorer(b4, n2, "B4cal+N2"),
            "B3n": P3ClassicalScorer(C.MODELS / "classical_B3n"), "B3aug": P3ClassicalScorer(C.MODELS / "classical_B3aug"),
            "XLMR": x, "ENS(rejected)": EnsembleScorer(P2BundleScorer(C.P2_MODELS / "classical_B3_matched"), x, ens_cfg)}


def counterfactual(sc):
    df = cf.build()
    items, summ = [], []
    for name, s in sc.items():
        pb, Pm = s.proba(df["text"].tolist())
        db, _ = s.decide(pb, Pm)
        it, sm = cf.evaluate(df, pb, db, name)
        items.append(it); summ.append(sm)
    pd.concat(items).to_csv(C.DIAGNOSTICS / "counterfactual_items.csv", index=False, encoding="utf-8-sig")
    out = pd.concat(summ)
    out.to_csv(C.DIAGNOSTICS / "counterfactual_summary.csv", index=False, encoding="utf-8-sig")
    return out


def subgroups(val, train):
    vocab = {w for t in train[C.TEXT] for w in TOK.findall(t.lower())}
    texts = val[C.TEXT].values
    oov = np.array([np.mean([w not in vocab for w in TOK.findall(t.lower())]) if TOK.findall(t.lower()) else 0 for t in texts])
    ntok = np.array([len(TOK.findall(t.lower())) for t in texts])
    masks = {"identity_or_political_term": np.array([bool(_ID.search(t)) for t in texts]),
             "no_identity_term": ~np.array([bool(_ID.search(t)) for t in texts]),
             "emoji_present": np.array([emoji.emoji_count(t) > 0 for t in texts]),
             "no_emoji": np.array([emoji.emoji_count(t) == 0 for t in texts]),
             "short_<=8_tokens": ntok <= 8, "long_>8_tokens": ntok > 8,
             "oov_0%": oov == 0, "oov_0-20%": (oov > 0) & (oov <= .2), "oov_>20%": oov > .2,
             "toxic": val[C.BINARY].values == 1, "non_toxic": val[C.BINARY].values == 0}
    bench = pd.read_csv(C.PERTURBATIONS / "validation_perturbations.csv", encoding="utf-8-sig", keep_default_na=False)
    idx = pd.Series(np.arange(len(val)), index=val.pair_id.values)
    rows = []
    for model in ("B3o", "B4cal", "B3n", "B3aug", "XLMR"):
        base = io.load_scores(C.PREDICTIONS / "dev_validation" / f"{model}__base.npz", expected_ids=val.pair_id)
        ben = io.load_scores(C.PREDICTIONS / "dev_validation" / f"{model}__bench.npz", expected_ids=bench.pair_id)
        sc_thr = {"B3o": ("phase2", "classical_B3o"), "B4cal": ("phase2", "classical_B4cal"),
                  "B3n": ("phase3", "classical_B3n"), "B3aug": ("phase3", "classical_B3aug"),
                  "XLMR": ("phase2", "xlmr_E0_pw-sqrt_s42")}[model]
        thr = json.loads((C.P2_MODELS.parent.parent / sc_thr[0] / "models" / sc_thr[1] / "thresholds.json").read_text())
        tb, tm = thr["binary_threshold"], np.array([thr["multilabel_thresholds"][l] for l in C.LABELS])
        for cond in ("SYN-S2", "TYP-S2", "NAT-S2"):
            g = bench[(bench.condition == cond) & (bench.status != "unchanged")]
            ii = idx.loc[g.pair_id].values
            pa, Pa = base["orig__pb"][ii], base["orig__pm"][ii]
            pp_, Pp = ben["pert__pb"][g.index.values], ben["pert__pm"][g.index.values]
            for sg, m in masks.items():
                mm = m[ii]
                if mm.sum() < 20:
                    continue
                yb, Y = val[C.BINARY].values[ii][mm], val[C.LABELS].values[ii][mm]
                A = R.full_metrics(yb, Y, pa[mm], Pa[mm], (pa[mm] >= tb).astype(int), (Pa[mm] >= tm).astype(int))
                B = R.full_metrics(yb, Y, pp_[mm], Pp[mm], (pp_[mm] >= tb).astype(int), (Pp[mm] >= tm).astype(int))
                rows.append({"model": model, "condition": cond, "subgroup": sg, "n": int(mm.sum()),
                             "n_toxic": int(yb.sum()), "unstable_lt30_positives": bool(yb.sum() < 30 or (len(yb) - yb.sum()) < 30),
                             "binary_macro_f1_A": A["binary_macro_f1"], "binary_macro_f1_B": B["binary_macro_f1"],
                             "ml_macro_f1_A": A["ml_macro_f1"], "ml_macro_f1_B": B["ml_macro_f1"],
                             "fpr_A": A["binary_fpr"], "fpr_B": B["binary_fpr"], "fnr_A": A["binary_fnr"], "fnr_B": B["binary_fnr"],
                             "mean_abs_dp": float(np.abs(pp_[mm] - pa[mm]).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(C.DIAGNOSTICS / "subgroup_robustness_dev.csv", index=False, encoding="utf-8-sig")
    return out


def p1_block(train):
    reg, purge = dg.block_folds(train)
    blocks = [dg.fit_mask(train, reg, name) for name in dg.REGIONS]
    folds = bs.cv_folds(train)
    rand = [(folds != k, folds == k) for k in range(5)]
    ident = lambda rows: (rows[C.TEXT].tolist(), rows, (lambda xs: list(xs)), 0)  # noqa: E731
    tabs = []
    for name, prep in (("B3_recipe_raw", ident), ("B3n_N2_fold_dictionaries", TC.prep_normalised("N2"))):
        b = TC.scheme_oof(train, blocks, prep)
        r = TC.scheme_oof(train, rand, prep)
        tabs.append(dg.compare_schemes(train, name, b[:2], r[:2]))
    out = pd.concat(tabs)
    out.to_csv(C.DIAGNOSTICS / "p1_block_vs_random_B3n.csv", index=False, encoding="utf-8-sig")
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    train, val = (x.reset_index(drop=True) for x in d2.load_dev())
    cfs = counterfactual(scorers())
    print(cfs[cfs.family == "ALL"].round(3).to_string())
    sg = subgroups(val, train)
    print(sg[sg.condition == "SYN-S2"].round(3).to_string())
    p1 = p1_block(train)
    print(p1[p1.region == "ALL (pooled)"].round(3).to_string())
