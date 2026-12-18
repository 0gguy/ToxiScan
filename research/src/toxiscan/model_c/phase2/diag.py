"""Prompt 2 diagnostics: block-held-out vs group-random CV for the augmentation recipe (section 19), subgroup / category errors and
counterfactual items for the new candidates (saved validation predictions only)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...phase2 import diagnostics as dgA
from ...phase3 import dictionary as DA
from .. import data as D
from ..classical import script_f1
from . import cfg as C
from . import declog as L
from . import norm as NZ
from .dev import augment, c3_spec, fit_scorer
from .io import save_json


def stage_block_cv_aug():
    """C3aug recipe: fit on region-complement + augmentation of those instances only; score the held-out region on clean text.
    [Assumption] augmentation dictionaries are the full-training ones (regions do not align with the CV folds); they only choose
    spelling variants, never labels. Scores are uncalibrated log-odds thresholded at 0, as in the Prompt 1 C3 block diagnostic."""
    d = D.load()
    tr = d["train"]
    spec = c3_spec()
    reg, _ = dgA.block_folds(tr)
    clusters, bsd = DA.clusters_from(NZ.banglish_dict("full")), NZ.make("full", "N1", d).b
    n = len(tr)
    sb, sm = np.zeros(n), np.zeros((n, len(C.LABELS)))
    audit = []
    for region in dgA.REGIONS:
        fm, tm = dgA.fit_mask(tr, reg, region)
        fit = tr[fm]
        aug = augment(fit, clusters, bsd)
        assert not (set(aug.pair_id) & set(tr[tm].pair_id))
        sc = fit_scorer(pd.concat([fit, aug[fit.columns]], ignore_index=True), spec=spec)
        b, m, _ = sc.logits(tr[tm].text.tolist())
        sb[tm], sm[tm] = b, m
        audit.append({"region": region, "n_fit": int(fm.sum()), "n_aug": len(aug), "n_heldout": int(tm.sum())})
    z = np.load(C.PREDICTIONS / "oof__modelC_union_lr_aug.npz", allow_pickle=False)
    rows = []
    for scheme, (b, m) in (("block_heldout", (sb, sm)), ("group_random_cv", (z["binary"], z["multilabel"]))):
        for region in ["ALL (pooled)", *dgA.REGIONS]:
            mk = np.ones(n, bool) if region == "ALL (pooled)" else reg == region
            rb = script_f1(tr[C.BINARY].values[mk], (b[mk] >= 0).astype(int), tr.script.values[mk], "binary")
            rm = script_f1(tr[C.LABELS].values[mk], (m[mk] >= 0).astype(int), tr.script.values[mk], "multilabel")
            rows.append({"model": "modelC_union_lr_aug", "scheme": scheme, "region": region, "n_instances": int(mk.sum()),
                         **{f"binary_{k}": v for k, v in rb.items()}, **{f"ml_{k}": v for k, v in rm.items()}})
    t = pd.DataFrame(rows)
    p1 = pd.read_csv(C.P1 / "diagnostics" / "block_vs_random_combined.csv")
    p1["model"] = p1["model"].astype(str) + " (Prompt 1, no augmentation)"
    both = pd.concat([p1[[c for c in t.columns if c in p1.columns]], t], ignore_index=True)
    both.to_csv(C.DIAGNOSTICS / "block_vs_random_C3aug.csv", index=False)
    pooled = both[both.region == "ALL (pooled)"][["model", "scheme", "ml_banglish", "ml_bangla", "ml_balanced", "binary_balanced"]]
    gap = {}
    for mdl, g in pooled.groupby("model"):
        v = g.set_index("scheme").ml_balanced
        gap[mdl] = float(v["group_random_cv"] - v["block_heldout"])
    rep = {"audit": audit, "pooled": pooled.round(4).to_dict("records"), "random_minus_block_ml_balanced": gap}
    save_json(rep, C.DIAGNOSTICS / "block_vs_random_C3aug.json")
    L.decision("MC2-DIAG-BLOCK", "block-held-out vs group-random computed for the C3aug recipe", **{k: v for k, v in rep.items() if k != "audit"})
    return rep


# ============================================================================ subgroups / category errors (saved validation predictions)
def _clean(k, val):
    """Clean validation predictions aligned to data.load()['val'] (P1 files for C3/C4/R2, CPU-fp32 file for R9, pool for C3aug)."""
    from .val import clean_preds, pool_preds, tid
    z = clean_preds(k)
    if z is not None:
        assert list(z["instance_id"]) == list(val.instance_id)
        return np.asarray(z["decision_toxic"]), np.asarray(z["decision_labels"]), np.asarray(z["p_toxic"])
    z = pool_preds(k)
    idx = {t: i for i, t in enumerate(z["text_id"])}
    j = [idx[tid(t)] for t in val.text]
    return np.asarray(z["decision_toxic"])[j], np.asarray(z["decision_labels"])[j], np.asarray(z["p_toxic"])[j]


def stage_subgroups2():
    from transformers import AutoTokenizer

    from ...model_b import unicode_prep as U
    from .. import diag as D1
    from .. import metrics as M
    from .. import textprep as TP
    d = D.load()
    tr, val = d["train"], d["val"]
    vocab = {s: set(w.lower() for t in tr[tr.script == s].text for w in TP.words(U.p1(t))) for s in C.SCRIPTS}
    tok = AutoTokenizer.from_pretrained(C.MODELS / "mc2_xlmr_T3_ep16_s42" / "tokenizer")
    f = D1.features(val, vocab, tok)
    q = {s: (f.n_chars[f.script == s].quantile(.25), f.n_chars[f.script == s].quantile(.75)) for s in C.SCRIPTS}
    groups = {"all": lambda s: np.ones(len(val), bool),
              "short (<=Q1 chars)": lambda s: (f.n_chars <= q[s][0]).values, "long (>=Q3 chars)": lambda s: (f.n_chars >= q[s][1]).values,
              "emoji": lambda s: f.has_emoji.values, "high OOV (>=30%)": lambda s: (f.oov_share >= .3).values,
              "religious term": lambda s: f.religious_term.values, "political term": lambda s: f.political_term.values,
              "informal pronoun": lambda s: f.informal_pronoun.values}
    yb, Ym = val[C.BINARY].values, val[C.LABELS].values
    rows, cat = [], []
    for k in ("C3", "C3aug", "R2", "R9"):
        db, Dm, _ = _clean(k, val)
        for s in C.SCRIPTS:
            sm_ = val.script.values == s
            for g, fn in groups.items():
                m = sm_ & fn(s)
                if m.sum() < 10:
                    continue
                neg, pos = m & (yb == 0), m & (yb == 1)
                rows.append({"model": k, "script": s, "subgroup": g, "n_instances": int(m.sum()),
                             "fpr": float(db[neg].mean()) if neg.any() else np.nan, "fnr": float(1 - db[pos].mean()) if pos.any() else np.nan,
                             "ml_macro_f1": M.fast_macro_f1(Ym[m], Dm[m])})
            for j, lab in enumerate(C.LABELS):
                y, dd = Ym[sm_, j], Dm[sm_, j]
                cat.append({"model": k, "script": s, "label": lab, "support": int(y.sum()), "predicted": int(dd.sum()),
                            "over_minus_under": int(dd.sum() - y.sum()), "fp": int(((dd == 1) & (y == 0)).sum()),
                            "fn": int(((dd == 0) & (y == 1)).sum()), "f1": M.fast_macro_f1(y, dd) if y.any() else np.nan})
    t, c = pd.DataFrame(rows), pd.DataFrame(cat)
    t.to_csv(C.DIAGNOSTICS / "validation_subgroups_prompt2.csv", index=False)
    c.to_csv(C.DIAGNOSTICS / "validation_category_errors_prompt2.csv", index=False)
    return t[t.model.isin(["C3aug", "R9"])].round(3).to_dict("records")


def stage_counterfactual2():
    """Constructed Model A / Model B counterfactual items (AI-constructed, not human-validated) scored by C3aug and R9 on CPU."""
    from ...config import ARTIFACTS
    from .. import textprep as TP
    from ..scoring import load_bundle_scorer
    a = pd.read_csv(ARTIFACTS / "phase3/diagnostics/counterfactual_items.csv", encoding="utf-8-sig", keep_default_na=False)
    b = pd.read_csv(ARTIFACTS / "model_b/phase2/diagnostics/counterfactual_items__R9c.csv", encoding="utf-8-sig", keep_default_na=False)
    cols = ["item_id", "set_id", "family", "variant", "is_reference", "text", "expected_toxic", "valid"]
    items = pd.concat([a[cols].drop_duplicates("item_id").assign(source="Model A (Banglish, constructed)"),
                       b[cols].drop_duplicates("item_id").assign(source="Model B (Bangla, constructed)")], ignore_index=True)
    items = items[items.valid.astype(str).str.lower() == "true"].reset_index(drop=True)
    route = np.array([TP.script_info(TP.preprocess(t, "P1"))["route_script"] or "banglish" for t in items.text])
    out = []
    for k, bdl in (("C3aug", C.MODELS / "modelC_union_lr_aug"), ("R9", C.MODELS / "mc2_xlmr_T3_ep16_s42")):
        sc, post, _ = load_bundle_scorer(bdl, "cpu")
        sb, sm, _ = sc.logits(items.text.tolist())
        pb, Pm, db, Dm = post.apply(sb, sm, route)
        x = items.assign(model=k, p_toxic=pb, decision=db, n_categories=Dm.sum(1))
        x["set_key"] = x.source + "|" + x.set_id.astype(str)
        ref = x[x.is_reference.astype(str).str.lower() == "true"].drop_duplicates("set_key").set_index("set_key")
        x["ref_p"], x["ref_decision"] = x.set_key.map(ref.p_toxic), x.set_key.map(ref.decision)
        x["abs_dp"] = (x.p_toxic - x.ref_p).abs()
        x["flip"] = (x.decision != x.ref_decision).astype(int)
        out.append(x)
    t = pd.concat(out, ignore_index=True)
    t.to_csv(C.DIAGNOSTICS / "counterfactual_items_prompt2.csv", index=False, encoding="utf-8-sig")
    v = t[t.is_reference.astype(str).str.lower() != "true"]
    s = v.groupby(["model", "source", "family"]).agg(n=("item_id", "size"), flip_rate=("flip", "mean"), mean_abs_dp=("abs_dp", "mean")).reset_index()
    p1 = C.P1 / "diagnostics/counterfactual_summary_modelC.csv"
    if p1.exists():
        s = pd.concat([pd.read_csv(p1).assign(prompt="P1"), s.assign(prompt="P2")], ignore_index=True)
    s.to_csv(C.DIAGNOSTICS / "counterfactual_summary_prompt2.csv", index=False)
    return s.groupby(["prompt", "model", "source"]).agg(n=("n", "sum"), flip_rate=("flip_rate", "mean")).round(3).reset_index().to_dict("records")
