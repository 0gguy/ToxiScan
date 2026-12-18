"""Source-shift, shortcut, subgroup/error and counterfactual diagnostics for Model C.

* block-held-out vs group-random CV (strongest classical recipe; Model A row regions R1-R4; leakage groups crossing
  regions purged; both instances of a pair always together; vectorisers fitted inside each region split);
* shortcut indicators: TRAINING label associations + validation error rates of frozen finalists (associations only);
* validation subgroups and per-category over/under-prediction for frozen finalists;
* existing Model A (Banglish) and Model B (Bangla) constructed counterfactual items scored by Model C finalists
  (AI-constructed, not human-validated; reported separately from genuine data).
"""
from __future__ import annotations

import collections
import json

import numpy as np
import pandas as pd

from .. import baselines as bsA
from .. import config
from ..model_b import classical as KB
from ..model_b import unicode_prep as U
from ..phase2 import diagnostics as dgA
from . import cfg as C
from . import data as D
from . import metrics as M
from . import textprep as TP
from .classical import FAMILIES, script_f1

MF = M.fast_macro_f1
RELIGIOUS = ["allah", "islam", "muslim", "hindu", "nobi", "nabi", "dhormo", "mondir", "masjid", "quran", "kafir", "malaun",
             "আল্লাহ", "ইসলাম", "মুসলিম", "মুসলমান", "হিন্দু", "নবী", "ধর্ম", "মন্দির", "মসজিদ", "কুরআন", "কাফের", "মালাউন"]
POLITICAL = ["awami", "league", "bnp", "hasina", "khaleda", "jamat", "jamaat", "shibir", "chatro", "sarkar", "mp", "minister",
             "আওয়ামী", "লীগ", "বিএনপি", "হাসিনা", "খালেদা", "জামাত", "শিবির", "ছাত্র", "সরকার", "এমপি", "মন্ত্রী"]
PRON_INFORMAL = ["tui", "tor", "tore", "toke", "তুই", "তোর", "তোরে", "তোকে"]
PRON_FORMAL = ["apni", "apnar", "apnake", "আপনি", "আপনার", "আপনাকে"]


def _has(words, terms):
    s = set(terms)
    return any(w.lower() in s for w in words)


# ============================================================================ block-held-out
def stage_block_cv():
    d = D.load()
    tr = d["train"]
    sel = json.loads((C.CONFIGS / "classical_selection.json").read_text(encoding="utf-8"))
    fam = sel["strongest_recipe"]
    hp = {t: tuple(sel["selected"][fam][t]) for t in ("binary", "multilabel")}
    X = np.array(TP.preprocess_many(tr.text, *sel["prep"]), dtype=object)
    reg, purge = dgA.block_folds(tr)
    purge.to_csv(C.DIAGNOSTICS / "block_regions_purge_table_instances.csv", index=False)
    n, L_ = len(tr), len(C.LABELS)
    sb, sm = np.zeros(n), np.zeros((n, L_))
    kb = {"C1": "B1", "C2a": "B2a", "C2b": "B2b", "C3": "B3", "C4": "B4"}[fam]
    for region in dgA.REGIONS:
        fm, tm = dgA.fit_mask(tr, reg, region)
        assert tr[fm].groupby("pair_id").size().eq(2).all() and tr[tm].groupby("pair_id").size().eq(2).all()
        v = KB.ALL_FAMILIES[kb]["vec"]()
        Xtr, Xte = v.fit_transform(X[fm]), v.transform(X[tm])
        for task, y in (("binary", tr[C.BINARY].values), ("multilabel", tr[C.LABELS].values)):
            clf = bsA.make_classifier(FAMILIES[fam]["clf"], hp[task][0], hp[task][1], task).fit(Xtr, y[fm])
            s = KB._score(clf, Xte, FAMILIES[fam]["clf"])
            if task == "binary":
                sb[tm] = s
            else:
                sm[tm] = s
    z = np.load(C.PREDICTIONS / f"oof__{FAMILIES[fam]['id']}.npz", allow_pickle=False)
    rows = []
    for scheme, (b, m) in (("block_heldout", (sb, sm)), ("group_random_cv", (z["binary"], z["multilabel"]))):
        for region in ["ALL (pooled)", *dgA.REGIONS]:
            mk = np.ones(n, bool) if region == "ALL (pooled)" else reg == region
            rb = script_f1(tr[C.BINARY].values[mk], (b[mk] >= 0).astype(int), tr.script.values[mk], "binary")
            rm = script_f1(tr[C.LABELS].values[mk], (m[mk] >= 0).astype(int), tr.script.values[mk], "multilabel")
            rows.append({"model": FAMILIES[fam]["id"], "scheme": scheme, "region": region, "n_instances": int(mk.sum()),
                         "n_pairs": int(tr.pair_id[mk].nunique()),
                         **{f"binary_{k}": v for k, v in rb.items()}, **{f"ml_{k}": v for k, v in rm.items()}})
    t = pd.DataFrame(rows)
    t.to_csv(C.DIAGNOSTICS / "block_vs_random_combined.csv", index=False)
    np.savez(C.PREDICTIONS / f"block_oof__{FAMILIES[fam]['id']}.npz", instance_id=np.asarray(tr.instance_id.values, dtype="U"),
             binary=sb, multilabel=sm)
    prior = {}
    pa = config.ARTIFACTS / "phase3" / "diagnostics" / "p1_block_vs_random_B3n.csv"
    pb = config.ARTIFACTS / "model_b" / "phase2" / "diagnostics" / "block_vs_random_B2b_aug.csv"
    for k, p in (("model_a_B3n_banglish", pa), ("model_b_B2b_aug_bangla", pb)):
        if p.exists():
            x = pd.read_csv(p)
            x = x[x.region == "ALL (pooled)"]
            prior[k] = x[[c for c in x.columns if c in ("scheme", "binary_macro_f1", "ml_macro_f1")]].round(4).to_dict("records")
    (C.DIAGNOSTICS / "block_prior_models_reference.json").write_text(json.dumps(prior, indent=1), encoding="utf-8")
    pooled = t[t.region == "ALL (pooled)"][["scheme", "ml_banglish", "ml_bangla", "ml_balanced", "binary_balanced"]]
    return {"model_c": pooled.round(4).to_dict("records"), "prior_specialists": prior}


# ============================================================================ features for subgroup / shortcut
def features(df: pd.DataFrame, train_vocab: dict | None = None, tok=None) -> pd.DataFrame:
    p1 = df.text.map(lambda t: U.p1(t))
    w = p1.map(TP.words)
    f = pd.DataFrame(index=df.index)
    f["script"] = df.script.values
    f["n_chars"] = p1.str.len()
    f["has_emoji"] = df.text.map(U.has_emoji)
    f["has_exclaim_or_question"] = p1.str.contains(r"[!?]")
    f["religious_term"] = w.map(lambda x: _has(x, RELIGIOUS))
    f["political_term"] = w.map(lambda x: _has(x, POLITICAL))
    f["informal_pronoun"] = w.map(lambda x: _has(x, PRON_INFORMAL))
    f["formal_pronoun"] = w.map(lambda x: _has(x, PRON_FORMAL))
    f["nfc_changes_text"] = df.text != df.text.map(lambda t: __import__("unicodedata").normalize("NFC", t))
    f["alignment_suspect"] = df.flag_alignment_suspect.values
    if train_vocab is not None:
        f["oov_share"] = [np.mean([x.lower() not in train_vocab[s] for x in ws]) if ws else 0.0 for ws, s in zip(w, df.script)]
    if tok is not None:
        f["xlmr_tokens_per_word"] = [len(tok(t, add_special_tokens=False)["input_ids"]) / max(1, len(t.split())) for t in p1]
    return f


def stage_shortcuts():
    d = D.load()
    tr = d["train"]
    f = features(tr)
    rows = []
    for s in C.SCRIPTS:
        m = f.script.values == s
        for feat in ("has_emoji", "has_exclaim_or_question", "religious_term", "political_term", "informal_pronoun", "formal_pronoun"):
            x = f[feat].values[m].astype(bool)
            for lab in [C.BINARY, *C.LABELS]:
                y = tr[lab].values[m]
                if x.sum() < 20:
                    continue
                rows.append({"script": s, "feature": feat, "label": lab, "n_with": int(x.sum()), "rate_with": float(y[x].mean()),
                             "rate_without": float(y[~x].mean()), "rate_ratio": float(y[x].mean() / max(1e-9, y[~x].mean()))})
    t = pd.DataFrame(rows)
    t.to_csv(C.DIAGNOSTICS / "shortcut_associations_train.csv", index=False)
    top = t[t.label != C.BINARY].assign(a=lambda x: (x.rate_ratio - 1).abs()).sort_values("a", ascending=False).head(12)
    return top[["script", "feature", "label", "n_with", "rate_with", "rate_without", "rate_ratio"]].round(3).to_dict("records")


def stage_subgroups():
    from transformers import AutoTokenizer
    from .valstage import FROZEN, load_val_preds
    d = D.load()
    tr, val = d["train"], d["val"]
    vocab = {s: set(w.lower() for t in tr[tr.script == s].text for w in TP.words(U.p1(t))) for s in C.SCRIPTS}
    tok = AutoTokenizer.from_pretrained(C.MODELS / "mc_xlmr_T3_s42" / "tokenizer")
    f = features(val, vocab, tok)
    fr = json.loads(FROZEN.read_text(encoding="utf-8"))["finalists"]
    names = [n for n, x in fr.items() if x["condition"] == "T3" and "s17" not in n]
    q = {s: (f.n_chars[f.script == s].quantile(.25), f.n_chars[f.script == s].quantile(.75)) for s in C.SCRIPTS}
    frag_hi = {s: f.xlmr_tokens_per_word[f.script == s].quantile(.75) for s in C.SCRIPTS}
    groups = {"all": lambda s: np.ones(len(val), bool),
              "short (<=Q1 chars)": lambda s: (f.n_chars <= q[s][0]).values, "long (>=Q3 chars)": lambda s: (f.n_chars >= q[s][1]).values,
              "emoji": lambda s: f.has_emoji.values, "no emoji": lambda s: ~f.has_emoji.values,
              "high OOV (>=30% words unseen in training script)": lambda s: (f.oov_share >= .3).values,
              "high XLM-R fragmentation (>=Q3 tokens/word)": lambda s: (f.xlmr_tokens_per_word >= frag_hi[s]).values,
              "religious term": lambda s: f.religious_term.values, "political term": lambda s: f.political_term.values,
              "informal pronoun": lambda s: f.informal_pronoun.values, "NFC changes text": lambda s: f.nfc_changes_text.values,
              "alignment suspect": lambda s: f.alignment_suspect.values}
    yb, Ym = val[C.BINARY].values, val[C.LABELS].values
    rows, cat = [], []
    for n in names:
        p = load_val_preds(n)
        db, Dm = p["decision_toxic"], p["decision_labels"]
        for s in C.SCRIPTS:
            sm_ = val.script.values == s
            for g, fn in groups.items():
                m = sm_ & fn(s)
                if m.sum() < 10:
                    continue
                neg, pos = m & (yb == 0), m & (yb == 1)
                rows.append({"model": n, "script": s, "subgroup": g, "n_instances": int(m.sum()), "n_toxic": int(pos.sum()),
                             "fpr": float(db[neg].mean()) if neg.any() else np.nan, "fnr": float(1 - db[pos].mean()) if pos.any() else np.nan,
                             "binary_macro_f1": MF(yb[m], db[m]), "ml_macro_f1": MF(Ym[m], Dm[m]),
                             "binary_category_disagreement": float((db[m].astype(bool) != Dm[m].any(1)).mean())})
            for j, lab in enumerate(C.LABELS):
                y, dd = Ym[sm_, j], Dm[sm_, j]
                cat.append({"model": n, "script": s, "label": lab, "support": int(y.sum()), "predicted": int(dd.sum()),
                            "over_minus_under": int(dd.sum() - y.sum()), "fp": int(((dd == 1) & (y == 0)).sum()),
                            "fn": int(((dd == 0) & (y == 1)).sum()), "f1": MF(y, dd) if y.any() else np.nan})
    pd.DataFrame(rows).to_csv(C.DIAGNOSTICS / "validation_subgroups.csv", index=False)
    pd.DataFrame(cat).to_csv(C.DIAGNOSTICS / "validation_category_errors.csv", index=False)
    t = pd.DataFrame(rows)
    return t[(t.model == "mc_xlmr_T3_s42")][["script", "subgroup", "n_instances", "fpr", "fnr", "ml_macro_f1"]].round(3).to_dict("records")


# ============================================================================ counterfactuals
def stage_counterfactual():
    from .scoring import load_bundle_scorer
    from .valstage import FROZEN
    a = pd.read_csv(config.ARTIFACTS / "phase3" / "diagnostics" / "counterfactual_items.csv", encoding="utf-8-sig", keep_default_na=False)
    b = pd.read_csv(config.ARTIFACTS / "model_b" / "phase2" / "diagnostics" / "counterfactual_items__R9c.csv", encoding="utf-8-sig",
                    keep_default_na=False)
    cols = ["item_id", "set_id", "family", "variant", "is_reference", "text", "expected_toxic", "valid"]
    items = pd.concat([a[cols].drop_duplicates("item_id").assign(source="Model A (Banglish, constructed)"),
                       b[cols].drop_duplicates("item_id").assign(source="Model B (Bangla, constructed)")], ignore_index=True)
    items = items[items.valid.astype(str).str.lower() == "true"].reset_index(drop=True)
    fr = json.loads(FROZEN.read_text(encoding="utf-8"))["finalists"]
    names = [n for n, x in fr.items() if x["condition"] == "T3" and "s17" not in n]
    route = np.array([TP.script_info(TP.preprocess(t, "P1"))["route_script"] or "banglish" for t in items.text])
    out = []
    for n in names:
        sc, post, _ = load_bundle_scorer(C.ROOT / fr[n]["bundle"], "cpu")
        sb, sm, _ = sc.logits(items.text.tolist())
        pb, Pm, db, Dm = post.apply(sb, sm, route)
        x = items.assign(model=n, p_toxic=pb, decision=db, n_categories=Dm.sum(1))
        x["set_key"] = x.source + "|" + x.set_id.astype(str)        # set ids are only unique within one source
        ref = x[x.is_reference.astype(str).str.lower() == "true"].drop_duplicates("set_key").set_index("set_key")
        x["ref_p"] = x.set_key.map(ref.p_toxic)
        x["ref_decision"] = x.set_key.map(ref.decision)
        x["abs_dp"] = (x.p_toxic - x.ref_p).abs()
        x["flip"] = (x.decision != x.ref_decision).astype(int)
        out.append(x)
    t = pd.concat(out, ignore_index=True)
    t.to_csv(C.DIAGNOSTICS / "counterfactual_items_modelC.csv", index=False, encoding="utf-8-sig")
    v = t[t.is_reference.astype(str).str.lower() != "true"]
    s = v.groupby(["model", "source", "family"]).agg(n=("item_id", "size"), flip_rate=("flip", "mean"),
                                                     mean_abs_dp=("abs_dp", "mean")).reset_index()
    s.to_csv(C.DIAGNOSTICS / "counterfactual_summary_modelC.csv", index=False)
    return s.groupby(["model", "source"]).agg(n=("n", "sum"), flip_rate=("flip_rate", "mean")).round(3).reset_index().to_dict("records")
