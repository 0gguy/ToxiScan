"""Category-level error analysis and binary / multi-label consistency analysis (from saved predictions)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import p2config as C

IDENTITY_TERMS = ["hindu", "muslim", "musolman", "malaun", "malu", "islam", "allah", "mandir", "masjid", "puja",
                  "hasina", "khaleda", "tarique", "yunus", "awami", "league", "bnp", "jamaat", "india", "pakistan",
                  "kalo", "forsa", "bihari"]
_ID = re.compile(r"\b(" + "|".join(IDENTITY_TERMS) + r")", re.IGNORECASE)
_TOK = re.compile(r"[a-z]+")


def label_error_summary(Y, D, P) -> pd.DataFrame:
    rows = []
    tox = Y.sum(1) > 0
    for j, lab in enumerate(C.LABELS):
        y, d = Y[:, j], D[:, j]
        rows.append({"label": lab, "support": int(y.sum()), "predicted": int(d.sum()),
                     "tp": int(((y == 1) & (d == 1)).sum()), "fp": int(((y == 0) & (d == 1)).sum()),
                     "fn": int(((y == 1) & (d == 0)).sum()),
                     "fp_on_non_toxic_comments": int(((y == 0) & (d == 1) & ~tox).sum()),
                     "fp_on_other_toxic_comments": int(((y == 0) & (d == 1) & tox).sum()),
                     "f1_all": float(f1_score(y, d, zero_division=0)),
                     "f1_toxic_only": float(f1_score(y[tox], d[tox], zero_division=0)),
                     "over_prediction_ratio": float(d.sum() / max(y.sum(), 1))})
    return pd.DataFrame(rows)


def substitution_matrix(Y, D) -> pd.DataFrame:
    """Within the same comment: true label i missed (FN) while label j was wrongly predicted (FP)."""
    k = len(C.LABELS)
    M = np.zeros((k, k), dtype=int)
    for i in range(k):
        fn = (Y[:, i] == 1) & (D[:, i] == 0)
        for j in range(k):
            if i != j:
                M[i, j] = int((fn & (Y[:, j] == 0) & (D[:, j] == 1)).sum())
    return pd.DataFrame(M, index=[f"missed:{l}" for l in C.LABELS], columns=[f"predicted:{l}" for l in C.LABELS])


def cardinality(Y, D, tox_mask) -> pd.DataFrame:
    rows = []
    for subset, m in (("all", np.ones(len(Y), bool)), ("toxic_only", tox_mask)):
        a, p = Y[m].sum(1), D[m].sum(1)
        for c in range(0, 6):
            lab = f"{c}" if c < 5 else "5+"
            sel_a = (a == c) if c < 5 else (a >= 5)
            sel_p = (p == c) if c < 5 else (p >= 5)
            rows.append({"subset": subset, "n_labels": lab, "actual": int(sel_a.sum()), "predicted": int(sel_p.sum())})
        rows.append({"subset": subset, "n_labels": "mean", "actual": float(a.mean()), "predicted": float(p.mean())})
    return pd.DataFrame(rows)


def oov_rate(texts, train_texts) -> np.ndarray:
    vocab = {w for t in train_texts for w in _TOK.findall(t.lower())}
    out = []
    for t in texts:
        toks = _TOK.findall(t.lower())
        out.append(np.mean([w not in vocab for w in toks]) if toks else 0.0)
    return np.array(out)


def subgroup_errors(val, db, Dm, train_texts) -> pd.DataFrame:
    y, Y = val[C.BINARY].values, val[C.LABELS].values
    texts = val[C.TEXT].values
    has_id = np.array([bool(_ID.search(t)) for t in texts])
    oov = oov_rate(texts, train_texts)
    bins = pd.cut(oov, [-0.01, 0.0, 0.2, 0.4, 1.0], labels=["0%", "0-20%", "20-40%", ">40%"])
    rows = []
    subsets = {"identity_or_political_term": has_id, "no_identity_term": ~has_id}
    for b in bins.categories:
        subsets[f"oov_words_{b}"] = np.asarray(bins == b)
    for name, m in subsets.items():
        if m.sum() == 0:
            continue
        neg, pos = m & (y == 0), m & (y == 1)
        rows.append({"subset": name, "n": int(m.sum()), "toxic_rate": float(y[m].mean()),
                     "binary_macro_f1": float(f1_score(y[m], db[m], average="macro", zero_division=0)),
                     "false_positive_rate": float(db[neg].mean()) if neg.any() else np.nan,
                     "false_negative_rate": float(1 - db[pos].mean()) if pos.any() else np.nan,
                     "ml_macro_f1_toxic_only": float(f1_score(Y[pos], Dm[pos], average="macro", zero_division=0)) if pos.sum() > 20 else np.nan})
    return pd.DataFrame(rows)


def error_examples(val, pb, Pm, db, Dm, labels=("Troll-based", "Loathe-based", "Insult-based"), n=5) -> pd.DataFrame:
    rows = []
    y, Y = val[C.BINARY].values, val[C.LABELS].values
    for lab in labels:
        j = C.LABELS.index(lab)
        fn = np.flatnonzero((Y[:, j] == 1) & (Dm[:, j] == 0))
        fp = np.flatnonzero((Y[:, j] == 0) & (Dm[:, j] == 1))
        for kind, idx in (("missed", fn[np.argsort(Pm[fn, j])][:n]), ("over_predicted", fp[np.argsort(-Pm[fp, j])][:n])):
            for i in idx:
                rows.append({"label": lab, "error": kind, "pair_id": val["pair_id"].iloc[i], "text": val[C.TEXT].iloc[i][:200],
                             "p_label": float(Pm[i, j]), "p_toxic": float(pb[i]),
                             "true_labels": "+".join(l for l, v in zip(C.LABELS, Y[i]) if v) or "non-toxic",
                             "predicted_labels": "+".join(l for l, v in zip(C.LABELS, Dm[i]) if v) or "none"})
    for kind, idx in (("binary_false_negative", np.flatnonzero((y == 1) & (db == 0))),
                      ("binary_false_positive", np.flatnonzero((y == 0) & (db == 1)))):
        p = pb[idx]
        order = np.argsort(p) if kind.endswith("negative") else np.argsort(-p)
        for i in idx[order][:n]:
            rows.append({"label": "binary", "error": kind, "pair_id": val["pair_id"].iloc[i], "text": val[C.TEXT].iloc[i][:200],
                         "p_label": float(pb[i]), "p_toxic": float(pb[i]),
                         "true_labels": "+".join(l for l, v in zip(C.LABELS, Y[i]) if v) or "non-toxic",
                         "predicted_labels": "+".join(l for l, v in zip(C.LABELS, Dm[i]) if v) or "none"})
    return pd.DataFrame(rows)


def consistency(val, pb, Pm, db, Dm) -> tuple[pd.DataFrame, dict]:
    """Inconsistency rates and the effect of alternative reconciliation policies (reported, not applied)."""
    y, Y = val[C.BINARY].values, val[C.LABELS].values
    any_cat = Dm.sum(1) > 0
    a = (db == 0) & any_cat           # non-toxic but categories
    b = (db == 1) & ~any_cat          # toxic but no category
    rates = {"n": len(y), "inconsistent_total": int((a | b).sum()), "inconsistent_rate": float((a | b).mean()),
             "binary_non_toxic_but_categories": int(a.sum()), "binary_toxic_but_no_category": int(b.sum()),
             "of_which_truly_toxic_nontoxic_but_cat": int((a & (y == 1)).sum()),
             "of_which_truly_toxic_toxic_but_nocat": int((b & (y == 1)).sum())}
    policies = []
    def add(name, dbin, Dcat, note):
        policies.append({"policy": name, "binary_macro_f1": float(f1_score(y, dbin, average="macro")),
                         "ml_macro_f1": float(f1_score(Y, Dcat, average="macro", zero_division=0)),
                         "ml_macro_recall": float(np.mean([((Dcat[:, j] == 1) & (Y[:, j] == 1)).sum() / max(Y[:, j].sum(), 1)
                                                            for j in range(Y.shape[1])])),
                         "inconsistent_rate": float((((dbin == 0) & (Dcat.sum(1) > 0)) | ((dbin == 1) & (Dcat.sum(1) == 0))).mean()),
                         "note": note})
    add("P1_independent_with_flag (recommended)", db, Dm, "raw outputs kept; disagreement shown to moderator")
    gate = Dm * db[:, None]
    add("P2_gate_categories_by_binary", db, gate, "categories zeroed when binary is non-toxic")
    add("P3_binary_from_categories", any_cat.astype(int), Dm, "toxic iff any category predicted")
    # Noisy-OR toxicity from categories assumes independence; compare with the binary head.
    noisy_or = 1 - np.prod(1 - Pm, axis=1)
    from .calibration import brier, ece
    rates["noisy_or_vs_binary_head"] = {"brier_binary_head": brier(y, pb), "brier_noisy_or": brier(y, noisy_or),
                                        "ece_binary_head": ece(y, pb), "ece_noisy_or": ece(y, noisy_or),
                                        "mean_noisy_or": float(noisy_or.mean()), "mean_binary_head": float(pb.mean()),
                                        "observed_toxic_rate": float(y.mean())}
    return pd.DataFrame(policies), rates
