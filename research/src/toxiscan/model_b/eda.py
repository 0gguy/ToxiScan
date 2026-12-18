"""Bangla-specific EDA, paired Bangla/Banglish analysis and Unicode analysis.

Scope: the official TRAINING partition only (7,092 pairs) unless a function says otherwise.
Every function returns plain DataFrames / dicts; the stage script saves them with their figures.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

from . import mb_config as C
from . import unicode_prep as U

HASANTA = "্"
_LATIN_RE = re.compile(r"[A-Za-z]")
_BENG_RE = re.compile(r"[ঀ-৿]")
_BENG_DIGIT_RE = re.compile(r"[০-৯]")
_LATIN_DIGIT_RE = re.compile(r"[0-9]")
_REPEAT_RE = re.compile(r"(.)\1{2,}")
_PUNCT_CATS = ("Pc", "Pd", "Ps", "Pe", "Pi", "Pf", "Po")
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z]+")
_BENG_TOKEN_RE = re.compile(r"[ঀ-৿‌‍]+")
_MIXED_TOKEN_RE = re.compile(r"(?=\S*[A-Za-z])(?=\S*[ঀ-৿])\S+")
DEP_VOWEL_SIGNS = set("ািীুূৃৄেৈোৌৗ")
CONSONANTS = set(chr(c) for c in range(0x0995, 0x09b9 + 1)) | {"ড়", "ঢ়", "য়", "ৎ"}


def words(t: str) -> list[str]:
    return U.bangla_words(t)


# =============================================================================================
# 1. Structure and quality
# =============================================================================================
def structure(train: pd.DataFrame) -> dict:
    t = train[C.TEXT]
    norm = t.map(lambda s: U.p1(s).lower())
    out = {
        "n_rows": int(len(train)), "n_columns": int(train.shape[1]),
        "dtypes": {c: str(d) for c, d in train.dtypes.items()},
        "missing_text": int(t.isna().sum()), "empty_or_whitespace_text": int((t.str.strip() == "").sum()),
        "exact_duplicate_texts_extra_copies": int(t.duplicated().sum()),
        "p1_lowercase_duplicate_texts_extra_copies": int(norm.duplicated().sum()),
        "rows_in_multi_member_leakage_groups": int((train.group_size > 1).sum()),
        "alignment_suspect_pairs": int(train.flag_alignment_suspect.sum()),
        "bangla_text_with_latin_chars": int(train.flag_bangla_has_latin_chars.sum()),
        "binary_toxic": int(train[C.BINARY].sum()), "binary_non_toxic": int((train[C.BINARY] == 0).sum()),
        "toxic_rate": float(train[C.BINARY].mean()),
    }
    # duplicates with different labels inside train (should be none after cleaning, except via groups)
    lab = train[C.LABELS].astype(str).agg("".join, axis=1)
    g = pd.DataFrame({"t": t, "lab": lab}).groupby("t").lab.nunique()
    out["exact_duplicate_texts_with_different_label_vectors"] = int((g > 1).sum())
    return out


def label_tables(train: pd.DataFrame) -> dict:
    Y = train[C.LABELS].values
    card = Y.sum(1)
    tox = train[C.BINARY].values == 1
    dist = pd.DataFrame({"label": C.LABELS, "count": Y.sum(0), "rate_all": Y.mean(0),
                         "rate_among_toxic": Y[tox].mean(0),
                         "single_label_count": [(Y[:, j] == 1)[card == 1].sum() for j in range(len(C.LABELS))]})
    cardinality = pd.Series(card[tox]).value_counts().sort_index().rename_axis("n_labels").reset_index(name="count")
    co = pd.DataFrame(Y.T @ Y, index=C.LABELS, columns=C.LABELS)
    # conditional P(col | row)
    cond = co.div(np.diag(co.values), axis=0)
    return {"distribution": dist, "cardinality_toxic": cardinality, "cooccurrence": co,
            "cooccurrence_conditional": cond,
            "summary": {"single_label_toxic": int((card == 1).sum()), "multi_label_toxic": int((card > 1).sum()),
                        "mean_cardinality_toxic": float(card[tox].mean()), "max_cardinality": int(card.max())}}


# =============================================================================================
# 2. Linguistic characteristics
# =============================================================================================
def per_comment_features(texts: pd.Series, banglish: pd.Series | None = None) -> pd.DataFrame:
    rows = []
    for t in texts:
        p1 = U.p1(t)
        ws = words(p1)
        letters = [c for c in p1 if c.isalpha() or unicodedata.category(c) in ("Mn", "Mc")]
        n_beng = len(_BENG_RE.findall(p1))
        n_lat = len(_LATIN_RE.findall(p1))
        ems = U.emoji_list(p1)
        rows.append({
            "n_chars": len(t), "n_chars_p1": len(p1), "n_words": len(ws),
            "n_emoji": len(ems), "has_emoji": len(ems) > 0,
            "n_punct": sum(unicodedata.category(c) in _PUNCT_CATS for c in p1),
            "n_danda": p1.count("।"), "n_question": p1.count("?"), "n_exclaim": p1.count("!"),
            "n_bengali_digits": len(_BENG_DIGIT_RE.findall(p1)), "n_latin_digits": len(_LATIN_DIGIT_RE.findall(p1)),
            "n_bengali_chars": n_beng, "n_latin_letters": n_lat,
            "latin_share_of_letters": n_lat / max(1, n_beng + n_lat),
            "has_latin": n_lat > 0, "n_latin_tokens": len(_LATIN_TOKEN_RE.findall(p1)),
            "n_mixed_script_tokens": len(_MIXED_TOKEN_RE.findall(p1)),
            "n_hasanta": p1.count(HASANTA), "n_zwj": p1.count(U.ZWJ), "n_zwnj": p1.count(U.ZWNJ),
            "n_vowel_signs": sum(c in DEP_VOWEL_SIGNS for c in p1),
            "has_repeat3": bool(_REPEAT_RE.search(p1)),
            "nfc_differs": unicodedata.normalize("NFC", t) != t,
            "nfkc_differs_from_nfc": unicodedata.normalize("NFKC", t) != unicodedata.normalize("NFC", t),
            "n_format_chars": sum(unicodedata.category(c) == "Cf" and c not in (U.ZWJ, U.ZWNJ) for c in t),
            "n_unicode_space_variants": sum(c.isspace() and c not in (" ", "\n") for c in t),
            "n_newlines": t.count("\n"),
        })
    return pd.DataFrame(rows, index=texts.index)


def length_summary(feat: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    rows = []
    for col in ("n_chars", "n_words"):
        for name, m in (("all", np.ones(len(y), bool)), ("toxic", y == 1), ("non_toxic", y == 0)):
            v = feat.loc[m, col]
            rows.append({"measure": col, "group": name, "n": int(m.sum()), "mean": v.mean(), "median": v.median(),
                         "p90": v.quantile(.9), "p95": v.quantile(.95), "p99": v.quantile(.99), "max": v.max()})
    mw = {col: stats.mannwhitneyu(feat.loc[y == 1, col], feat.loc[y == 0, col]) for col in ("n_chars", "n_words")}
    df = pd.DataFrame(rows)
    df["mannwhitney_p_toxic_vs_non"] = df.measure.map({k: v.pvalue for k, v in mw.items()})
    return df


def vocabulary(texts: pd.Series) -> tuple[dict, pd.DataFrame]:
    cnt = Counter(w for t in texts for w in words(U.p1(t)))
    freq = pd.DataFrame(cnt.most_common(), columns=["token", "count"])
    n_tok = int(freq["count"].sum())
    summ = {"n_tokens": n_tok, "n_types": int(len(freq)), "type_token_ratio": len(freq) / max(n_tok, 1),
            "singletons": int((freq["count"] == 1).sum()), "singleton_share_of_types": float((freq["count"] == 1).mean()),
            "types_seen_le_2": int((freq["count"] <= 2).sum()),
            "top100_token_coverage": float(freq["count"].head(100).sum() / n_tok),
            "latin_only_types": int(freq.token.str.fullmatch(r"[A-Za-z]+").sum()),
            "bengali_types": int(freq.token.map(lambda w: bool(_BENG_RE.search(w))).sum())}
    return summ, freq


def category_tokens(train: pd.DataFrame, min_count: int = 5, top: int = 15) -> pd.DataFrame:
    """Weighted log-odds with an informative Dirichlet prior (Monroe et al. 2008): label vs non-toxic.
    Association only; it does not show that a classifier relies on a word."""
    toks = [set(words(U.p1(t))) for t in train[C.TEXT]]            # document frequency
    base = Counter(w for s in toks for w in s)
    vocab = {w for w, c in base.items() if c >= min_count}
    nontox = train[C.BINARY].values == 0
    rows = []
    a0 = sum(base[w] for w in vocab)
    for lab in C.LABELS + ["__toxic_any__"]:
        m = train[C.BINARY].values == 1 if lab == "__toxic_any__" else train[lab].values == 1
        ci = Counter(w for s, mm in zip(toks, m) if mm for w in s if w in vocab)
        cj = Counter(w for s, mm in zip(toks, nontox) if mm for w in s if w in vocab)
        ni, nj = sum(ci.values()), sum(cj.values())
        res = []
        for w in vocab:
            aw = base[w]
            yi, yj = ci[w], cj[w]
            d = (math.log((yi + aw) / (ni + a0 - yi - aw)) - math.log((yj + aw) / (nj + a0 - yj - aw)))
            var = 1 / (yi + aw) + 1 / (yj + aw)
            res.append((w, d / math.sqrt(var), yi, yj))
        res.sort(key=lambda r: -r[1])
        for rank, (w, z, yi, yj) in enumerate(res[:top]):
            rows.append({"label": lab, "rank": rank + 1, "token": w, "z_log_odds": z, "docs_with_label": yi,
                         "docs_non_toxic": yj})
    return pd.DataFrame(rows)


def emoji_table(train: pd.DataFrame, top: int = 25) -> pd.DataFrame:
    tox = train[C.BINARY].values == 1
    c_t, c_n = Counter(), Counter()
    for t, is_t in zip(train[C.TEXT], tox):
        for e in set(U.emoji_list(t)):
            (c_t if is_t else c_n)[e] += 1
    allc = c_t + c_n
    rows = [{"emoji": e, "codepoints": " ".join(f"U+{ord(ch):04X}" for ch in e),
             "name": unicodedata.name(e[0], "?").lower(), "docs_total": n, "docs_toxic": c_t[e],
             "docs_non_toxic": c_n[e], "toxic_share": c_t[e] / n} for e, n in allc.most_common(top)]
    return pd.DataFrame(rows)


def char_class_table(texts: pd.Series) -> pd.DataFrame:
    cnt = Counter(U.char_class(ch) for t in texts for ch in t)
    tot = sum(cnt.values())
    return pd.DataFrame([{"char_class": k, "count": v, "share": v / tot} for k, v in cnt.most_common()])


# =============================================================================================
# 3. Unicode / orthography anomalies
# =============================================================================================
def orthography_anomalies(texts: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Counts of suspicious sequences; returns (summary, examples-with-codepoints)."""
    checks = {
        "vowel_sign_at_word_start": re.compile(r"(?:^|(?<=\s))[া-ৌৗ]"),
        "two_consecutive_vowel_signs": re.compile(r"[া-ৄেৈোৌ]{2}"),
        "double_hasanta": re.compile(r"্্"),
        "hasanta_at_word_end": re.compile(r"্(?=\s|$|[^ঀ-৿‌‍])"),
        "hasanta_before_vowel_letter": re.compile(r"্[অ-ঔ]"),
        "precomposed_rra_rha_yya": re.compile(r"[ড়ঢ়য়]"),
        "nukta_sequence": re.compile(r"[ডঢয]়"),
        "khanda_ta": re.compile(r"ৎ"),
        "zwj": re.compile(U.ZWJ), "zwnj": re.compile(U.ZWNJ),
        "zero_width_space_or_bom": re.compile(r"[​﻿]"),
        "nbsp_or_unicode_space": re.compile(r"[  -   　]"),
        "latin_letter_inside_bangla_token": _MIXED_TOKEN_RE,
        "repeated_char_3plus": _REPEAT_RE,
        "devanagari_or_other_indic": re.compile(r"[ऀ-ॿ਀-෿]"),
        "replacement_char": re.compile("�"),
    }
    rows, ex = [], []
    for name, rx in checks.items():
        hits = texts[texts.map(lambda s: bool(rx.search(s)))]
        rows.append({"check": name, "comments": int(len(hits)), "share": len(hits) / len(texts),
                     "occurrences": int(sum(len(rx.findall(s)) for s in hits))})
        for idx, s in hits.head(3).items():
            m = rx.search(s)
            lo, hi = max(0, m.start() - 6), min(len(s), m.end() + 6)
            frag = s[lo:hi]
            ex.append({"check": name, "row_index": idx, "fragment": frag,
                       "codepoints": " ".join(f"U+{ord(c):04X}" for c in frag)})
    return pd.DataFrame(rows), pd.DataFrame(ex)


def preprocessing_effects(texts: pd.Series, pair_ids: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How many training comments each preprocessing step changes, with before/after examples."""
    variants = {"P0": lambda s: U.preprocess(s, "P0"), "P1": lambda s: U.preprocess(s, "P1"),
                "P2": lambda s: U.preprocess(s, "P2"), "P1+E1": lambda s: U.preprocess(s, "P1", "E1"),
                "P1+E2": lambda s: U.preprocess(s, "P1", "E2")}
    out = {k: texts.map(f) for k, f in variants.items()}
    comp = [("raw", "P0"), ("P0", "P1"), ("P1", "P2"), ("P1", "P1+E1"), ("P1", "P1+E2")]
    rows, ex = [], []
    for a, b in comp:
        A = texts if a == "raw" else out[a]
        B = out[b]
        diff = A != B
        removed = Counter()
        for x, y in zip(A[diff], B[diff]):
            removed.update(Counter(x) - Counter(y))
        rows.append({"from": a, "to": b, "comments_changed": int(diff.sum()), "share": float(diff.mean()),
                     "chars_removed_or_replaced": int(sum(removed.values())),
                     "top_removed_codepoints": "; ".join(f"U+{ord(c):04X} {unicodedata.name(c, '?')} x{n}"
                                                         for c, n in removed.most_common(6))})
        for i in np.flatnonzero(diff.values)[:4]:
            x, y = A.iloc[i], B.iloc[i]
            ex.append({"from": a, "to": b, "pair_id": pair_ids.iloc[i], "before": x[:120], "after": y[:120],
                       "before_codepoints_diff": " ".join(f"U+{ord(c):04X}" for c in (Counter(x) - Counter(y))),
                       "after_codepoints_diff": " ".join(f"U+{ord(c):04X}" for c in (Counter(y) - Counter(x)))})
    return pd.DataFrame(rows), pd.DataFrame(ex)


# =============================================================================================
# 4. Paired Bangla vs Banglish (training pairs)
# =============================================================================================
def paired(train: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    bn, bl = train[C.TEXT], train[C.PAIR_TEXT]
    rows = []
    for t_bn, t_bl in zip(bn, bl):
        e_bn, e_bl = U.emoji_list(t_bn), U.emoji_list(t_bl)
        p_bn = [c for c in t_bn if unicodedata.category(c) in _PUNCT_CATS]
        p_bl = [c for c in t_bl if unicodedata.category(c) in _PUNCT_CATS]
        d_bn = len(_LATIN_DIGIT_RE.findall(t_bn)) + len(_BENG_DIGIT_RE.findall(t_bn))
        d_bl = len(_LATIN_DIGIT_RE.findall(t_bl)) + len(_BENG_DIGIT_RE.findall(t_bl))
        w_bn, w_bl = words(U.p1(t_bn)), words(U.p1(t_bl))
        rows.append({"chars_bn": len(t_bn), "chars_bl": len(t_bl), "words_bn": len(w_bn), "words_bl": len(w_bl),
                     "emoji_bn": len(e_bn), "emoji_bl": len(e_bl), "emoji_multiset_equal": Counter(e_bn) == Counter(e_bl),
                     "punct_bn": len(p_bn), "punct_bl": len(p_bl), "punct_multiset_equal": Counter(p_bn) == Counter(p_bl),
                     "digits_bn": d_bn, "digits_bl": d_bl, "digit_count_equal": d_bn == d_bl,
                     "latin_letters_bn": len(_LATIN_RE.findall(t_bn)), "latin_letters_bl": len(_LATIN_RE.findall(t_bl)),
                     "bengali_chars_bl": len(_BENG_RE.findall(t_bl)),
                     "latin_tokens_kept_in_bn": len(_LATIN_TOKEN_RE.findall(t_bn)),
                     "word_count_equal": len(w_bn) == len(w_bl)})
    p = pd.DataFrame(rows, index=train.index)
    summ = {}
    for a, b in (("chars_bn", "chars_bl"), ("words_bn", "words_bl"), ("emoji_bn", "emoji_bl"), ("punct_bn", "punct_bl")):
        d = p[a] - p[b]
        w = stats.wilcoxon(p[a], p[b], zero_method="wilcox") if (d != 0).any() else None
        summ[f"{a}_vs_{b}"] = {"mean_bn": float(p[a].mean()), "mean_bl": float(p[b].mean()),
                               "median_diff": float(d.median()), "mean_diff": float(d.mean()),
                               "share_bn_greater": float((d > 0).mean()), "share_equal": float((d == 0).mean()),
                               "wilcoxon_p": float(w.pvalue) if w is not None else None}
    for col in ("emoji_multiset_equal", "punct_multiset_equal", "digit_count_equal", "word_count_equal"):
        summ[col] = float(p[col].mean())
    summ["pairs_bn_has_latin_letters"] = int((p.latin_letters_bn > 0).sum())
    summ["pairs_bl_has_bengali_chars"] = int((p.bengali_chars_bl > 0).sum())
    summ["pairs_emoji_in_bl_not_bn"] = int(((p.emoji_bl > 0) & (p.emoji_bn == 0)).sum())
    summ["pairs_emoji_in_bn_not_bl"] = int(((p.emoji_bn > 0) & (p.emoji_bl == 0)).sum())
    summ["word_count_ratio_bn_over_bl_median"] = float((p.words_bn / p.words_bl.clip(lower=1)).median())
    # duplicate structure across representations (inside train)
    nb, nl = bn.map(lambda s: U.p1(s).lower()), bl.map(lambda s: U.p0(s).lower())
    grp_bn = nb.map(nb.value_counts())
    grp_bl = nl.map(nl.value_counts())
    summ["bn_duplicate_but_bl_distinct_rows"] = int(((grp_bn > 1) & (grp_bl == 1)).sum())
    summ["bl_duplicate_but_bn_distinct_rows"] = int(((grp_bl > 1) & (grp_bn == 1)).sum())
    summ["alignment_suspect_pairs"] = int(train.flag_alignment_suspect.sum())
    # sample of conversion artifacts (bounded, training only)
    ex_rows = []
    picks = [("latin_kept_in_bangla", p.latin_tokens_kept_in_bn > 0), ("emoji_not_preserved", ~p.emoji_multiset_equal),
             ("bangla_much_shorter", (p.words_bn < 0.6 * p.words_bl) & (p.words_bl >= 5)),
             ("bangla_much_longer", (p.words_bn > 1.6 * p.words_bl) & (p.words_bn >= 5)),
             ("alignment_suspect", train.flag_alignment_suspect.values),
             ("bn_duplicate_bl_distinct", ((grp_bn > 1) & (grp_bl == 1)).values)]
    for kind, m in picks:
        for i in np.flatnonzero(np.asarray(m))[:3]:
            ex_rows.append({"kind": kind, "pair_id": train.pair_id.iloc[i], "text_banglish": bl.iloc[i][:160],
                            "text_bangla": bn.iloc[i][:160], "is_toxic": int(train[C.BINARY].iloc[i])})
        summ[f"n_{kind}"] = int(np.asarray(m).sum())
    return p, summ, pd.DataFrame(ex_rows)


def english_loanword_probe(train: pd.DataFrame) -> pd.DataFrame:
    """How common English words in the Banglish text appear in the Bangla version (kept in Latin script
    vs transliterated). Uses a small fixed probe list; per word: pairs containing it and the share of those
    whose Bangla text still contains it in Latin letters."""
    probe = ["video", "love", "like", "nice", "bro", "please", "sorry", "good", "bad", "best", "ok", "post",
             "page", "facebook", "youtube", "song", "vai", "the", "you", "so", "and", "fake", "hero", "joke"]
    rows = []
    bl = train[C.PAIR_TEXT].str.lower()
    bn = train[C.TEXT].str.lower()
    for w in probe:
        rx = re.compile(rf"\b{re.escape(w)}\b")
        m = bl.map(lambda s: bool(rx.search(s)))
        if m.sum() == 0:
            continue
        kept = bn[m].map(lambda s: bool(rx.search(s)))
        rows.append({"english_word": w, "pairs_with_word_in_banglish": int(m.sum()),
                     "share_kept_latin_in_bangla": float(kept.mean())})
    return pd.DataFrame(rows)


# =============================================================================================
# 5. Original-row-block structure (training rows; row number is NEVER a model feature)
# =============================================================================================
def row_blocks(train: pd.DataFrame, block: int = 500) -> pd.DataFrame:
    b = train.source_row // block
    g = train.assign(block=b).groupby("block")
    out = g[C.BINARY].agg(["size", "mean"]).rename(columns={"size": "n", "mean": "toxic_rate"})
    for lab in C.LABELS:
        out[lab] = g[lab].mean()
    feat_cols = {}
    out["first_source_row"] = g.source_row.min()
    out["last_source_row"] = g.source_row.max()
    return out.reset_index()


def block_text_profile(train: pd.DataFrame, feat: pd.DataFrame, block: int = 500) -> pd.DataFrame:
    b = (train.source_row // block).values
    f = feat.assign(block=b)
    return f.groupby("block")[["n_chars", "n_words", "has_emoji", "has_latin", "n_punct", "has_repeat3"]].mean().reset_index()
