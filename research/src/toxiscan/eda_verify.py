"""Independent re-computation of the findings reported by the original EDA notebook.

Each value is recomputed from the raw Excel files with this project's code (not
copied from notebook outputs) and compared with the reference value supplied
in the Phase 1 brief / notebook outputs.
"""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd
import regex

from . import config
from . import features as ft

REFERENCE = {
    "Rows per dataset": 10234,
    "Exact duplicate rows (Banglish)": 46,
    "Duplicate text occurrences (Banglish)": 52,
    "Normalised duplicate occurrences (lower+strip+whitespace)": 59,
    "Conflicting exact-text groups (Banglish)": 6,
    "Rows in conflicting groups": 12,
    "Contradictory toxic & non-toxic rows": 2,
    "Unlabelled rows": 1,
    "Logically consistent rows (EDA set)": 10231,
    "Toxic (EDA set)": 5116,
    "Non-toxic (EDA set)": 5115,
    "Insult-based": 1798, "Vulgar-based": 1574, "Sexual-based": 1538, "Loathe-based": 1407,
    "Threat-based": 1015, "Troll-based": 999, "Political-Chaos": 950,
    "Religious-Hostility": 726, "Race-based": 616,
    "% toxic with multiple labels": 78.03,
    "Latin word tokens": 103275,
    "Unique words": 15846,
    "Toxic vocabulary": 10948,
    "Non-toxic vocabulary": 7922,
    "Shared vocabulary": 3024,
    "Jaccard similarity %": 19.08,
    "Words occurring once": 8658,
    "% words occurring once": 54.64,
    "Emoji % toxic": 31.16, "Emoji % non-toxic": 37.93,
    "Exclamation % toxic": 23.87, "Exclamation % non-toxic": 40.47,
    "Question % toxic": 12.08, "Question % non-toxic": 7.39,
    "Repeated punctuation % toxic": 2.80, "Repeated punctuation % non-toxic": 0.65,
    "Repeated letters % toxic": 0.78, "Repeated letters % non-toxic": 0.37,
    "Uppercase word % toxic": 2.72, "Uppercase word % non-toxic": 2.21,
    "Digit % toxic": 3.30, "Digit % non-toxic": 3.26,
    "English marker % toxic": 4.05, "English marker % non-toxic": 12.90,
    "Equal-length comment pairs": 10209,
    "Skipped comment pairs": 22,
    "Positional word-pair occurrences": 101356,
    "Unique positional word pairs": 15644,
    "Potential spelling-variant groups": 258,
}


def recompute(bl: pd.DataFrame, bn: pd.DataFrame) -> pd.DataFrame:
    T, NT, L = config.TOXIC_LABELS, config.NON_TOXIC_COL, config.ALL_LABEL_COLS
    v = {}
    v["Rows per dataset"] = len(bl) if len(bl) == len(bn) else f"{len(bl)} vs {len(bn)}"
    v["Exact duplicate rows (Banglish)"] = int(bl.duplicated().sum())
    v["Duplicate text occurrences (Banglish)"] = int(bl["Text"].duplicated().sum())
    norm = bl["Text"].str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
    v["Normalised duplicate occurrences (lower+strip+whitespace)"] = int(norm.duplicated().sum())
    nun = bl.groupby("Text")[L].nunique()
    conflicting = nun[(nun > 1).any(axis=1)].index
    v["Conflicting exact-text groups (Banglish)"] = len(conflicting)
    v["Rows in conflicting groups"] = int(bl["Text"].isin(conflicting).sum())
    ts = bl[T].sum(axis=1)
    v["Contradictory toxic & non-toxic rows"] = int(((ts > 0) & (bl[NT] == 1)).sum())
    v["Unlabelled rows"] = int(((ts == 0) & (bl[NT] == 0)).sum())
    eda = bl[((ts > 0) & (bl[NT] == 0)) | ((ts == 0) & (bl[NT] == 1))].copy()
    v["Logically consistent rows (EDA set)"] = len(eda)
    v["Toxic (EDA set)"] = int((eda[NT] == 0).sum())
    v["Non-toxic (EDA set)"] = int((eda[NT] == 1).sum())
    for lab in T:
        v[lab] = int(eda[lab].sum())
    card = eda[T].sum(axis=1)
    v["% toxic with multiple labels"] = round(100 * (card > 1).sum() / (card > 0).sum(), 2)

    tokens = eda["Text"].str.lower().map(ft.EDA_TOKEN_PATTERN.findall)
    tox_words = [w for t in tokens[eda[NT] == 0] for w in t]
    non_words = [w for t in tokens[eda[NT] == 1] for w in t]
    allc = Counter(tox_words + non_words)
    tv, nv = set(tox_words), set(non_words)
    v["Latin word tokens"] = len(tox_words) + len(non_words)
    v["Unique words"] = len(allc)
    v["Toxic vocabulary"] = len(tv)
    v["Non-toxic vocabulary"] = len(nv)
    v["Shared vocabulary"] = len(tv & nv)
    v["Jaccard similarity %"] = round(100 * len(tv & nv) / len(tv | nv), 2)
    once = sum(1 for c in allc.values() if c == 1)
    v["Words occurring once"] = once
    v["% words occurring once"] = round(100 * once / len(allc), 2)

    F = ft.style_features(eda["Text"])
    tox = eda[NT] == 0
    names = {"has_emoji": "Emoji", "has_exclamation": "Exclamation", "has_question": "Question",
             "has_repeated_punctuation": "Repeated punctuation", "has_repeated_letters": "Repeated letters",
             "has_uppercase_word": "Uppercase word", "has_digit": "Digit",
             "has_english_marker": "English marker"}
    for col, nice in names.items():
        v[f"{nice} % toxic"] = round(100 * F.loc[tox, col].mean(), 2)
        v[f"{nice} % non-toxic"] = round(100 * F.loc[~tox, col].mean(), 2)

    # Spelling-variation positional alignment, as in notebook cells 98-104.
    word_pattern = regex.compile(r"[\p{L}\p{M}]+")
    latin_pattern = re.compile(r"[a-z]+")
    bangla_pattern = regex.compile(r"[\p{Script=Bengali}\p{M}]+")

    def single(tok):
        parts = word_pattern.findall(tok.lower())
        return parts[0] if len(parts) == 1 else ""

    pairs = Counter()
    aligned = 0
    for idx, text in eda["Text"].items():
        a, b = text.split(), bn.loc[idx, "Text"].split()
        if len(a) != len(b):
            continue
        aligned += 1
        for ro, be in zip(a, b):
            ro, be = single(ro), single(be)
            if latin_pattern.fullmatch(ro) and bangla_pattern.fullmatch(be):
                pairs[(be, ro)] += 1
    v["Equal-length comment pairs"] = aligned
    v["Skipped comment pairs"] = len(eda) - aligned
    v["Positional word-pair occurrences"] = sum(pairs.values())
    v["Unique positional word pairs"] = len(pairs)
    groups = {}
    for (be, ro), c in pairs.items():
        if c >= 5:
            groups.setdefault(be, []).append(ro)
    v["Potential spelling-variant groups"] = sum(1 for g in groups.values() if len(g) >= 2)

    rows = []
    for k, ref in REFERENCE.items():
        got = v[k]
        match = (abs(float(got) - float(ref)) < 0.006) if isinstance(ref, float) else (got == ref)
        rows.append({"finding": k, "reported": ref, "recomputed": got, "match": bool(match)})
    return pd.DataFrame(rows)
