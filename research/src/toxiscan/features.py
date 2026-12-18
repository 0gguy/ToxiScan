"""Hand-crafted diagnostic features for the shortcut / bias audit.

Definitions are copied from the original EDA notebook (Step 3D) so that the
audit tests exactly the patterns the EDA reported. They are NOT used by the
TF-IDF baselines.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import regex

EMOJI_PATTERN = regex.compile(r"\p{Extended_Pictographic}|\p{Regional_Indicator}|[0-9#*]️?⃣")
EDA_TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")

# Exactly the list used in the EDA notebook (cell 83). An exploratory proxy only.
ENGLISH_MARKERS = set("""
the and you your are is was were have has with
from this that these those what which when where
why how please thanks thank good nice very really
love hate best worst because should would could
can not never always people government support
free video channel comment like share follow
sorry happy beautiful amazing
""".split())

# Second-person pronoun registers in Bangla (romanised). Fixed a priori lists.
PRONOUN_SETS = {
    "pron_tui_register": {"tui", "tor", "tore", "toke", "tora", "toder", "torey"},      # intimate / rude
    "pron_tumi_register": {"tumi", "tomar", "tomake", "tomra", "tomader", "tmr", "tumar"},  # familiar
    "pron_apni_register": {"apni", "apnar", "apnake", "apnara", "apnader"},             # formal
}

LENGTH_FEATURES = ["char_count", "word_count"]
STYLE_FEATURES = LENGTH_FEATURES + [
    "has_emoji", "has_exclamation", "has_question", "has_repeated_punctuation",
    "has_repeated_letters", "has_uppercase_word", "has_digit",
]
ENGLISH_PROXY = ["has_english_marker"]
PRONOUN_PROXIES = list(PRONOUN_SETS)


def style_features(texts: pd.Series) -> pd.DataFrame:
    t = texts.astype(str)
    out = pd.DataFrame(index=t.index)
    out["char_count"] = t.str.len()
    out["word_count"] = t.str.split().str.len()
    out["has_emoji"] = t.map(lambda s: bool(EMOJI_PATTERN.search(s)))
    out["has_exclamation"] = t.str.contains("!", regex=False)
    out["has_question"] = t.str.contains("?", regex=False)
    out["has_repeated_punctuation"] = t.str.contains(r"[!?]{2,}", regex=True)
    out["has_repeated_letters"] = t.str.lower().map(lambda s: bool(re.search(r"([a-z])\1{2,}", s)))
    out["has_uppercase_word"] = t.str.contains(r"(?<![A-Za-z])[A-Z]{2,}(?![A-Za-z])", regex=True)
    out["has_digit"] = t.str.contains(r"\d", regex=True)
    tokens = t.str.lower().map(EDA_TOKEN_PATTERN.findall).map(set)
    out["has_english_marker"] = tokens.map(lambda s: bool(s & ENGLISH_MARKERS))
    for name, words in PRONOUN_SETS.items():
        out[name] = tokens.map(lambda s, w=words: bool(s & w))
    bool_cols = [c for c in out.columns if c not in LENGTH_FEATURES]
    out[bool_cols] = out[bool_cols].astype(int)
    return out


def log_length_transform(X: pd.DataFrame) -> pd.DataFrame:
    """log1p for the heavy-tailed length columns; binary columns unchanged."""
    X = X.copy()
    for c in LENGTH_FEATURES:
        if c in X:
            X[c] = np.log1p(X[c])
    return X
