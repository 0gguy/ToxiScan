"""Tokeniser comparison on official TRAINING comments only (Bangla script).

Compares whitespace words, Bangla-aware regex words, Unicode code points, extended grapheme clusters
(``regex`` \\X) and pretrained sub-word tokenisers (XLM-R, BanglaBERT, and two audited alternatives).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import regex

from . import mb_config as C
from . import unicode_prep as U

LENGTHS = (128, 192, 256)
CHAR_LENGTHS = (300, 400, 500, 600)
TOKENIZER_PREP = {"xlmr": "P1", "banglabert": "P2", "l3cube_bengali_bert": "P1", "sagor_bangla_bert": "P1"}
_GRAPHEME = regex.compile(r"\X")

PROBES = [   # author-written probe sentences (not dataset comments)
    "আমি বাংলায় গান গাই।", "তুমি কেমন আছ? ভালো থেকো 😊", "তোর মুখে জুতা মারব", "এটা কি সত্যি? না, একদম না!",
    "শুভ সকাল বন্ধুরা ❤️ ১২৩ 123", "রাষ্ট্র ক্ষমতা স্বপ্ন কৃষ্ণ", "র‍্যাব আসছে", "ভাইয়া video টা nice হইছে",
    "খুববববব ভালোওওও", "আপনি কি পাগল??? 😂😂",
]


def graphemes(t: str) -> list[str]:
    return _GRAPHEME.findall(t)


def load_tokenizer(key: str):
    from transformers import AutoTokenizer
    spec = C.HF_CANDIDATES[key]
    return AutoTokenizer.from_pretrained(spec["hf_id"], revision=spec["revision"], trust_remote_code=False)


def simple_segmenters(texts: list[str]) -> pd.DataFrame:
    rows = []
    for name, f in (("whitespace_words", lambda t: t.split()), ("bangla_regex_words", U.bangla_words),
                    ("default_re_words_model_A_pattern", lambda t: re.findall(U.DEFAULT_TOKEN_PATTERN, t)),
                    ("code_points", list), ("grapheme_clusters", graphemes)):
        lens = np.array([len(f(t)) for t in texts])
        rows.append({"segmenter": name, "mean": lens.mean(), "median": np.median(lens), "p95": np.percentile(lens, 95),
                     "p99": np.percentile(lens, 99), "max": lens.max()})
    return pd.DataFrame(rows)


def analyse(tok, key: str, texts: list[str], labels: pd.DataFrame) -> tuple[dict, pd.DataFrame, np.ndarray]:
    enc = tok(texts, add_special_tokens=True, truncation=False)["input_ids"]
    lens = np.array([len(e) for e in enc])
    n_special = len(tok("a", add_special_tokens=True)["input_ids"]) - len(tok("a", add_special_tokens=False)["input_ids"])
    unk = tok.unk_token_id
    n_unk = sum(sum(1 for t in e if t == unk) for e in enc)
    n_tok = int(lens.sum() - n_special * len(lens))
    wl = [w for t in texts for w in t.split()]
    sample = wl[:: max(1, len(wl) // 20000)]
    pieces = [tok(w, add_special_tokens=False)["input_ids"] for w in sample]
    np_ = np.array([len(p) for p in pieces])
    conj = [i for i, w in enumerate(sample) if U.ZWJ not in w and "্" in w]
    emo = [e for t in texts for e in U.emoji_list(t)]
    emo_s = emo[:: max(1, len(emo) // 3000)]
    emo_unk = np.mean([unk in tok(e, add_special_tokens=False)["input_ids"] for e in emo_s]) if emo_s else np.nan
    latin = [w for w in sample if regex.fullmatch(r"[A-Za-z]+", w)]
    summary = {
        "tokenizer": key, "hf_id": C.HF_CANDIDATES[key]["hf_id"], "preprocessing": TOKENIZER_PREP[key],
        "vocab_size": tok.vocab_size, "special_tokens_per_sequence": n_special,
        "mean_tokens": float(lens.mean()), "median_tokens": float(np.median(lens)), "p90": float(np.percentile(lens, 90)),
        "p95": float(np.percentile(lens, 95)), "p99": float(np.percentile(lens, 99)), "max_tokens": int(lens.max()),
        "unk_token_rate": n_unk / max(n_tok, 1), "comments_with_unk": float(np.mean([unk in e for e in enc])),
        "tokens_per_word": float(np_.mean()), "words_split_into_multiple_pieces": float(np.mean(np_ > 1)),
        "words_with_unk": float(np.mean([unk in p for p in pieces])),
        "conjunct_words_tokens_per_word": float(np_[conj].mean()) if conj else np.nan,
        "emoji_unk_rate": float(emo_unk),
        "latin_words_tokens_per_word": float(np.mean([len(tok(w, add_special_tokens=False)["input_ids"]) for w in latin])) if latin else np.nan,
        "roundtrip_lossless_share_sample": float(np.mean([
            tok.decode(tok(t, add_special_tokens=False)["input_ids"]).replace(" ", "").replace("##", "")
            == t.replace(" ", "") for t in texts[:: max(1, len(texts) // 500)]])),
    }
    for L in LENGTHS:
        summary[f"truncated_at_{L}"] = float(np.mean(lens > L))
    rows = []
    for L in LENGTHS:
        r = {"tokenizer": key, "max_len": L, "all": float(np.mean(lens > L)),
             "non_toxic": float(np.mean(lens[labels[C.BINARY].values == 0] > L))}
        for lab in C.LABELS:
            r[lab] = float(np.mean(lens[labels[lab].values == 1] > L))
        rows.append(r)
    return summary, pd.DataFrame(rows), lens


def probe_table(tok, key: str) -> pd.DataFrame:
    rows = []
    for p in PROBES:
        t = U.preprocess(p, TOKENIZER_PREP[key])
        ids = tok(t, add_special_tokens=False)["input_ids"]
        rows.append({"tokenizer": key, "text": p, "n_tokens": len(ids),
                     "tokens": " | ".join(tok.convert_ids_to_tokens(ids)), "has_unk": tok.unk_token_id in ids,
                     "decoded": tok.decode(ids)})
    return pd.DataFrame(rows)


def choose_max_len(lens: np.ndarray, grid=LENGTHS, max_trunc: float = 0.01) -> int:
    for L in grid:
        if np.mean(lens > L) <= max_trunc:
            return int(L)
    return int(grid[-1])
