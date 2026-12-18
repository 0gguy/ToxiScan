"""Tokenizer suitability analysis on TRAINING comments only (official training partition)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import p2config as C

CANDIDATES = {
    "xlmr": {"hf_id": "FacebookAI/xlm-roberta-base", "revision": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"},
    "muril": {"hf_id": "google/muril-base-cased", "revision": "afd9f36c7923d54e97903922ff1b260d091d202f"},
    "mbert": {"hf_id": "google-bert/bert-base-multilingual-cased", "revision": "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"},
    "twhin": {"hf_id": "Twitter/twhin-bert-base", "revision": "82ac392ce81f94560c391311ee2ddd024c5ac1fc"},
}

PROBES = [
    "Ami bhalo achi", "Ami valo achi", "Tumi ajke keno asoni", "Tumi ajke kno asoni",
    "Tomar video onek nice 😊", "valooooo lagse", "kiiiiii bolo", "tor maire bap",
    "Tui ekta stupid", "khub sundor hoise 😂😂", "Apni kemon achen?", "ki obostha bro, so sad",
]

LENGTHS = (64, 96, 128, 192)


def load_tokenizer(key: str):
    from transformers import AutoTokenizer
    spec = CANDIDATES[key]
    return AutoTokenizer.from_pretrained(spec["hf_id"], revision=spec["revision"], trust_remote_code=False)


def analyse(tok, texts: list[str], labels: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    enc = tok(texts, add_special_tokens=True, truncation=False)["input_ids"]
    lens = np.array([len(e) for e in enc])
    n_special = len(tok("a", add_special_tokens=True)["input_ids"]) - len(tok("a", add_special_tokens=False)["input_ids"])
    unk = tok.unk_token_id
    n_unk = sum(sum(1 for t in e if t == unk) for e in enc)
    n_tok = int(lens.sum() - n_special * len(lens))
    words = [w for t in texts for w in t.split()]
    sample = words[:: max(1, len(words) // 20000)]        # deterministic subsample for speed
    pieces = [len(tok(w, add_special_tokens=False)["input_ids"]) for w in sample]
    unk_words = sum(1 for w in sample if unk in tok(w, add_special_tokens=False)["input_ids"])
    summary = {
        "vocab_size": tok.vocab_size, "special_tokens_per_sequence": n_special,
        "mean_tokens": float(lens.mean()), "median_tokens": float(np.median(lens)),
        "p90": float(np.percentile(lens, 90)), "p95": float(np.percentile(lens, 95)),
        "p99": float(np.percentile(lens, 99)), "max_tokens": int(lens.max()),
        "unk_token_rate": n_unk / max(n_tok, 1),
        "words_containing_unk_rate": unk_words / len(sample),
        "tokens_per_word": float(np.mean(pieces)),
        "words_split_into_multiple_pieces": float(np.mean(np.array(pieces) > 1)),
        "mean_whitespace_words": float(np.mean([len(t.split()) for t in texts])),
    }
    for L in LENGTHS:
        summary[f"truncated_at_{L}"] = float(np.mean(lens > L))
    rows = []
    for L in LENGTHS:
        r = {"max_len": L, "all": float(np.mean(lens > L)),
             "non_toxic": float(np.mean(lens[labels[C.BINARY].values == 0] > L))}
        for lab in C.LABELS:
            m = labels[lab].values == 1
            r[lab] = float(np.mean(lens[m] > L))
        rows.append(r)
    return summary, pd.DataFrame(rows), lens


def probe_table(tok, key: str) -> pd.DataFrame:
    rows = []
    for p in PROBES:
        ids = tok(p, add_special_tokens=False)["input_ids"]
        rows.append({"tokenizer": key, "text": p, "n_tokens": len(ids),
                     "tokens": " | ".join(tok.convert_ids_to_tokens(ids)),
                     "has_unk": tok.unk_token_id in ids})
    return pd.DataFrame(rows)
