"""Native-Bangla external evaluation datasets (protocol s13). Local files only; nothing is uploaded.

* BOC  - Bangla Online Comments Dataset (Ahmed et al., BRAC University), Mendeley 10.17632/9xjx8twk8p.1, CC BY 4.0.
         Binary mapping (pre-declared): "not bully" -> 0; troll / sexual / religious / threat -> 1.
         Exploratory category recall: troll->Troll-based, sexual->Sexual-based, religious->Religious-Hostility,
         threat->Threat-based (definitions differ from ToxiScan's; recall only, never "accuracy").
* Karim - Bengali Hate Speech v2 (Karim et al.), MIT, commit 9e1ce5b6. Hate-only -> detection rate only.

Overlap with the shared ToxiScan TRAIN + VALIDATION texts is audited (exact, NFC/whitespace-normalised, char 3-5
TF-IDF cosine >= 0.90). The held-out test split is never read, so overlap with it is unknown (disclosed).
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

from ...utils import sha256_file
from . import cfg as C

BOC_XLSX = C.EXTERNAL / "bangla_online_comments" / "raw" / "bangla_online_comments_dataset.xlsx"
BOC_SHA = "e28af237db7bf4bd6cd0bac4d99ba97180a277444e53623cf14f3c317a63d24d"
KARIM_CSV = C.EXTERNAL / "karim_bengali_hate_v2" / "raw" / "bengali_hate_v2.0.csv"
BOC_CATEGORY_MAP = {"troll": "Troll-based", "sexual": "Sexual-based", "religious": "Religious-Hostility",
                    "threat": "Threat-based"}
NEAR_DUP = 0.90


def load_boc() -> pd.DataFrame:
    assert sha256_file(BOC_XLSX) == BOC_SHA, "BOC file hash mismatch"
    b = pd.read_excel(BOC_XLSX)
    b = b.rename(columns={"comment": "text", "label": "boc_label", "Category": "target_category"})
    b["text"] = b["text"].astype(str)
    b["ext_id"] = [f"boc_{i:05d}" for i in range(len(b))]
    b["is_toxic"] = (b.boc_label != "not bully").astype(int)
    return b[["ext_id", "text", "boc_label", "is_toxic", "target_category", "Gender"]]


def load_karim() -> pd.DataFrame:
    k = pd.read_csv(KARIM_CSV)
    k["text"] = k["text"].astype(str)
    k["ext_id"] = [f"karim_{i:05d}" for i in range(len(k))]
    return k.rename(columns={"label": "hate_target"})[["ext_id", "text", "hate_target"]]


def norm_key(t: str) -> str:
    """P1 (NFC) + lower-case + remove punctuation, symbols and whitespace (letters, marks, digits kept)."""
    t = unicodedata.normalize("NFC", str(t)).lower()
    return "".join(c for c in t if unicodedata.category(c)[0] in "LMN")


def tfidf_key(t: str) -> str:
    t = unicodedata.normalize("NFC", str(t)).lower()
    return re.sub(r"\s+", " ", "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in t)).strip()


def overlap(ext: pd.DataFrame, internal_texts: list[str], chunk: int = 2000) -> pd.DataFrame:
    from sklearn.feature_extraction.text import TfidfVectorizer
    exact = set(internal_texts)
    normk = {norm_key(t) for t in internal_texts} - {""}
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, sublinear_tf=True, dtype=np.float32)
    Xi = vec.fit_transform([tfidf_key(t) for t in internal_texts])
    Xe = vec.transform([tfidf_key(t) for t in ext.text])
    best = np.zeros(len(ext), dtype=np.float32)
    for s in range(0, Xe.shape[0], chunk):
        sim = Xe[s:s + chunk] @ Xi.T
        best[s:s + chunk] = sim.max(axis=1).toarray().ravel()
    out = ext[["ext_id"]].copy()
    out["exact_overlap"] = ext.text.isin(exact).values
    out["normalised_overlap"] = [norm_key(t) in normk for t in ext.text]
    out["max_char_tfidf_cosine"] = best
    out["near_duplicate"] = best >= NEAR_DUP
    out["any_overlap"] = out.exact_overlap | out.normalised_overlap | out.near_duplicate
    return out
