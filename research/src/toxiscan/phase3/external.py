"""External Banglish datasets (spec section 18): provenance, label mapping and overlap checks.

Two public, licence-compatible romanised-Bangla datasets were found and downloaded unchanged into
artifacts/phase3/external/raw/. They are used for BINARY evaluation only (exploratory): their labels
("offensive", "hate") are close to, but not the same as, ToxiScan's is_toxic (any of nine categories).
No model, threshold, normaliser or calibrator is ever fitted or tuned on them.

Overlap with ToxiScan is checked at three levels before any evaluation:
  exact       - identical raw text
  normalised  - identical after lower-casing, removing @mentions/URLs/punctuation/digits and
                collapsing whitespace and repeated letters
  near        - char 3-5 gram TF-IDF cosine >= NEAR_THRESHOLD to any reference comment
Overlapping external rows are excluded from the clean external evaluation set (reported, not hidden).
"""
from __future__ import annotations

import json
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from . import p3config as C

RAW = C.EXTERNAL / "raw"
NEAR_THRESHOLD = 0.90

SOURCES = {
    "tb_olid": {
        "title": "TB-OLID: A Transliterated Bangla Offensive Language Identification Dataset",
        "url": "https://github.com/LanguageTechnologyLab/TB-OLID",
        "files": ["train.json", "test.json"],
        "licence": "AGPL-3.0 (LICENSE file in repository, downloaded alongside the data)",
        "platform": "not stated on the repository page",
        "label_used": "offensive_gold: O = offensive -> 1, N = not offensive -> 0",
        "label_definition_source": "OLID taxonomy level A (offensive vs not offensive); repository README is 2 lines",
        "citation": "not stated in repository; cite the repository URL",
    },
    "mendeley_58sff5bdxd": {
        "title": "Banglish (Bengali in English letter) Hate Speech Dataset",
        "url": "https://data.mendeley.com/datasets/58sff5bdxd/1",
        "doi": "10.17632/58sff5bdxd.1",
        "files": ["banglish_hate_speech_dataset.csv"],
        "published_sha256": "64867ef757c1d67bd83874ca0686487df60a71df0f24e87f0adc02b65735beb5",
        "licence": "CC BY 4.0 (stated on the Mendeley Data page)",
        "authors": "Manzoor, Omi, Abir, Araf, Abir, Ashraf (BRAC University), 2022",
        "platform": "not stated on the dataset page",
        "label_used": "Hate: Yes -> 1, No -> 0 (Type gives Sexual/Slang/Racial/Religious/Appearance/Others)",
        "citation": "Manzoor T. et al. (2022). Banglish (Bengali in English letter) Hate Speech Dataset. "
                    "Mendeley Data, V1. doi:10.17632/58sff5bdxd.1",
    },
}

REJECTED = {
    "BanTH (aplycaebous/BanTH)": "Hugging Face copy is gated (login required); using it would need account "
                                 "credentials, which this project may not access. Repository licence is MIT "
                                 "but the README does not state a data licence.",
    "droha777/Banglish-hatespeech-dataset": "no licence declared (all rights reserved by default).",
    "BD-SHS, rezacsedu Bengali Hate Speech": "Bangla script, not romanised Banglish (Model A input).",
}

_MENTION = re.compile(r"@\S+|https?://\S+|www\.\S+")
_NONALPHA = re.compile(r"[^a-zঀ-৿\s]")
_REPEAT = re.compile(r"(.)\1{2,}")
_SPACE = re.compile(r"\s+")


def norm_key(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = _MENTION.sub(" ", t)
    t = _NONALPHA.sub(" ", t)
    t = _REPEAT.sub(r"\1\1", t)
    return _SPACE.sub(" ", t).strip()


def load(name: str) -> pd.DataFrame:
    """Returns ext_id, source, text, is_toxic_ext, source_label (+ dataset-specific columns)."""
    if name == "tb_olid":
        parts = []
        for f in ("train", "test"):
            d = pd.DataFrame(json.loads((RAW / name / f"{f}.json").read_text(encoding="utf-8")))
            d["source_split"] = f
            parts.append(d)
        d = pd.concat(parts, ignore_index=True)
        out = pd.DataFrame({"text": d["text"].astype(str).str.strip(),
                            "is_toxic_ext": (d["offensive_gold"].str.strip() == "O").astype(int),
                            "source_label": d["offensive_gold"].str.strip(),
                            "source_subtype": d["code_mixed_gold"].str.strip(),
                            "source_split": d["source_split"]})
    elif name == "mendeley_58sff5bdxd":
        d = pd.read_csv(RAW / name / "banglish_hate_speech_dataset.csv", encoding="utf-8")
        out = pd.DataFrame({"text": d["Comment"].astype(str).str.strip(),
                            "is_toxic_ext": (d["Hate"].str.strip() == "Yes").astype(int),
                            "source_label": d["Hate"].str.strip(), "source_subtype": d["Type"].str.strip(),
                            "source_split": "all"})
    else:
        raise KeyError(name)
    out.insert(0, "ext_id", [f"{name}:{i}" for i in range(len(out))])
    out.insert(1, "source", name)
    out["norm_key"] = out["text"].map(norm_key)
    return out


def overlap(ext: pd.DataFrame, ref_texts, ref_name: str) -> pd.DataFrame:
    """Per external row: exact / normalised / near-duplicate flags against a reference corpus.
    Only flags and similarity scores are returned; no reference text is copied out."""
    ref = pd.Series(list(ref_texts), dtype=str)
    ref_raw = set(ref.str.strip())
    ref_norm = set(ref.map(norm_key)) - {""}
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    R = vec.fit_transform(ref.map(norm_key))
    X = vec.transform(ext["norm_key"])
    best = np.zeros(len(ext))
    for s in range(0, len(ext), 1000):                    # sparse cosine (rows are L2-normalised)
        best[s:s + 1000] = (X[s:s + 1000] @ R.T).max(axis=1).toarray().ravel()
    return pd.DataFrame({"ext_id": ext["ext_id"].values,
                         f"exact_{ref_name}": ext["text"].isin(ref_raw).values,
                         f"normalised_{ref_name}": ext["norm_key"].isin(ref_norm).values & (ext["norm_key"] != "").values,
                         f"max_cosine_{ref_name}": best.round(4),
                         f"near_{ref_name}": best >= NEAR_THRESHOLD})


def internal_duplicates(ext: pd.DataFrame) -> pd.Series:
    """True for the 2nd+ occurrence of a normalised text inside the external set; label conflicts noted."""
    return ext.duplicated(subset=["norm_key"], keep="first") | (ext["norm_key"] == "")
