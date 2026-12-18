"""Adapter for the official csebuetnlp/normalizer (BanglaBERT's documented preprocessing).

Source: https://github.com/csebuetnlp/normalizer @ d405944dde5ceeacb7c2fd3245ae2a9dea5f35c9 (2023-08-09).
Licence: the repository README states CC BY-NC-SA 4.0 (GitHub shows no licence file). This adapter is a
derivative work used for non-commercial academic research and is distributed under the same licence,
with attribution to Hasan et al. (EMNLP 2020). The official package pins emoji==1.4.2 / ftfy==6.0.3, which
would downgrade the project environment, so it is only installed in the isolated ``.venv_normalizer`` and
used there as the parity reference (``scripts/model_b_phase2_probe.py``).

The adapter does NOT retype the official tables: it parses CHAR_REPLACEMENTS, UNICODE_REPLACEMENTS and the
quote lists straight out of the pinned, hash-checked ``const.py`` with ``ast`` (no code is executed).
The ftfy step (``fix_text(normalization="NFC")``) is emulated only for what was observed to matter; exact
parity is claimed ONLY for the verified corpus + edge-case suite recorded in
``artifacts/model_b/phase2/preprocessing/official_parity.json``. Default arguments are used (as on the
BanglaBERT model card): NFKC last, no URL / punctuation / emoji replacement.
"""
from __future__ import annotations

import ast
import hashlib
import html
import unicodedata
from functools import lru_cache
from pathlib import Path

import regex

from . import cfg as C

SOURCE_DIR = C.PREPROCESSING / "official_normalizer_source"
COMMIT = "d405944dde5ceeacb7c2fd3245ae2a9dea5f35c9"
CONST_SHA256 = "55a28f8b0c76d729b486508f2e7c12f64cf6a512e178125c8a5aa4041af30c83"
NORMALIZE_SHA256 = "79ab5ea0ea72ffc7109a6150af2f46c9648dbfa3890595fee24997c5ed0c3fbb"
VERSION = "official-adapter-1.0"


def _literal(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            v = node.value
            if isinstance(v, ast.Call):            # str.maketrans({...}) / re.compile("|".join([...]))
                v = v.args[0]
                if isinstance(v, ast.Call):
                    v = v.args[0]
            return ast.literal_eval(v)
    raise KeyError(name)


@lru_cache(maxsize=1)
def tables(source_dir: str | None = None) -> dict:
    src = Path(source_dir) if source_dir else SOURCE_DIR
    raw = (src / "normalizer" / "const.py").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONST_SHA256:
        raise RuntimeError("official const.py hash mismatch")
    tree = ast.parse(raw.decode("utf-8"))
    ur = _literal(tree, "UNICODE_REPLACEMENTS")
    return {"char": str.maketrans(_literal(tree, "CHAR_REPLACEMENTS")), "unicode": ur,
            "unicode_re": regex.compile("|".join(ur.keys())),
            "dq": regex.compile("|".join(_literal(tree, "DOUBLE_QUOTE_REGEX"))),
            "sq": regex.compile("|".join(_literal(tree, "SINGLE_QUOTE_REGEX")))}


# ---- ftfy 6.0.3 fix_text(normalization="NFC") emulation (subset verified by parity tests) -------------
_CTRL = regex.compile("[\x00-\x08\x0b\x0e-\x1f\x7f⁪-⁯﻿￹-￼\U0001d173-\U0001d17a\U000e0000-\U000e007f]")
_LIG = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "ſt", "ﬆ": "st",
                      "Ĳ": "IJ", "ĳ": "ij", "ŉ": "ʼn", "Ǆ": "DŽ", "ǅ": "Dž", "ǆ": "dž", "Ǉ": "LJ",
                      "ǈ": "Lj", "ǉ": "lj", "Ǌ": "NJ", "ǋ": "Nj", "ǌ": "nj"})
_CURLY = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "“": '"', "”": '"', "„": '"', "‟": '"'})
_LINEBREAKS = regex.compile("\r\n|\r| | |\u0085")
_HTML_ENT = regex.compile(r"&#?\w{0,8};")


def _width(t):
    return "".join(unicodedata.normalize("NFKC", c) if (0xFF01 <= ord(c) <= 0xFF5E or 0x3000 == ord(c)) else c for c in t)


def ftfy_like(text: str) -> str:
    if "<" not in text and _HTML_ENT.search(text):          # unescape_html="auto"
        text = _HTML_ENT.sub(lambda m: html.unescape(m.group(0)), text)
    text = _CTRL.sub("", text)
    text = text.translate(_LIG)
    text = _width(text)
    text = text.translate(_CURLY)
    text = _LINEBREAKS.sub("\n", text)
    return unicodedata.normalize("NFC", text)


def normalize(text: str) -> str:
    """Official default call ``normalize(text)``: NFKC last, no URL/punctuation/emoji replacement."""
    T = tables()
    text = ftfy_like(text)
    text = T["sq"].sub("'", T["dq"].sub('"', text))
    text = text.translate(T["char"])
    text = T["unicode_re"].sub(lambda m: T["unicode"].get(m.group(0), f"{m.group(1)}ৌ"), text)
    text = unicodedata.normalize("NFKC", text)
    return regex.sub(r"\s+", " ", text)


def p_official(text: str) -> str:
    """Model B 'PO' preprocessing: official-normaliser adapter, then strip (the official output may keep a
    leading/trailing single space)."""
    return normalize(text).strip()
