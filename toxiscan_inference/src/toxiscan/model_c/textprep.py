"""Unified, deterministic preprocessing for Banglish, Bangla and mixed-script text (Model C).

P0/P1/P2 and the emoji variants are Model B's verified functions (``model_b.unicode_prep``, read-only reuse):
P1 = NFC + removal of invisible format characters only; ZWJ/ZWNJ, vowel signs, hasanta, nukta, digits,
punctuation, emojis and Latin case are preserved. Model B's word pattern already treats Latin letters as word
characters (\\w) and adds the Bengali combining marks + ZWJ/ZWNJ, so one pattern serves both scripts.

Script detection (analysis, input policy and the K1 diagnostic only - never a classifier feature):
Bengali-letter share among Bengali + Latin letters.
"""
from __future__ import annotations

import re
import unicodedata

from ..model_b import unicode_prep as U

TOKEN_PATTERN = U.BANGLA_TOKEN_PATTERN
PREP_VERSION = "mc1-prep-1.0"
_TOK = re.compile(TOKEN_PATTERN)
EN_FUNCTION_WORDS = frozenset(
    "the a an is are was were be been am i you he she it we they this that these those of to in on for with and or but "
    "not no do does did have has had will would can could should what why how who where when my your his her our their "
    "me him them us very just so if then than there here from by at as about".split())


def preprocess(text: str, prep: str = "P1", emoji: str = "E0") -> str:
    return U.preprocess(text, prep, emoji)


def preprocess_many(texts, prep: str = "P1", emoji: str = "E0") -> list[str]:
    return [U.preprocess(t, prep, emoji) for t in texts]


def words(text: str) -> list[str]:
    return _TOK.findall(text)


def letter_counts(text: str) -> dict:
    bn = lat = other = 0
    for ch in text:
        if not ch.isalpha() and unicodedata.category(ch) not in ("Mn", "Mc"):
            continue
        if U.is_bengali(ch):
            bn += unicodedata.category(ch).startswith("L")
        elif U.is_latin_letter(ch):
            lat += 1
        elif ch.isalpha():
            other += 1
    return {"bengali_letters": bn, "latin_letters": lat, "other_letters": other}


def script_info(text: str) -> dict:
    """Deterministic script profile. ``script`` in {bangla, banglish, mixed, none, other}.

    mixed = both scripts present with the minority script >= 20% of Bengali+Latin letters.
    ``route_script`` (used only by the K1 diagnostic) = bangla if Bengali share >= 0.5 else banglish.
    """
    c = letter_counts(text)
    bl = c["bengali_letters"] + c["latin_letters"]
    tot = bl + c["other_letters"]
    if tot == 0:
        return {**c, "bengali_share": None, "script": "none", "route_script": None}
    if c["other_letters"] > bl:
        return {**c, "bengali_share": None, "script": "other", "route_script": None}
    share = c["bengali_letters"] / bl
    minority = min(share, 1 - share)
    script = "mixed" if minority >= 0.2 else ("bangla" if share >= 0.5 else "banglish")
    return {**c, "bengali_share": round(share, 4), "script": script, "route_script": "bangla" if share >= 0.5 else "banglish"}


def possible_english_only(text: str) -> bool:
    """Heuristic flag (input policy only): Latin-only text whose words are mostly English function words."""
    w = [x.lower() for x in words(text)]
    if len(w) < 3 or script_info(text)["script"] != "banglish":
        return False
    return sum(x in EN_FUNCTION_WORDS for x in w) / len(w) >= 0.5
