"""Shared token-span utilities for perturbation and normalisation.

Only ASCII-alphabetic tokens that are NOT glued to digits are ever candidates for change. URLs,
@mentions and #hashtags are masked; emojis, punctuation, digits and whitespace are never edited by the
normaliser (the perturbation family `spacing` is the single declared exception for whitespace).
"""
from __future__ import annotations

import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from ..phase2.analysis import IDENTITY_TERMS

TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]+(?![A-Za-z0-9])")
MASK_RE = re.compile(r"(https?://\S+|www\.\S+|@\w+|#\w+)", re.IGNORECASE)
NEGATION = {"na", "naa", "nah", "nai", "nei", "nay", "noy", "noi", "ni", "nahi", "not", "no", "never", "nobody",
            "nothing", "none", "dont", "didnt", "cant", "wont", "isnt", "nope", "nahh", "chai_na"}
IDENTITY_PREFIXES = tuple(IDENTITY_TERMS)
EN_STOP = frozenset(ENGLISH_STOP_WORDS)
VOWELS = set("aeiou")
# DEV-2: common English words that collide with Banglish skeleton clusters; never used as variants.
ENGLISH_GUARD = frozenset({"busy", "chill", "game", "pass", "full", "ful", "fall", "fella", "power", "pawar", "hay", "den",
                           "mass", "mas", "cool", "call", "hate", "bus", "sun", "son", "sir", "bad", "sad", "mad", "man",
                           "can", "pan", "bat", "fine", "line", "time", "hi", "hello", "best", "besto", "boss", "mama",
                           "love", "like", "nice", "good", "kill", "ill", "bal", "mal", "kam", "bala"})


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def masked_ranges(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in MASK_RE.finditer(text)]


def token_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, token) for alphabetic tokens outside masked URL / mention / hashtag spans."""
    masks = masked_ranges(text)
    out = []
    for m in TOKEN_RE.finditer(text):
        s, e = m.span()
        if any(a <= s < b or a < e <= b for a, b in masks):
            continue
        out.append((s, e, m.group()))
    return out


def is_protected(tok: str) -> str | None:
    """Reason a token must never be changed, or None."""
    t = tok.lower()
    if t in NEGATION:
        return "negation"
    if t.startswith(IDENTITY_PREFIXES):
        return "identity_or_political_term"
    return None


def match_case(src: str, new: str) -> str:
    if src.isupper() and len(src) > 1:
        return new.upper()
    if src[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def levenshtein(a: str, b: str) -> int:
    # strip common prefix / suffix first (perturbations are local)
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    a, b = a[i:], b[i:]
    j = 0
    while j < min(len(a), len(b)) and a[-1 - j] == b[-1 - j]:
        j += 1
    if j:
        a, b = a[:-j], b[:-j]
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for x, ca in enumerate(a, 1):
        cur = [x]
        for y, cb in enumerate(b, 1):
            cur.append(min(prev[y] + 1, cur[y - 1] + 1, prev[y - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def nedit(a: str, b: str) -> float:
    return levenshtein(a, b) / max(len(a), len(b), 1)
