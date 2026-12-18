"""Conservative, deterministic Bangla text preprocessing for Model B.

Configurations (frozen in DEV_PROTOCOL.md before any model was fitted):

P0  minimal      strip leading/trailing whitespace; collapse runs of whitespace (incl. newlines/tabs)
                 to one ASCII space. Nothing else changes.
P1  Unicode-aware
                 1. Unicode NFC (canonical composition; e.g. precomposed U+09DC ড় and the sequence
                    U+09A1 U+09BC become the same NFC sequence; vowel-sign order is canonicalised);
                 2. remove demonstrably invisible / problematic FORMAT characters only:
                    U+200B ZERO WIDTH SPACE, U+FEFF BOM/ZWNBSP, U+00AD SOFT HYPHEN, U+200E/U+200F
                    directional marks, U+202A-U+202E and U+2066-U+2069 bidi controls, U+2060 WORD JOINER;
                 3. C0/C1 control characters -> space; Unicode space separators (NBSP, U+2000-U+200A,
                    U+202F, U+205F, U+3000) -> ASCII space; then P0 whitespace handling.
                 PRESERVED on purpose: ZWJ U+200D and ZWNJ U+200C (they select Bangla conjunct/ya-phala
                 forms and build emoji ZWJ sequences), vowel signs, hasanta/virama U+09CD, nukta, khanda-ta,
                 chandrabindu, all punctuation incl. danda U+0964, digits (Bengali and Latin), emojis and
                 variation selectors, Latin letters and their case. No stop-word, negation or offensive-word
                 removal ever happens.
P2  BanglaBERT-compatible (applied ONLY to the BanglaBERT model)
                 P1, then Unicode NFKC and unification of typographic quotes to ASCII ' and ".
                 This is an independently written PARTIAL approximation of the published csebuetnlp
                 normaliser (whose final step is NFKC). The official package was NOT installed: it
                 pins emoji==1.4.2 / ftfy==6.0.3 (conflicts with emoji 2.16 used by Model A) and its
                 repository declares no licence. Its character-replacement tables are not reproduced.

Emoji variants (applied after P0/P1/P2), whole-sequence aware via the ``emoji`` package:
E0 keep, E1 remove whole emoji sequences, E2 replace by English CLDR short names.
Model A's helper (phase2.textprep) also deletes EVERY stray ZWJ U+200D after emoji removal. In Bangla
script ZWJ is meaningful (e.g. "র‍্যাব" selects the ra + ya-phala form), so Model B uses its own
clean-up: only variation selectors are removed, and a leftover ZWJ is removed only when it does not
follow a Bengali character.
"""
from __future__ import annotations

import re
import unicodedata

import emoji as _emoji_pkg

FORMAT_REMOVE = "​﻿­‎‏‪‫‬‭‮⁦⁧⁨⁩⁠"
_FORMAT_RE = re.compile("[" + FORMAT_REMOVE + "]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_SPACE_SEP_RE = re.compile(r"[   -   　\t\n\r\x0b\x0c]")
_WS_RE = re.compile(r"\s+")
_SQUOTE_RE = re.compile(r"[‘’‚‛′`´]")
_DQUOTE_RE = re.compile(r"[“”„‟″«»]")

ZWJ, ZWNJ = "‍", "‌"
PREPROCESSING = ("P0", "P1", "P2")
EMOJI_VARIANTS = ("E0", "E1", "E2")


def p0(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def p1(text: str) -> str:
    t = unicodedata.normalize("NFC", text)
    t = _FORMAT_RE.sub("", t)
    t = _CONTROL_RE.sub(" ", t)
    t = _SPACE_SEP_RE.sub(" ", t)
    return p0(t)


def p2(text: str) -> str:
    t = unicodedata.normalize("NFKC", p1(text))
    t = _SQUOTE_RE.sub("'", t)
    t = _DQUOTE_RE.sub('"', t)
    return p0(t)


_P = {"P0": p0, "P1": p1, "P2": p2}


def preprocess(text: str, prep: str = "P1", emoji: str = "E0") -> str:
    """Deterministic: the same input string always gives the same output string."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    t = _P[prep](text)
    if emoji == "E1":
        t = remove_emoji(t)
    elif emoji == "E2":
        t = demojize(t)
    elif emoji != "E0":
        raise ValueError(f"unknown emoji variant {emoji!r}")
    return t


_VS_RE = re.compile("[︎️]")
_STRAY_ZWJ_RE = re.compile("(?<![ঀ-৿])‍")


def _cleanup(t: str) -> str:
    t = _VS_RE.sub("", t)
    t = _STRAY_ZWJ_RE.sub("", t)
    return _WS_RE.sub(" ", t).strip()


def remove_emoji(text: str) -> str:
    return _cleanup(_emoji_pkg.replace_emoji(text, replace=" "))


def demojize(text: str) -> str:
    return _cleanup(_emoji_pkg.demojize(text, delimiters=(" :", ": "), language="en"))


def has_emoji(text: str) -> bool:
    return _emoji_pkg.emoji_count(text) > 0


def emoji_list(text: str) -> list[str]:
    return [e["emoji"] for e in _emoji_pkg.emoji_list(text)]


def preprocess_many(texts, prep: str = "P1", emoji: str = "E0") -> list[str]:
    return [preprocess(t, prep, emoji) for t in texts]


def spec_string(prep: str, emoji: str) -> str:
    return f"{prep}+{emoji}"


# ---------------------------------------------------------------------------------------------
# Bangla-aware word tokenisation (used by TF-IDF word features)
# ---------------------------------------------------------------------------------------------
# Python's ``re`` treats Bangla vowel signs (Mc/Mn), hasanta/virama, nukta and chandrabindu as
# NON-word characters, so sklearn's default pattern r"(?u)\b\w+\b" splits "তুমি" into "ত", "ম".
# The pattern below adds every combining mark of the Bengali block plus ZWJ/ZWNJ to \w.
BENGALI_MARKS = "ঁ-ঃ়া-ৄেৈো-্ৗৢৣ৾"
BANGLA_TOKEN_PATTERN = r"(?u)(?:\w|[" + BENGALI_MARKS + ZWNJ + ZWJ + r"])+"
DEFAULT_TOKEN_PATTERN = r"(?u)\b\w+\b"          # Model A's pattern, kept only for the diagnostic
_BANGLA_TOKEN_RE = re.compile(BANGLA_TOKEN_PATTERN)


def bangla_words(text: str) -> list[str]:
    return _BANGLA_TOKEN_RE.findall(text)


# ---------------------------------------------------------------------------------------------
# Script / character classification helpers (analysis only)
# ---------------------------------------------------------------------------------------------
def is_bengali(ch: str) -> bool:
    return "ঀ" <= ch <= "৿"


def is_latin_letter(ch: str) -> bool:
    return ("a" <= ch.lower() <= "z") or ("À" <= ch <= "ɏ" and ch.isalpha())


def char_class(ch: str) -> str:
    if is_bengali(ch):
        cat = unicodedata.category(ch)
        if ch == "্":
            return "bengali_hasanta"
        if cat in ("Mn", "Mc"):
            return "bengali_sign"
        if cat == "Nd":
            return "bengali_digit"
        return "bengali_letter" if cat.startswith("L") else "bengali_other"
    if is_latin_letter(ch):
        return "latin_letter"
    if ch.isdigit():
        return "other_digit"
    if ch.isspace():
        return "space"
    if ch in (ZWJ, ZWNJ):
        return "zwj_zwnj"
    cat = unicodedata.category(ch)
    if cat.startswith("P"):
        return "punctuation"
    if cat in ("So", "Sk", "Sm", "Sc") or ch in ("️", "︎"):
        return "symbol_or_emoji"
    if cat == "Cf":
        return "format_char"
    if cat == "Cc":
        return "control_char"
    return "other"


