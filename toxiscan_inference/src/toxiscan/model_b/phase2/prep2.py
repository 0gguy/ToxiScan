"""Prompt 2 preprocessing registry. Delegates to the frozen Prompt 1 functions and adds:

PO  official csebuetnlp normaliser (adapter with verified parity), then strip.
Emoji variants E0/E1/E2 are Prompt 1's (E2 = whole-sequence CLDR names via the emoji package; ZWJ sequences,
skin tones and keycaps become ONE name, so their identity survives tokenizers that strip ZWJ).
"""
from __future__ import annotations

from .. import unicode_prep as U
from . import official_norm as O

PREPS = ("P0", "P1", "P2", "PO")


def base(text: str, prep: str) -> str:
    if prep == "PO":
        return O.p_official(text)
    return U._P[prep](text)


def preprocess(text: str, prep: str = "P1", emoji: str = "E0") -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    t = base(text, prep)
    if emoji == "E1":
        t = U.remove_emoji(t)
    elif emoji == "E2":
        t = U.demojize(t)
    elif emoji != "E0":
        raise ValueError(emoji)
    return t


def preprocess_many(texts, prep="P1", emoji="E0"):
    return [preprocess(t, prep, emoji) for t in texts]
