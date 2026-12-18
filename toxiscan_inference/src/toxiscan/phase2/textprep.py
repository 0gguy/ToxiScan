"""Emoji preprocessing variants for the controlled ablation.

E0  original text (emojis kept)
E1  complete emoji sequences removed (ZWJ sequences, skin-tone modifiers, flags, keycaps)
E2  emojis replaced by their English CLDR short names, e.g. 😂 -> " :face_with_tears_of_joy: "

Uses the ``emoji`` package (Unicode emoji data), which matches whole sequences, so letters,
digits and punctuation that are not part of an emoji sequence are never touched.
"""
from __future__ import annotations

import re

import emoji

_WS = re.compile(r"\s+")
# Stray joiners / variation selectors left without a base emoji (not letters, digits or punctuation).
_STRAY = re.compile(r"[︎️‍]")

VARIANTS = ("E0", "E1", "E2")


def has_emoji(text: str) -> bool:
    return emoji.emoji_count(text) > 0


def remove_emoji(text: str) -> str:
    out = emoji.replace_emoji(text, replace=" ")
    out = _STRAY.sub("", out)
    return _WS.sub(" ", out).strip()


def demojize(text: str) -> str:
    out = emoji.demojize(text, delimiters=(" :", ": "), language="en")
    out = _STRAY.sub("", out)
    return _WS.sub(" ", out).strip()


def preprocess(text: str, variant: str = "E0") -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if variant == "E0":
        return text
    if variant == "E1":
        return remove_emoji(text)
    if variant == "E2":
        return demojize(text)
    raise ValueError(f"unknown preprocessing variant {variant!r}")


def preprocess_many(texts, variant: str = "E0") -> list[str]:
    return [preprocess(t, variant) for t in texts]
