"""Conservative, deterministic Banglish spelling normaliser (Phase 3).

N0: identity.  N1: exact-token high-confidence dictionary mappings.  N2: N1 + constrained fuzzy matching
for tokens absent from the training vocabulary whose skeleton key maps to exactly ONE canonical form
within Levenshtein distance <= 2.

Never touched: emojis, punctuation, digits, whitespace, URLs/mentions/hashtags, negation words, identity /
religious / political terms, English stop-words, tokens glued to digits. Offensive words are not censored.
Runs offline; needs only the dictionary JSON. Idempotent: canonical forms are never variants, and fuzzy
targets are canonical forms (which are in the vocabulary, so never re-mapped).
"""
from __future__ import annotations

from . import textspan as ts
from .dictionary import skeleton

VERSION = "p3-norm-1.0"


class Normaliser:
    def __init__(self, dictionary: dict, mode: str = "N1"):
        if mode not in ("N0", "N1", "N2"):
            raise ValueError(f"unknown normaliser mode {mode}")
        self.mode = mode
        self.map = dictionary["mapping"]
        self.vocab = set(dictionary["vocabulary"])
        self.skel = dictionary["skeleton_to_canonical"]
        self.dict_version = dictionary["version"]
        self.version = f"{VERSION}/{mode}/{dictionary['version']}"

    def _target(self, low: str):
        if ts.is_protected(low) or low in ts.EN_STOP or low in ts.ENGLISH_GUARD:
            return None, None
        if low in self.map:
            return self.map[low], "dictionary_exact"
        if self.mode == "N2" and low not in self.vocab and len(low) >= 3:
            cands = self.skel.get(skeleton(low), [])
            if len(cands) == 1 and ts.levenshtein(low, cands[0]) <= 2 and cands[0] != low:
                return cands[0], "fuzzy_skeleton_unique"
        return None, None

    def normalise(self, text: str) -> dict:
        if not isinstance(text, str):
            raise TypeError(f"input must be a string, got {type(text).__name__}")
        if self.mode == "N0":
            return {"original": text, "normalised": text, "changes": [], "n_changed_tokens": 0,
                    "unresolved_oov_tokens": [], "normaliser_version": self.version}
        out, last, changes, unresolved = [], 0, [], []
        for s, e, tok in ts.token_spans(text):
            low = tok.lower()
            tgt, ev = self._target(low)
            if tgt is not None:
                new = ts.match_case(tok, tgt)
                out.append(text[last:s] + new)
                changes.append({"start": s, "end": e, "from": tok, "to": new, "evidence": ev})
            else:
                out.append(text[last:e])
                if low not in self.vocab and not ts.is_protected(low):
                    unresolved.append(tok)
            last = e
        out.append(text[last:])
        return {"original": text, "normalised": "".join(out), "changes": changes,
                "n_changed_tokens": len(changes), "unresolved_oov_tokens": unresolved,
                "normaliser_version": self.version}

    def __call__(self, text: str) -> str:
        return self.normalise(text)["normalised"]

    def many(self, texts) -> list[str]:
        return [self(t) for t in texts]
