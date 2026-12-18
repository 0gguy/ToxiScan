"""Deterministic Banglish spelling-perturbation generator (Phase 3, protocol section 3).

Three benchmark groups, never merged:
  NAT  naturally observed variants (training-only dictionary clusters)
  SYN  rule-based romanisation / phonetic families
  TYP  general typing noise
Every output records what was actually changed. Rules that do not apply are not forced; comments
with no applicable token are 'unchanged' and are excluded from robustness cohorts.
"""
from __future__ import annotations

import hashlib
import math
import random

import pandas as pd

from . import textspan as ts

VERSION = "p3-perturb-1.0"

GROUPS = {
    "NAT": ["natural_variant"],
    "SYN": ["vowel_omission", "vowel_substitution", "phonetic_consonant", "consonant_doubling", "abbreviation"],
    "TYP": ["keyboard_typo", "repetition", "spacing"],
}
FAMILY_GROUP = {f: g for g, fs in GROUPS.items() for f in fs}
SEVERITIES = ("S1", "S2", "S3")

ABBREVIATIONS = {
    "amar": "amr", "tomar": "tmr", "tumi": "tmi", "keno": "kno", "onek": "onk", "kharap": "khrp", "kemon": "kmn",
    "ekhon": "ekhn", "korbo": "krbo", "korte": "krte", "hobe": "hbe", "bhalo": "vlo", "valo": "vlo", "jonno": "jnno",
    "please": "plz", "thanks": "thnx", "kotha": "ktha", "tomake": "tmk", "amake": "amk", "apnar": "apnr",
    "kichu": "kisu", "shob": "sb", "sob": "sb", "kore": "kre", "bolo": "blo", "accha": "acha", "thik": "thk",
    "tader": "tdr", "amader": "amdr", "tomader": "tmdr", "akhon": "akhn", "kotodin": "ktdin", "manush": "mnush",
}
# th->t, kh->k and a->o were dropped after inspection (kotha->kota, amar->amor change meaning).
PHONETIC = [("bh", "v"), ("v", "bh"), ("sh", "s"), ("ph", "f"), ("f", "ph"), ("z", "j"), ("j", "z"), ("ch", "s")]
VOWEL_SUB = [("o", "u"), ("u", "o"), ("ee", "i"), ("oo", "u"), ("i", "ee")]
CH_S_ENDINGS = ("che", "chi", "chen", "cho", "chis", "chhe", "chhi")      # ache->ase, korche->korse
KEYBOARD = {r: row for row in ("qwertyuiop", "asdfghjkl", "zxcvbnm") for r in row}


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, (*parts, VERSION))).encode()).hexdigest()[:16], 16)


# ---- token rules: each returns a new lowercase token or None if not applicable --------------
def vowel_omission(t, rng):
    """Drop internal vowels (onek->onk, keno->kno, tumi->tmi, tomar->tmr); keep the first and last letter and
    any vowel that is part of a vowel cluster (bhai, koi)."""
    if len(t) < 4:
        return None
    keep = []
    for i, c in enumerate(t):
        internal = 0 < i < len(t) - 1
        cluster = (i > 0 and t[i - 1] in ts.VOWELS) or (i + 1 < len(t) and t[i + 1] in ts.VOWELS)
        if internal and c in ts.VOWELS and not cluster:
            continue
        keep.append(c)
    new = "".join(keep)
    cons = sum(c not in ts.VOWELS for c in new)
    return new if new != t and len(new) >= 3 and cons >= 2 else None


def vowel_substitution(t, rng):
    opts = [(i, a, b) for a, b in VOWEL_SUB for i in range(1, len(t) - len(a) + 1) if t[i:i + len(a)] == a
            and not (a == "a" and i == len(t) - 1)]
    if not opts:
        return None
    i, a, b = rng.choice(opts)
    return t[:i] + b + t[i + len(a):]


def phonetic_consonant(t, rng):
    opts = []
    for a, b in PHONETIC:
        start = 1 if a == "ch" else 0
        for i in range(start, len(t) - len(a) + 1):
            if t[i:i + len(a)] != a:
                continue
            if len(a) == 1 and i + 1 < len(t) and t[i + 1] == "h":      # 'v' etc. not part of a digraph
                continue
            if a == "ch" and not (t.endswith(CH_S_ENDINGS) and i >= len(t) - 4):
                continue
            opts.append((i, a, b))
    if not opts:
        return None
    i, a, b = rng.choice(opts)
    return t[:i] + b + t[i + len(a):]


def consonant_doubling(t, rng):
    dbl = [i for i in range(1, len(t) - 1) if t[i] == t[i + 1] and t[i] not in ts.VOWELS]
    if dbl:
        i = rng.choice(dbl)
        return t[:i] + t[i + 1:]
    opts = [i for i in range(1, len(t) - 1) if t[i] not in ts.VOWELS and t[i - 1] in ts.VOWELS
            and t[i + 1] in ts.VOWELS and t[i] not in "hwy"]
    if not opts:
        return None
    i = rng.choice(opts)
    return t[:i] + t[i] + t[i:]


def abbreviation(t, rng):
    return ABBREVIATIONS.get(t)


def keyboard_typo(t, rng):
    if len(t) < 4:
        return None
    op = rng.choice(["sub", "swap", "del"])
    i = rng.randrange(1, len(t) - 1)
    if op == "sub":
        row = KEYBOARD.get(t[i])
        if not row:
            return None
        k = row.index(t[i])
        nb = [row[j] for j in (k - 1, k + 1) if 0 <= j < len(row)]
        return t[:i] + rng.choice(nb) + t[i + 1:]
    if op == "swap":
        if t[i] == t[i + 1]:
            return None
        return t[:i] + t[i + 1] + t[i] + t[i + 2:]
    return t[:i] + t[i + 1:]


def repetition(t, rng):
    vs = [i for i, c in enumerate(t) if c in ts.VOWELS]
    i = vs[-1] if vs and vs[-1] >= len(t) - 2 else (len(t) - 1)
    return t[:i + 1] + t[i] * rng.choice([2, 3]) + t[i + 1:]


TOKEN_RULES = {f: globals()[f] for f in ("vowel_omission", "vowel_substitution", "phonetic_consonant",
                                         "consonant_doubling", "abbreviation", "keyboard_typo", "repetition")}


class Perturber:
    def __init__(self, nat_clusters: dict[str, list[str]] | None = None):
        self.nat = {}
        for members in (nat_clusters or {}).values():
            for m in members:
                self.nat[m] = [x for x in members if x != m]

    def natural_variant(self, t, rng):
        alts = self.nat.get(t)
        return rng.choice(alts) if alts else None

    def eligible(self, text: str, group: str):
        out = []
        for s, e, tok in ts.token_spans(text):
            low = tok.lower()
            if len(low) < 3 or ts.is_protected(low):
                continue
            if group == "SYN" and (low in ts.EN_STOP or low in ts.ENGLISH_GUARD):
                continue
            out.append((s, e, tok))
        return out

    @staticmethod
    def target_k(severity: str, n_eligible: int) -> int:
        return {"S1": 1, "S2": 2}.get(severity) or min(max(3, math.ceil(0.35 * n_eligible)), 8)

    def perturb(self, text: str, pair_id: str, group: str, severity: str, families: list[str] | None = None) -> dict:
        fams = families or GROUPS[group]
        rng = random.Random(_seed(pair_id, group, severity, ",".join(fams)))
        spans = self.eligible(text, group)
        k = self.target_k(severity, len(spans))
        order = list(range(len(spans)))
        rng.shuffle(order)
        edits, used = [], set()
        for idx in order:
            if len(edits) >= k:
                break
            if idx in used:
                continue
            s, e, tok = spans[idx]
            low = tok.lower()
            for fam in rng.sample(fams, len(fams)):
                new = None
                if fam == "natural_variant":
                    new = self.natural_variant(low, rng)
                elif fam == "spacing":
                    nxt = spans[idx + 1] if idx + 1 < len(spans) else None
                    if nxt and idx + 1 not in used and text[e:nxt[0]] == " " and rng.random() < 0.5:
                        edits.append({"start": s, "end": nxt[0] + 0, "new": tok, "family": fam, "op": "merge",
                                      "from": text[s:nxt[0]], "token": tok})
                        used.update({idx, idx + 1})
                        break
                    if len(low) >= 5:
                        cut = rng.randrange(2, len(low) - 1)
                        new_tok = tok[:cut] + " " + tok[cut:]
                        edits.append({"start": s, "end": e, "new": new_tok, "family": fam, "op": "split",
                                      "from": tok, "token": tok})
                        used.add(idx)
                        break
                    continue
                else:
                    new = TOKEN_RULES[fam](low, rng)
                if new and new != low:
                    edits.append({"start": s, "end": e, "new": ts.match_case(tok, new), "family": fam, "op": "token",
                                  "from": tok, "token": tok})
                    used.add(idx)
                    break
        edits.sort(key=lambda x: x["start"])
        out, last = [], 0
        for ed in edits:
            out.append(text[last:ed["start"]] + ed["new"])
            last = ed["end"]
        out.append(text[last:])
        new_text = "".join(out)
        n = len(edits)
        status = "unchanged" if n == 0 else ("complete" if n >= k else "partial")
        return {"pair_id": pair_id, "group": group, "families_allowed": "|".join(fams), "severity": severity,
                "target_k": k, "n_modified_tokens": n, "status": status, "n_eligible_tokens": len(spans),
                "families_applied": "|".join(ed["family"] for ed in edits),
                "edits": "; ".join(f"{ed['from']}->{ed['new']}" for ed in edits),
                "original": text, "perturbed": new_text,
                "char_edit_distance": ts.levenshtein(text, new_text),
                "norm_edit_distance": round(ts.nedit(text, new_text), 4),
                "seed": _seed(pair_id, group, severity, ",".join(fams)), "generator_version": VERSION,
                "semantic_review": "pending_human_review"}


def generate(df: pd.DataFrame, perturber: Perturber, text_col: str = "text_banglish") -> pd.DataFrame:
    """Benchmark set: every (group, severity) + every family at S2, one variant per comment."""
    rows = []
    for pid, text in zip(df["pair_id"], df[text_col]):
        for g in GROUPS:
            for s in SEVERITIES:
                rows.append({"condition": f"{g}-{s}", **perturber.perturb(text, pid, g, s)})
        for f, g in FAMILY_GROUP.items():
            if g == "NAT":
                continue          # NAT has a single family; NAT-S2 already covers it
            rows.append({"condition": f"FAM-{f}-S2", **perturber.perturb(text, pid, g, "S2", [f])})
    return pd.DataFrame(rows)
