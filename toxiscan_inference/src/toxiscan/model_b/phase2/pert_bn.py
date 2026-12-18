"""Deterministic Bangla-script perturbation generator (Prompt 2 protocol section 8).

Benchmark groups are never merged:
  U    canonical Unicode equivalence (NFD / precomposed nukta / NFC) - separate benchmark (``unicode_variants``)
  NAT  alternatives observed in TRAINING text (accepted dictionary clusters)
  SYN  rule-based Bangla spelling variation
  TYP  typing noise (BCC National keyboard adjacency, repetition, omission, spacing)
  FMT  formatting / orthographic-sensitivity diagnostic (ZWJ / ZWNJ / ZWSP insertion, NBSP, VS16 removal);
       NOT canonical equivalence.

Edits are grapheme-aware (``regex`` \\X). Only pure-Bangla word tokens with >= 2 graphemes are eligible; negation,
identity / religious / political terms, digits, emojis, URLs, Latin and punctuation are never edited. A SYN/TYP
result that is an existing training word (count >= 2) is rejected unless the dictionary accepts it as a NAT
variant of the original (collision rule). Every record states what was actually changed.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
import unicodedata

import regex

from .. import unicode_prep as U
from ..diagnostics import IDENTITY_TERMS_BN
from . import cfg as C

VERSION = "mb2-perturb-1.0"
GROUPS = {
    "NAT": ["natural_variant"],
    "SYN": ["vowel_length", "sibilant", "nasal_n", "ja_ya", "final_o_kar", "chandrabindu_drop", "ya_phala_drop",
            "ksha_kha", "colloquial_ch_s"],
    "TYP": ["keyboard_adjacent", "repetition", "omission", "spacing"],
}
FAMILY_GROUP = {f: g for g, fs in GROUPS.items() for f in fs}
SEVERITIES = ("S1", "S2", "S3")
FMT_FAMILIES = ["insert_zwj", "insert_zwnj", "insert_zwsp", "nbsp_spaces", "remove_vs16"]

HASANTA, NUKTA, O_KAR, CHANDRA = "্", "়", "ো", "ঁ"
ZWJ, ZWNJ, ZWSP, NBSP, VS16 = "‍", "‌", "​", " ", "️"
NEGATION = {U.p1(w) for w in ("না", "নাই", "নেই", "নয়", "নি", "নও", "নন", "নহে", "নাহ", "নাকি")}
PROTECTED_PREFIXES = tuple(U.p1(t) for t in IDENTITY_TERMS_BN) + tuple(U.p1(t) for t in (
    "আওয়ামী", "জামায়াত", "হাসিনা", "খালেদা", "জিয়া", "তারেক", "ইউনূস", "বিএনপি", "জাতীয়", "লীগ", "খ্রিস্টান", "বৌদ্ধ"))
CONSONANTS = set(chr(c) for c in range(0x0995, 0x09B9 + 1)) | {"ৎ", "ড়", "ঢ়", "য়"}
KB_CONS = CONSONANTS - {"ড়", "ঢ়", "য়"}     # precomposed nukta letters never occur in NFC text
VOWEL_SIGNS = set("ািীুূৃৄেৈোৌ")
BN_WORD_RE = regex.compile(r"[ঀ-৥ৰ-৿‌‍]+")       # Bengali block minus digits (U+09E6-09EF)
URL_RE = re.compile(r"(https?://\S+|www\.\S+|@\w+|#\w+)", re.IGNORECASE)


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, (*parts, VERSION))).encode()).hexdigest()[:16], 16)


def graphemes(s: str) -> list[str]:
    return regex.findall(r"\X", s)


def lev(a, b) -> int:
    """Levenshtein distance over sequences (code points or grapheme lists)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def is_protected(tok: str) -> str | None:
    if tok in NEGATION:
        return "negation"
    if tok.startswith(PROTECTED_PREFIXES):
        return "identity_religious_political"
    return None


# ---- BCC National (Jatiya) keyboard adjacency, parsed from xkeyboard-config symbols/bd ------------------------
def _layout():
    txt = (C.PERTURBATIONS / "xkeyboard-config_symbols_bd.txt").read_text(encoding="utf-8")
    basic = txt.split('xkb_symbols "basic"')[1].split("xkb_symbols")[0]
    rows = {}
    for m in re.finditer(r"key <(A[DCB])(\d\d)> \{\[\s*([^,\]]+),\s*([^,\]]+)", basic):
        row, col, l1, l2 = m.group(1), int(m.group(2)), m.group(3).strip(), m.group(4).strip()
        conv = lambda s: chr(int(s[1:], 16)) if re.fullmatch(r"U[0-9A-F]{4}", s) else None  # noqa: E731
        rows.setdefault(row, {})[col] = (conv(l1), conv(l2))
    adj = {}
    for row, keys in rows.items():
        for col, levels in keys.items():
            for lv, ch in enumerate(levels):
                if ch not in KB_CONS:
                    continue
                nb = [keys[c][lv] for c in (col - 1, col + 1) if c in keys and keys[c][lv] in KB_CONS]
                if nb:
                    adj[ch] = nb
    return adj


_ADJ = None


def keyboard_neighbours() -> dict:
    global _ADJ
    if _ADJ is None:
        _ADJ = _layout()
    return _ADJ


# ---- token rules (token is P1/NFC text; return new token or None) ------------------------------------------
def _pick(rng, idxs):
    return rng.choice(idxs) if idxs else None


def vowel_length(t, rng):
    sw = {"ি": "ী", "ী": "ি", "ু": "ূ", "ূ": "ু",
          "ই": "ঈ", "ঈ": "ই", "উ": "ঊ", "ঊ": "উ"}
    i = _pick(rng, [k for k, c in enumerate(t) if c in sw])
    return None if i is None else t[:i] + sw[t[i]] + t[i + 1:]


def _swap_set(t, rng, chars, guard=None):
    idx = [k for k, c in enumerate(t) if c in chars and (guard is None or guard(t, k))]
    i = _pick(rng, idx)
    if i is None:
        return None
    return t[:i] + rng.choice([c for c in chars if c != t[i]]) + t[i + 1:]


def sibilant(t, rng):
    return _swap_set(t, rng, ["শ", "ষ", "স"])


def nasal_n(t, rng):
    return _swap_set(t, rng, ["ন", "ণ"])


def ja_ya(t, rng):
    # never touch য that carries a nukta (য়) or that is part of ya-phala (্য)
    guard = lambda s, k: not (k + 1 < len(s) and s[k + 1] == NUKTA) and not (k > 0 and s[k - 1] == HASANTA)  # noqa: E731
    return _swap_set(t, rng, ["জ", "য"], guard)


def final_o_kar(t, rng):
    if t.endswith(O_KAR) and len(t) >= 3 and t[-2] in CONSONANTS:
        return t[:-1]
    if len(graphemes(t)) >= 2 and t[-1] in CONSONANTS and (len(t) < 2 or t[-2] != HASANTA):
        return t + O_KAR
    return None


def chandrabindu_drop(t, rng):
    i = _pick(rng, [k for k, c in enumerate(t) if c == CHANDRA])
    return None if i is None else t[:i] + t[i + 1:]


def ya_phala_drop(t, rng):
    idx = [k for k in range(1, len(t) - 1) if t[k] == HASANTA and t[k + 1] == "য" and not (k + 2 < len(t) and t[k + 2] == NUKTA)]
    i = _pick(rng, idx)
    return None if i is None else t[:i] + t[i + 2:]


def ksha_kha(t, rng):
    k = "ক্ষ"
    return t.replace(k, "খ", 1) if k in t else None


_CH_S = regex.compile("(?<!্)ছ(েন|িস|িল|ে|ি|ো)$")


def colloquial_ch_s(t, rng):
    m = _CH_S.search(t)
    return None if not m else t[:m.start()] + "স" + t[m.start() + 1:]


def keyboard_adjacent(t, rng):
    adj = keyboard_neighbours()
    i = _pick(rng, [k for k, c in enumerate(t) if c in adj and not (k + 1 < len(t) and t[k + 1] == NUKTA)])
    return None if i is None else t[:i] + rng.choice(adj[t[i]]) + t[i + 1:]


def repetition(t, rng):
    return t + t[-1] * 2 if t[-1] in VOWEL_SIGNS else None


def omission(t, rng):
    g = graphemes(t)
    if len(g) < 3:
        return None
    i = rng.randrange(1, len(g))
    return "".join(g[:i] + g[i + 1:])


TOKEN_RULES = {f: globals()[f] for f in GROUPS["SYN"] + ["keyboard_adjacent", "repetition", "omission"]}


class Perturber:
    def __init__(self, vocab_counts: dict[str, int] | None = None, nat_clusters: dict[str, list[str]] | None = None):
        self.vocab = vocab_counts or {}
        self.nat = {}
        for members in (nat_clusters or {}).values():
            for m in members:
                self.nat[m] = [x for x in members if x != m]

    def spans(self, text: str):
        masks = [m.span() for m in URL_RE.finditer(text)]
        out = []
        for m in BN_WORD_RE.finditer(text):
            s, e = m.span()
            tok = m.group()
            if any(a <= s < b for a, b in masks) or len(graphemes(tok)) < 2 or is_protected(tok):
                continue
            if not any(c in CONSONANTS or "অ" <= c <= "ঔ" for c in tok):
                continue
            out.append((s, e, tok))
        return out

    def collides(self, orig: str, new: str) -> bool:
        return self.vocab.get(new, 0) >= 2 and new not in self.nat.get(orig, [])

    @staticmethod
    def target_k(severity, n_eligible):
        return {"S1": 1, "S2": 2}.get(severity) or min(max(3, math.ceil(0.35 * n_eligible)), 8)

    def perturb(self, text, pair_id, group, severity, families=None) -> dict:
        text = U.p1(text)                       # all benchmarks start from canonical (NFC) text
        fams = families or GROUPS[group]
        seed = _seed(pair_id, group, severity, ",".join(fams))
        rng = random.Random(seed)
        spans = self.spans(text)
        k = self.target_k(severity, len(spans))
        order = list(range(len(spans)))
        rng.shuffle(order)
        edits, used, rejected = [], set(), 0
        for idx in order:
            if len(edits) >= k:
                break
            if idx in used:
                continue
            s, e, tok = spans[idx]
            for fam in rng.sample(fams, len(fams)):
                if fam == "spacing":
                    nxt = spans[idx + 1] if idx + 1 < len(spans) else None
                    if nxt and idx + 1 not in used and text[e:nxt[0]] == " " and rng.random() < 0.5:
                        edits.append({"start": s, "end": nxt[0], "new": tok, "family": fam, "from": text[s:nxt[0]]})
                        used.update({idx, idx + 1})
                        break
                    g = graphemes(tok)
                    if len(g) >= 4:
                        cut = rng.randrange(2, len(g) - 1)
                        edits.append({"start": s, "end": e, "new": "".join(g[:cut]) + " " + "".join(g[cut:]), "family": fam, "from": tok})
                        used.add(idx)
                        break
                    continue
                if fam == "natural_variant":
                    alts = self.nat.get(tok)
                    new = rng.choice(alts) if alts else None
                else:
                    new = TOKEN_RULES[fam](tok, rng)
                    if new and new != tok and self.collides(tok, new):
                        rejected += 1
                        new = None
                if new and new != tok:
                    edits.append({"start": s, "end": e, "new": new, "family": fam, "from": tok})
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
                "eligible": len(spans) > 0, "families_applied": "|".join(ed["family"] for ed in edits),
                "edits": "; ".join(f"{ed['from']}->{ed['new']}" for ed in edits), "n_collision_rejections": rejected,
                "original": text, "perturbed": new_text, "codepoint_distance": lev(text, new_text),
                "grapheme_distance": lev(graphemes(text), graphemes(new_text)), "seed": seed,
                "generator_version": VERSION, "semantic_review": "pending_human_review"}


def generate(df, perturber: Perturber, text_col: str = C.TEXT):
    import pandas as pd
    rows = []
    for pid, text in zip(df["pair_id"], df[text_col]):
        for g in GROUPS:
            for s in SEVERITIES:
                rows.append({"condition": f"{g}-{s}", **perturber.perturb(text, pid, g, s)})
        for f, g in FAMILY_GROUP.items():
            if g != "NAT":
                rows.append({"condition": f"FAM-{f}-S2", **perturber.perturb(text, pid, g, "S2", [f])})
    return pd.DataFrame(rows)


# ---- U: canonical equivalence ----------------------------------------------------------------------------
_PRE = {"ড়": "ড়", "ঢ়": "ঢ়", "য়": "য়"}


def precomposed_nukta(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    for a, b in _PRE.items():
        s = s.replace(a, b)
    return s


def unicode_variants(df, text_col: str = C.TEXT):
    import pandas as pd
    rows = []
    for pid, raw in zip(df["pair_id"], df[text_col]):
        base = unicodedata.normalize("NFC", raw)
        for name, fn in (("U-NFD", lambda s: unicodedata.normalize("NFD", s)), ("U-PRECOMPOSED", precomposed_nukta),
                         ("U-NFC", lambda s: unicodedata.normalize("NFC", s))):
            v = fn(raw)
            rows.append({"condition": name, "pair_id": pid, "original": base, "perturbed": v,
                         "canonically_equivalent": unicodedata.normalize("NFD", v) == unicodedata.normalize("NFD", raw),
                         "differs_from_nfc": v != base, "codepoint_distance": lev(base, v),
                         "status": "complete" if v != base else "unchanged", "group": "U"})
    return pd.DataFrame(rows)


# ---- FMT diagnostic (not equivalence) -------------------------------------------------------------------
def fmt_variant(text: str, pair_id: str, fam: str) -> dict:
    t = U.p1(text)
    rng = random.Random(_seed(pair_id, "FMT", fam))
    new = None
    if fam in ("insert_zwj", "insert_zwnj", "insert_zwsp"):
        ch = {"insert_zwj": ZWJ, "insert_zwnj": ZWNJ, "insert_zwsp": ZWSP}[fam]
        pos = [i + 1 for i in range(len(t) - 1) if t[i] in CONSONANTS and t[i + 1] in CONSONANTS | VOWEL_SIGNS]
        if pos:
            i = rng.choice(pos)
            new = t[:i] + ch + t[i:]
    elif fam == "nbsp_spaces":
        new = t.replace(" ", NBSP) if " " in t else None
    elif fam == "remove_vs16":
        new = text.replace(VS16, "") if VS16 in text else None
        t = text
    return {"condition": f"FMT-{fam}", "pair_id": pair_id, "original": t, "perturbed": new if new is not None else t,
            "status": "complete" if new is not None and new != t else "unchanged", "group": "FMT"}
