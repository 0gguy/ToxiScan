"""Training-only Banglish spelling dictionary (Phase 3).

Evidence:
  1. training-partition token frequencies (Banglish), and
  2. offline position alignment with the paired Bangla text of TRAINING rows that have equal token counts
     and no alignment-suspect flag.
Toxicity labels, validation text and test text are never used. ``build`` takes an explicit DataFrame of
fitting rows, so OOF evaluation can re-fit the dictionary inside each fold.

Acceptance (protocol section 4, tightened by DEV-1/DEV-2): variant and canonical share a phonetic skeleton key
and align to the same dominant Bangla word; the variant has >= 3 aligned occurrences, dominant share >= 0.6, no second Bangla
word with share >= 0.25; normalised edit distance <= 0.5; both lengths >= 3; not in the English guard list; variant not protected,
not a negation and not an English stop-word; and (deviation DEV-1) neither form equals the other plus
trailing vowels (possible particle / suffix such as amaro vs amar). Canonical = most frequent training spelling of that word
inside the skeleton cluster.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict

import pandas as pd

from . import textspan as ts

VERSION = "p3-dict-1.0"
BEN_RE = re.compile(r"[ঀ-৿]+")
MIN_ALIGNED = 3                     # DEV-2 (protocol said 2)
MIN_SHARE = 0.6
MAX_SECOND_SHARE = 0.25
MAX_NEDIT = 0.5


def skeleton(tok: str) -> str:
    t = tok.lower()
    for a, b in (("bh", "v"), ("ph", "f"), ("sh", "s"), ("z", "j"), ("ee", "i"), ("oo", "u")):
        t = t.replace(a, b)
    t = re.sub(r"(.)\1+", r"\1", t)
    return t[:1] + re.sub(r"[aeiou]", "", t[1:])


def is_suffix_variant(a: str, b: str) -> bool:
    """True when one form is the other plus trailing vowel(s), e.g. amaro/amar, ajo/aj (particle -o)."""
    short, long_ = sorted((a, b), key=len)
    return long_.startswith(short) and len(long_) > len(short) and set(long_[len(short):]) <= ts.VOWELS


def latin_tokens(text: str) -> list[str]:
    return [t.lower() for _, _, t in ts.token_spans(ts.nfc(text))]


def build(rows: pd.DataFrame, text_col="text_banglish", bangla_col="text_bangla",
          suspect_col="flag_alignment_suspect") -> dict:
    assert set(rows["partition"]) == {"train"}, "dictionary may only be fitted on training rows"
    freq = Counter()
    align = defaultdict(Counter)
    n_aligned_rows = 0
    for a, b, sus in zip(rows[text_col], rows[bangla_col], rows[suspect_col]):
        la = latin_tokens(a)
        freq.update(la)
        lb = BEN_RE.findall(ts.nfc(b))
        if not sus and len(la) == len(lb) and la:
            n_aligned_rows += 1
            for x, y in zip(la, lb):
                align[x][y] += 1
    info = {}
    for t, f in freq.items():
        c = align.get(t)
        n = sum(c.values()) if c else 0
        top = c.most_common(2) if c else []
        info[t] = {"freq": f, "n_aligned": n, "bangla": top[0][0] if top else None,
                   "share": top[0][1] / n if n else 0.0, "second_share": top[1][1] / n if len(top) > 1 else 0.0}
    clusters = defaultdict(list)
    for t in freq:
        clusters[skeleton(t)].append(t)

    def clean(t):
        i = info[t]
        return i["n_aligned"] >= MIN_ALIGNED and i["share"] >= MIN_SHARE and i["second_share"] < MAX_SECOND_SHARE

    records, mapping, canon = [], {}, {}
    for sk, toks in clusters.items():
        by_word = defaultdict(list)
        for t in toks:
            if clean(t):
                by_word[info[t]["bangla"]].append(t)
        for word, members in by_word.items():
            c = max(members, key=lambda t: (info[t]["freq"], -len(t), t))
            canon[c] = word
        # candidate records: every multi-member skeleton cluster member with freq >= 2
        if len(toks) < 2:
            continue
        for v in toks:
            if info[v]["freq"] < 2:
                continue
            others = [t for t in toks if t != v]
            cand = max(others, key=lambda t: (info[t]["freq"], -len(t), t))
            iv = info[v]
            reason = None
            if v in canon:
                reason = "is_canonical_form"
            elif ts.is_protected(v):
                reason = f"protected_{ts.is_protected(v)}"
            elif v in ts.EN_STOP:
                reason = "english_stopword"
            elif v in ts.ENGLISH_GUARD:
                reason = "english_word_guard"
            elif len(v) < 3:
                reason = "too_short"
            elif iv["n_aligned"] < MIN_ALIGNED:
                reason = "insufficient_alignment_evidence"
            elif iv["second_share"] >= MAX_SECOND_SHARE or iv["share"] < MIN_SHARE:
                reason = "ambiguous_bangla_alignment"
            else:
                same = [t for t in by_word.get(iv["bangla"], []) if t != v]
                if not same:
                    reason = "no_cluster_member_with_same_bangla_word"
                else:
                    cand = max(same, key=lambda t: (info[t]["freq"], -len(t), t))
                    if cand not in canon:
                        reason = "candidate_not_canonical"
                    elif ts.nedit(v, cand) > MAX_NEDIT:
                        reason = "edit_distance_too_large"
                    elif is_suffix_variant(v, cand):
                        reason = "possible_suffix_or_particle"
            accepted = reason is None
            if accepted:
                mapping[v] = cand
            records.append({"variant": v, "canonical_candidate": cand, "skeleton": sk,
                            "variant_freq": iv["freq"], "canonical_freq": info[cand]["freq"],
                            "variant_n_aligned": iv["n_aligned"], "variant_bangla": iv["bangla"],
                            "variant_share": round(iv["share"], 3), "variant_second_share": round(iv["second_share"], 3),
                            "canonical_bangla": info[cand]["bangla"], "nedit": round(ts.nedit(v, cand), 3),
                            "evidence": "bangla_alignment+skeleton" if iv["n_aligned"] else "skeleton_only",
                            "confidence": "high" if accepted else ("low" if iv["n_aligned"] < MIN_ALIGNED else "medium"),
                            "accepted": accepted, "reason": reason or "accepted"})
    # idempotence: no canonical form is itself a variant; chains are impossible by construction
    assert not (set(mapping) & set(mapping.values()))
    vocab = sorted(freq)
    skel_canon = defaultdict(set)
    for c in canon:
        skel_canon[skeleton(c)].add(c)
    d = {"version": VERSION, "n_rows": int(len(rows)), "n_aligned_rows": n_aligned_rows,
         "rows_sha256": hashlib.sha256("\n".join(sorted(rows["pair_id"].astype(str))).encode()).hexdigest(),
         "params": {"min_aligned": MIN_ALIGNED, "min_share": MIN_SHARE, "max_second_share": MAX_SECOND_SHARE,
                    "max_nedit": MAX_NEDIT},
         "mapping": dict(sorted(mapping.items())), "canonical_forms": sorted(canon),
         "skeleton_to_canonical": {k: sorted(v) for k, v in sorted(skel_canon.items())},
         "vocabulary": vocab}
    d["records"] = records
    return d


def clusters_from(d: dict) -> dict[str, list[str]]:
    """canonical -> [canonical, accepted variants...] (for the NAT perturbation family)."""
    cl = defaultdict(list)
    for v, c in d["mapping"].items():
        cl[c].append(v)
    return {c: [c] + sorted(vs) for c, vs in cl.items()}


def save(d: dict, path_json, path_records_csv=None) -> str:
    body = {k: v for k, v in d.items() if k != "records"}
    s = json.dumps(body, ensure_ascii=False, indent=0, sort_keys=True)
    path_json.parent.mkdir(parents=True, exist_ok=True)
    path_json.write_text(s, encoding="utf-8")
    if path_records_csv is not None:
        pd.DataFrame(d["records"]).to_csv(path_records_csv, index=False, encoding="utf-8-sig")
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load(path_json) -> dict:
    return json.loads(path_json.read_text(encoding="utf-8"))
