"""Training-only Bangla spelling dictionary and normaliser N0 / N1 / N2 (Prompt 2 protocol section 9).

Candidate pair (variant v, canonical w): both observed in the training texts given to ``build``; w reachable from v by
ONE SYN-rule edit. Accept iff count(w) >= 3 and count(w) >= 3*count(v); Banglish alignment agrees (or, without
alignment evidence, ratio >= 5); nothing protected; v has exactly one accepted target. "Canonical" = dominant
TRAINING form, not standard orthography. Labels are never used. Banglish is offline alignment evidence only.
"""
from __future__ import annotations

import collections
import re
import time

import regex

from .. import unicode_prep as U
from . import pert_bn as P

VERSION = "mb2-spelldict-1.0"
_SW = {
    "vowel_length": [("ি", "ী"), ("ু", "ূ"), ("ই", "ঈ"), ("উ", "ঊ")],
    "sibilant": [("শ", "ষ"), ("শ", "স"), ("ষ", "স")],
    "nasal_n": [("ন", "ণ")],
    "ja_ya": [("জ", "য")],
}
_BANGLISH_TOK = re.compile(r"[a-z]+")


def _sub_all(t, a, b, fam, guard=None):
    out = set()
    for i, c in enumerate(t):
        if c == a and (guard is None or guard(t, i)):
            out.add((t[:i] + b + t[i + 1:], fam))
    return out


def _ja_ya_guard(s, k):
    return not (k + 1 < len(s) and s[k + 1] == P.NUKTA) and not (k > 0 and s[k - 1] == P.HASANTA)


def syn_edits(t: str) -> set[tuple[str, str]]:
    """Every single SYN-rule edit of token t (both directions of the symmetric families, plus the deletions)."""
    out = set()
    for fam, pairs in _SW.items():
        g = _ja_ya_guard if fam == "ja_ya" else None
        for a, b in pairs:
            out |= _sub_all(t, a, b, fam, g) | _sub_all(t, b, a, fam, g)
    if t.endswith(P.O_KAR) and len(t) >= 3 and t[-2] in P.CONSONANTS:
        out.add((t[:-1], "final_o_kar"))
    if t[-1:] in P.CONSONANTS and (len(t) < 2 or t[-2] != P.HASANTA):
        out.add((t + P.O_KAR, "final_o_kar"))
    for i, c in enumerate(t):
        if c == P.CHANDRA:
            out.add((t[:i] + t[i + 1:], "chandrabindu_drop"))
    for k in range(1, len(t) - 1):
        if t[k] == P.HASANTA and t[k + 1] == "য" and not (k + 2 < len(t) and t[k + 2] == P.NUKTA):
            out.add((t[:k] + t[k + 2:], "ya_phala_drop"))
    if "ক্ষ" in t:
        out.add((t.replace("ক্ষ", "খ", 1), "ksha_kha"))
    m = P._CH_S.search(t)
    if m:
        out.add((t[:m.start()] + "স" + t[m.start() + 1:], "colloquial_ch_s"))
    out.discard((t, "vowel_length"))
    return {(w, f) for w, f in out if w != t}


def inverse_edits(t: str) -> set[tuple[str, str]]:
    """Single SYN-rule INVERSE edits (used by N2): symmetric swaps + re-insertion of dropped material."""
    out = set(syn_edits(t))
    for i in range(1, len(t) + 1):
        if t[i - 1] in P.CONSONANTS or t[i - 1] in P.VOWEL_SIGNS or "অ" <= t[i - 1] <= "ঔ":
            out.add((t[:i] + P.CHANDRA + t[i:], "inv_chandrabindu"))
        if t[i - 1] in P.CONSONANTS and (i == len(t) or t[i] != P.HASANTA):
            out.add((t[:i] + P.HASANTA + "য" + t[i:], "inv_ya_phala"))
    if "খ" in t:
        out.add((t.replace("খ", "ক্ষ", 1), "inv_ksha_kha"))
    m = regex.search("স(েন|িস|িল|ে|ি|ো)$", t)
    if m:
        out.add((t[:m.start()] + "ছ" + t[m.start() + 1:], "inv_colloquial"))
    return {(w, f) for w, f in out if w != t}


_REPEAT = regex.compile(r"(.)\1+")


def collapse_repeats(t: str) -> str:
    return _REPEAT.sub(r"\1", t)


def tokens(text: str) -> list[str]:
    return P.BN_WORD_RE.findall(U.p1(text))


def _align(bn_texts, en_texts):
    ev = collections.defaultdict(collections.Counter)
    n_rows = 0
    for bn, en in zip(bn_texts, en_texts):
        b = U.p1(str(bn)).split()
        e = str(en).lower().split()
        if len(b) != len(e) or not b:
            continue
        n_rows += 1
        for x, y in zip(b, e):
            xs, ys = P.BN_WORD_RE.findall(x), _BANGLISH_TOK.findall(y)
            if len(xs) == 1 and len(ys) == 1:
                ev[xs[0]][ys[0]] += 1
    return ev, n_rows


def _top(c: collections.Counter):
    if not c:
        return None
    (a, na), *rest = c.most_common(2)
    return None if rest and rest[0][1] == na else a          # ties -> no clear evidence


class SpellDict:
    def __init__(self, counts, mapping, records, clusters, meta):
        self.counts, self.mapping, self.records, self.clusters, self.meta = counts, mapping, records, clusters, meta

    # ---------------------------------------------------------------- normaliser
    def normalise(self, text: str, mode: str = "N1") -> dict:
        t = U.p1(text)
        if mode == "N0":
            return {"original": text, "normalised": t, "changes": [], "n_changes": 0, "version": f"{VERSION}/N0"}
        masks = [m.span() for m in P.URL_RE.finditer(t)]
        out, last, changes = [], 0, []
        for m in P.BN_WORD_RE.finditer(t):
            s, e = m.span()
            tok = m.group()
            if any(a <= s < b for a, b in masks) or P.is_protected(tok):
                continue
            new, how = self.mapping.get(tok), "N1"
            if new is None and mode == "N2" and self.counts.get(tok, 0) == 0:
                new, how = self._fuzzy(tok), "N2"
            if new and new != tok and not P.is_protected(new):
                out.append(t[last:s] + new)
                last = e
                changes.append({"from": tok, "to": new, "step": how, "start": s})
        out.append(t[last:])
        res = "".join(out)
        return {"original": text, "normalised": res, "changes": changes, "n_changes": len(changes),
                "version": f"{VERSION}/{mode}"}

    def _fuzzy(self, tok):
        c = collapse_repeats(tok)
        if c != tok:
            if self.counts.get(c, 0) >= 3:
                return self.mapping.get(c, c)
            tok = c
        cands = collections.Counter()
        for w, _ in inverse_edits(tok):
            n = self.counts.get(w, 0)
            if n:
                cands[self.mapping.get(w, w)] += n
        ok = [(w, n) for w, n in cands.most_common() if n >= 3]
        if len(ok) == 1:
            return ok[0][0]
        if len(ok) >= 2 and ok[0][1] >= 5 * ok[1][1]:
            return ok[0][0]
        return c if c != tok and self.counts.get(c, 0) else None

    def normalise_many(self, texts, mode="N1"):
        return [self.normalise(t, mode)["normalised"] for t in texts]


def build(bn_texts, en_texts=None) -> SpellDict:
    """Build from TRAINING texts only (FIT, a CV fold's training part, or the full training split)."""
    bn_texts = list(bn_texts)
    counts = collections.Counter(w for t in bn_texts for w in tokens(t))
    ev, n_align = _align(bn_texts, en_texts) if en_texts is not None else ({}, 0)
    records, accepted = [], collections.defaultdict(list)
    for v, cv in counts.items():
        if len(P.graphemes(v)) < 2:
            continue
        for w, fam in sorted(syn_edits(v)):
            cw = counts.get(w, 0)
            if not cw:
                continue
            rec = {"variant": v, "canonical": w, "family": fam, "count_variant": cv, "count_canonical": cw,
                   "ratio": round(cw / cv, 3)}
            if cw < cv:                                        # w is the minority form: record once from the other side
                continue
            av, aw = _top(ev.get(v, collections.Counter())), _top(ev.get(w, collections.Counter()))
            rec.update({"banglish_variant": av, "banglish_canonical": aw})
            if P.is_protected(v) or P.is_protected(w):
                dec, why = "reject", "protected"
            elif cv >= 5 and cw >= 5 and cw < 3 * cv:
                dec, why = "reject", "ambiguous_both_frequent"
            elif cw < 3 or cw < 3 * cv:
                dec, why = "reject", "insufficient_dominance"
            elif av and aw and av != aw:
                dec, why = "reject", "conflicting_alignment"
            elif av and aw and av == aw:
                dec, why = "accept", "alignment_agrees"
            elif cw >= 5 * cv:
                dec, why = "accept", "no_alignment_ratio_ge5"
            else:
                dec, why = "reject", "no_alignment_ratio_lt5"
            rec.update({"decision": dec, "reason": why})
            records.append(rec)
            if dec == "accept":
                accepted[v].append(rec)
    mapping = {}
    for v, recs in accepted.items():
        if len({r["canonical"] for r in recs}) > 1:
            for r in recs:
                r.update({"decision": "reject", "reason": "multiple_targets"})
            continue
        mapping[v] = recs[0]["canonical"]
    for v in list(mapping):                                   # follow chains to the final dominant form (acyclic)
        seen, w = {v}, mapping[v]
        while w in mapping and w not in seen:
            seen.add(w)
            w = mapping[w]
        mapping[v] = w
    clusters = collections.defaultdict(set)
    for v, w in mapping.items():
        clusters[w] |= {v, w}
    clusters = {w: sorted(m) for w, m in clusters.items()}
    meta = {"version": VERSION, "n_texts": len(bn_texts), "n_types": len(counts), "n_tokens": sum(counts.values()),
            "n_aligned_rows": n_align, "n_candidates": len(records), "n_accepted": len(mapping),
            "n_clusters": len(clusters),
            "reasons": dict(collections.Counter(r["reason"] for r in records))}
    return SpellDict(dict(counts), mapping, records, clusters, meta)


def quality(sd: SpellDict, clean_texts, pert_df=None, mode="N1") -> dict:
    """Coverage, clean modification rate, idempotence, latency and (if given) token recovery on perturbed text."""
    t0 = time.perf_counter()
    res = [sd.normalise(t, mode) for t in clean_texts]
    lat = (time.perf_counter() - t0) / max(len(res), 1) * 1000
    toks = [w for t in clean_texts for w in tokens(t)]
    idem = sum(sd.normalise(r["normalised"], mode)["normalised"] == r["normalised"] for r in res) / max(len(res), 1)
    out = {"mode": mode, "n_texts": len(res), "token_coverage_in_vocab": sum(w in sd.counts for w in toks) / max(len(toks), 1),
           "clean_text_modification_rate": sum(r["n_changes"] > 0 for r in res) / max(len(res), 1),
           "clean_tokens_changed": sum(r["n_changes"] for r in res), "idempotence": idem, "latency_ms_per_text": lat}
    if pert_df is not None:
        d = pert_df[pert_df.status != "unchanged"]
        rec = rec_orig = tot = 0
        for o, p in zip(d.original, d.perturbed):
            n = sd.normalise(p, mode)["normalised"]
            tot += 1
            rec += n == sd.normalise(o, mode)["normalised"]      # N(perturbed) == N(original)
            rec_orig += n == U.p1(o)                             # N(perturbed) == original text exactly
        out.update({"n_perturbed": tot, "recovery_rate_vs_normalised_original": rec / max(tot, 1),
                    "recovery_rate_vs_original": rec_orig / max(tot, 1)})
    # unintended modifications = changes made to clean text (no perturbation present)
    out["unintended_modification_rate"] = out["clean_text_modification_rate"]
    return out
