"""Script-aware spelling normaliser for the unified Model C classifier (protocol section 9).

One deterministic preprocessing step, never routing: Latin-letter tokens are handled by Model A's verified Banglish
normaliser (``phase3.normalise.Normaliser``, exact N1 / bounded fuzzy N2) and Bengali-script tokens by Model B's verified
``SpellDict`` (N1 / N2). Each component only ever edits tokens of its own script (Model A: ASCII [A-Za-z]+ tokens outside
URL/mention spans; Model B: Bengali-block tokens), so a mixed comment gets span-level handling. Protected tokens (negation,
identity/religious/political, English stop/guard words, digits, URLs, emoji, punctuation) are never changed.

Dictionaries are TRAINING-ONLY: development = FIT (Model A dict_fold4, Model B dictionary rebuilt on FIT pairs and checked against
Model B's saved FIT dictionary); validation/export = full training partition; OOF = fold-specific.
Output text is in P1 form (NFC + invisible-format removal), which is exactly the unified classifier's own preprocessing.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from ...model_b import unicode_prep as U
from ...model_b.phase2 import spelldict as SB
from ...phase3 import dictionary as DA
from ...phase3 import normalise as NA
from .. import data as D
from . import cfg as C
from .io import csv, save_json, sha

VERSION = "mc2-scriptnorm-1.0"
A_DIR = C.ROOT / "artifacts/phase3/dictionaries"
B_DIR = C.ROOT / "artifacts/model_b/phase2/dictionaries"


def banglish_dict(kind: str) -> dict:
    return DA.load(A_DIR / {"fit": "dict_fold4.json", "full": "dict_full_train.json"}.get(kind, f"dict_fold{kind}.json"))


def bangla_dict(pairs: pd.DataFrame) -> SB.SpellDict:
    """Model B's builder on the given TRAINING pairs (Bangla text + Banglish alignment evidence; labels never used)."""
    assert set(pairs.partition) == {"train"}
    return SB.build(pairs.text_bangla.astype(str).tolist(), pairs.text_banglish.astype(str).tolist())


class ScriptAwareNormaliser:
    def __init__(self, a_dict: dict, b_sd, mode: str = "N1"):
        if mode not in ("N0", "N1", "N2"):
            raise ValueError(mode)
        self.mode = mode
        self.a = NA.Normaliser(a_dict, mode if mode != "N0" else "N1")
        self.b = b_sd
        self.version = f"{VERSION}/{mode}/A:{a_dict['version']}({len(a_dict['mapping'])} maps)/B:{b_sd.meta['version']}({len(b_sd.mapping)} maps)"

    def normalise(self, text: str) -> dict:
        if not isinstance(text, str):
            raise TypeError("input must be a string")
        p1 = U.p1(text)
        if self.mode == "N0":
            return {"original": text, "normalised": p1, "changes": [], "n_changes": 0, "version": self.version}
        ra = self.a.normalise(p1)
        rb = self.b.normalise(ra["normalised"], self.mode)
        ch = [{"script": "banglish", "from": c["from"], "to": c["to"], "evidence": c["evidence"]} for c in ra["changes"]]
        ch += [{"script": "bangla", "from": c["from"], "to": c["to"], "evidence": c["step"]} for c in rb["changes"]]
        return {"original": text, "normalised": rb["normalised"], "changes": ch, "n_changes": len(ch), "version": self.version}

    def __call__(self, text: str) -> str:
        return self.normalise(text)["normalised"]

    def many(self, texts) -> list[str]:
        return [self(t) for t in texts]


def make(kind: str, mode: str = "N1", d=None) -> ScriptAwareNormaliser:
    d = d or D.load()
    pairs = {"fit": d["pairs_fit"], "full": d["pairs_train"]}[kind]
    return ScriptAwareNormaliser(banglish_dict(kind), bangla_dict(pairs), mode)


def make_fold(k: int, d, mode="N1") -> ScriptAwareNormaliser:
    tr = d["pairs_train"]
    return ScriptAwareNormaliser(banglish_dict(str(k)), bangla_dict(tr[tr.fold != k]), mode)


def quality(nz: ScriptAwareNormaliser, clean: pd.DataFrame, pert: pd.DataFrame) -> list[dict]:
    """Coverage, modification rate, idempotence, latency, generator- vs dictionary-matched recovery (per script)."""
    rows = []
    for s in C.SCRIPTS:
        cl = clean[clean.script == s]
        t0 = time.perf_counter()
        res = [nz.normalise(t) for t in cl.text]
        ms = 1000 * (time.perf_counter() - t0) / max(len(res), 1)
        idem = np.mean([nz(r["normalised"]) == r["normalised"] for r in res])
        own = [c for r in res for c in r["changes"] if c["script"] == s]
        other = [c for r in res for c in r["changes"] if c["script"] != s]
        r = {"script": s, "mode": nz.mode, "n_texts": len(res), "share_texts_modified": float(np.mean([r["n_changes"] > 0 for r in res])),
             "changes_per_text": len(own) / max(len(res), 1), "changes_in_other_script_tokens": len(other),
             "idempotent_share": float(idem), "ms_per_text": ms, "n_distinct_mappings_used": len({(c["from"], c["to"]) for c in own})}
        ps = pert[(pert.script == s) & pert.changed]
        for cond in ("NAT-S2", "SYN-S2", "TYP-S2"):
            g = ps[ps.condition == cond]
            if len(g) == 0:
                continue
            npert = [nz(t) for t in g.perturbed]
            norig = [nz(t) for t in g.original]
            p1o = [U.p1(t) for t in g.original]
            r[f"{cond}_n"] = len(g)
            r[f"{cond}_exact_restore_share"] = float(np.mean([a == b for a, b in zip(npert, p1o)]))
            r[f"{cond}_N(pert)==N(orig)_share"] = float(np.mean([a == b for a, b in zip(npert, norig)]))
            r[f"{cond}_text_changed_by_normaliser_share"] = float(np.mean([a != U.p1(b) for a, b in zip(npert, g.perturbed)]))
        rows.append(r)
    return rows


def stage_normaliser_quality():
    from .pert import load as load_pert
    C.ensure_dirs()
    d = D.load()
    out, summary = [], {}
    saved_b = json.loads((B_DIR / "fit_dictionary.json").read_text(encoding="utf-8"))
    saved_bf = json.loads((B_DIR / "full_dictionary.json").read_text(encoding="utf-8"))
    for kind, saved in (("fit", saved_b), ("full", saved_bf)):
        nz = make(kind, "N1", d)
        summary[f"bangla_{kind}_rebuilt_equals_model_b_saved"] = nz.b.mapping == saved["mapping"]
        summary[f"banglish_{kind}_n_mappings"] = len(nz.a.map)
        summary[f"bangla_{kind}_n_mappings"] = len(nz.b.mapping)
        save_json({"version": VERSION, "banglish_dictionary": (A_DIR / ("dict_fold4.json" if kind == "fit" else "dict_full_train.json")).name,
                   "banglish_dictionary_sha256": sha(A_DIR / ("dict_fold4.json" if kind == "fit" else "dict_full_train.json")),
                   "bangla_mapping": nz.b.mapping, "bangla_clusters": nz.b.clusters, "bangla_meta": nz.b.meta},
                  C.DICTIONARIES / f"scriptnorm_{kind}.json")
    pert = load_pert("dev_sel")
    fit_n1, fit_n2 = make("fit", "N1", d), make("fit", "N2", d)
    for nz in (fit_n1, fit_n2):
        out += [{"dictionary": "fit", "evaluated_on": "DEV_SEL", **r} for r in quality(nz, d["dev_sel"], pert)]
    q = pd.DataFrame(out)
    csv(q, C.DICTIONARIES / "normaliser_quality_dev_sel.csv")
    # mixed-input span check and protected-token check on synthetic strings
    probe = ["tumi khub kharap bhalo na 😡 তুমি খুব খারাপ", "amr kotha shono না", "https://x.com/abc vlo 123"]
    summary["mixed_probe"] = [fit_n1.normalise(t) for t in probe]
    summary["version"] = fit_n1.version
    save_json(summary, C.DICTIONARIES / "normaliser_summary.json")
    return {"summary": {k: v for k, v in summary.items() if k != "mixed_probe"}, "quality": q.round(4).to_dict("records")}
