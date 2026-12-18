"""Dual-script perturbation benchmarks for Model C (protocol section 7) - generators reused read-only.

Banglish: Model A ``phase3.perturb`` (p3-perturb-1.0). Validation variants = Model A's frozen file (verbatim); DEV_SEL variants
generated here with the same generator/seed function and NAT clusters from Model A's FIT-only dictionary (dict_fold4).
Bangla: Model B ``phase2.pert_bn`` (mb2-perturb-1.0). Validation and DEV_SEL variants = Model B's frozen files (verbatim),
including U (canonical Unicode) and FMT (formatting) diagnostics.

Unified long table columns: script, split, condition, group, severity, pair_id, instance_id, status, original, perturbed, edits,
families_applied, n_modified_tokens, target_k, n_eligible_tokens, seed, generator_version, edit_distance, semantic_review, source_file.
"""
from __future__ import annotations

import json
import unicodedata

import numpy as np
import pandas as pd

from ...model_b import unicode_prep as U
from ...phase3 import dictionary as DA
from ...phase3 import perturb as PA
from ...model_b.phase2 import pert_bn as PB
from .. import data as D
from . import cfg as C
from . import declog as L
from .io import csv, read_csv, save_json, sha

A_VAL = C.ROOT / "artifacts/phase3/perturbations/validation_perturbations.csv"
A_DICT_FIT = C.ROOT / "artifacts/phase3/dictionaries/dict_fold4.json"
A_DICT_FULL = C.ROOT / "artifacts/phase3/dictionaries/dict_full_train.json"
B_DIR = C.ROOT / "artifacts/model_b/phase2/perturbations"
COLS = ["script", "split", "condition", "group", "severity", "pair_id", "instance_id", "status", "original", "perturbed", "edits",
        "families_applied", "n_modified_tokens", "target_k", "n_eligible_tokens", "seed", "generator_version", "edit_distance",
        "semantic_review", "source_file"]


def _norm_a(df, split, src):
    out = pd.DataFrame({"script": "banglish", "split": split, "condition": df.condition, "group": df.group, "severity": df.severity,
                        "pair_id": df.pair_id.astype(str), "status": df.status, "original": df.original, "perturbed": df.perturbed,
                        "edits": df.edits, "families_applied": df.families_applied, "n_modified_tokens": df.n_modified_tokens,
                        "target_k": df.target_k, "n_eligible_tokens": df.n_eligible_tokens, "seed": df.seed.astype(str),
                        "generator_version": df.generator_version, "edit_distance": df.char_edit_distance,
                        "semantic_review": "pending_human_review", "source_file": src})
    out["instance_id"] = out.pair_id + "__bl"
    return out[COLS]


def _norm_b(df, split, src):
    g = lambda c, dflt="": df[c] if c in df else dflt  # noqa: E731
    out = pd.DataFrame({"script": "bangla", "split": split, "condition": df.condition, "group": df.group,
                        "severity": g("severity", "NA"), "pair_id": df.pair_id.astype(str), "status": df.status,
                        "original": df.original, "perturbed": df.perturbed, "edits": g("edits"), "families_applied": g("families_applied"),
                        "n_modified_tokens": g("n_modified_tokens", ""), "target_k": g("target_k", ""),
                        "n_eligible_tokens": g("n_eligible_tokens", ""), "seed": g("seed", "").astype(str) if "seed" in df else "",
                        "generator_version": g("generator_version", PB.VERSION), "edit_distance": g("codepoint_distance", ""),
                        "semantic_review": "pending_human_review" if "U-" not in str(df.condition.iloc[0]) else "not_applicable_equivalence",
                        "source_file": src})
    out.loc[out.group.isin(["U"]), "semantic_review"] = "not_applicable_canonical_equivalence"
    out.loc[out.group.isin(["U"]), "severity"] = "NA"
    out.loc[out.group.isin(["FMT"]), "severity"] = "NA"
    out["instance_id"] = out.pair_id + "__bn"
    return out[COLS]


def build() -> dict:
    d = D.load()
    rep = {}
    # ---------------- Banglish validation: Model A frozen file
    a = read_csv(A_VAL)
    vb = d["pairs_val"].set_index("pair_id")
    ok = (a.original.values == vb.loc[a.pair_id, "text_banglish"].astype(str).values)
    rep["banglish_validation"] = {"file": A_VAL.relative_to(C.ROOT).as_posix(), "sha256": sha(A_VAL), "rows": len(a),
                                  "pairs": int(a.pair_id.nunique()), "original_equals_val_text": float(ok.mean()),
                                  "generator_versions": sorted(a.generator_version.unique())}
    assert ok.all()
    # determinism / provenance re-check on 300 rows with the generator + full-train clusters
    pt_full = PA.Perturber(DA.clusters_from(DA.load(A_DICT_FULL)))
    smp = a.sample(300, random_state=C.SEED)
    regen = [pt_full.perturb(o, p, g, s, None if not c.startswith("FAM-") else [c.split("-")[1].rsplit("-", 0)[0]])["perturbed"]
             for o, p, g, s, c in zip(smp.original, smp.pair_id, smp.group, smp.severity, smp.condition)]
    # FAM conditions encode the family between 'FAM-' and '-S2'
    regen = []
    for o, p, g, s, c in zip(smp.original, smp.pair_id, smp.group, smp.severity, smp.condition):
        fams = [c[4:-3]] if c.startswith("FAM-") else None
        regen.append(pt_full.perturb(o, p, g, s, fams)["perturbed"])
    rep["banglish_validation"]["regenerated_identical_share_300"] = float(np.mean(np.array(regen) == smp.perturbed.values))
    # ---------------- Banglish DEV_SEL: same generator, FIT-only NAT clusters (dict_fold4)
    dfit = DA.load(A_DICT_FIT)
    assert dfit["n_rows"] == 5653
    pt_fit = PA.Perturber(DA.clusters_from(dfit))
    ds = d["pairs_dev_sel"]
    a_dev = PA.generate(ds, pt_fit)
    rep["banglish_dev_sel"] = {"rows": len(a_dev), "pairs": int(a_dev.pair_id.nunique()), "nat_dictionary": "dict_fold4.json (FIT, 5,653 pairs)",
                               "nat_dictionary_sha256": sha(A_DICT_FIT)}
    # ---------------- Bangla: Model B frozen files
    bval = read_csv(B_DIR / "validation_perturbations.csv")
    p1v = vb.loc[bval.pair_id, "text_bangla"].astype(str).map(U.p1).values
    okb = np.where(bval.group.isin(["U"]), True, bval.original.values == p1v)
    rep["bangla_validation"] = {"file": "artifacts/model_b/phase2/perturbations/validation_perturbations.csv",
                                "sha256": sha(B_DIR / "validation_perturbations.csv"), "rows": len(bval), "pairs": int(bval.pair_id.nunique()),
                                "original_equals_P1_val_text": float(np.mean(okb)),
                                "rule_freeze": json.loads((B_DIR / "rule_freeze.json").read_text(encoding="utf-8"))}
    bdev = pd.concat([read_csv(B_DIR / f) for f in ("dev_sel_perturbations.csv", "dev_sel_unicode_variants.csv", "dev_sel_fmt_variants.csv")],
                     ignore_index=True)
    rep["bangla_dev_sel"] = {"rows": len(bdev), "pairs": int(bdev.pair_id.nunique()),
                             "files_sha256": {f: sha(B_DIR / f) for f in ("dev_sel_perturbations.csv", "dev_sel_unicode_variants.csv", "dev_sel_fmt_variants.csv")}}
    allp = pd.concat([_norm_a(a, "validation", "model_a:validation_perturbations.csv"),
                      _norm_a(a_dev, "dev_sel", "generated:model_a_generator+dict_fold4"),
                      pd.concat([_norm_b(g, "validation", "model_b:validation_perturbations.csv") for _, g in bval.groupby("condition")]),
                      pd.concat([_norm_b(g, "dev_sel", "model_b:dev_sel_*.csv") for _, g in bdev.groupby("condition")])],
                     ignore_index=True)
    # canonical-equivalence flag for U rows
    u = allp.group == "U"
    allp.loc[u, "canonically_equivalent"] = [unicodedata.normalize("NFD", x) == unicodedata.normalize("NFD", y)
                                             for x, y in zip(allp.original[u], allp.perturbed[u])]
    allp["changed"] = allp.status != "unchanged"
    allp["text_differs"] = allp.original != allp.perturbed
    # sanity: unchanged rows never differ for spelling groups (U rows may differ in code points by design)
    sp = allp.group.isin(["NAT", "SYN", "TYP"])
    rep["unchanged_but_text_differs"] = int(((~allp.changed) & allp.text_differs & sp).sum())
    path = C.PERTURBATIONS / "perturbations_all.csv"
    csv(allp, path, encoding="utf-8-sig")
    cov = (allp.groupby(["split", "script", "condition"]).agg(n=("pair_id", "size"), n_changed=("changed", "sum"),
                                                              mean_modified=("n_modified_tokens", lambda x: pd.to_numeric(x, errors="coerce").mean()))
           .reset_index())
    cov["share_changed"] = cov.n_changed / cov.n
    st = allp.groupby(["split", "script", "condition", "status"]).size().unstack(fill_value=0).reset_index()
    cov = cov.merge(st, on=["split", "script", "condition"])
    csv(cov, C.PERTURBATIONS / "coverage.csv")
    rep["perturbations_all_sha256"] = sha(path)
    rep["n_rows"] = len(allp)
    save_json(rep, C.PERTURBATIONS / "benchmark_provenance.json")
    L.decision("MC2-DEC-PERT", "perturbation benchmarks assembled (Model A/B frozen validation files verbatim; DEV_SEL Banglish "
                               "generated with FIT-only NAT dictionary)", sha256=rep["perturbations_all_sha256"])
    return rep


def load(split=None, script=None) -> pd.DataFrame:
    p = read_csv(C.PERTURBATIONS / "perturbations_all.csv", encoding="utf-8-sig")
    p["changed"] = p.changed.astype(str) == "True"
    if split:
        p = p[p.split == split]
    if script:
        p = p[p.script == script]
    return p.reset_index(drop=True)


def stage_perturbations():
    C.ensure_dirs()
    rep = build()
    cov = read_csv(C.PERTURBATIONS / "coverage.csv")
    return {"provenance": {k: v for k, v in rep.items() if k not in ("bangla_validation",)},
            "coverage_validation_S2": cov[(cov.split == "validation") & cov.condition.str.contains("S2") & ~cov.condition.str.startswith("FAM")]
            [["script", "condition", "n", "n_changed", "share_changed"]].round(3).to_dict("records")}
