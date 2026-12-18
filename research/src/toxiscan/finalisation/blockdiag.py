"""Correction of the Model C Prompt 2 C3aug source-block diagnostic (Finalisation Prompt 1, section 4).

Finding [Verified, code]: model_c/phase2/diag.py::stage_block_cv_aug augmented each block-fitting region with spelling variants
drawn from the FULL-training dictionaries (NZ.banglish_dict("full") = Model A dict_full_train.json; NZ.make("full").b = Model B
SpellDict over all 7,092 training pairs). Those dictionaries were fitted on text that includes the held-out region, so spelling
mappings learnt from the evaluation region could appear in the fitting data (no labels involved, but vocabulary/spelling leak).

Correction: identical regions (phase2.diagnostics.REGIONS), identical group purge (fit_mask), identical C3 recipe and fixed
hyper-parameters (dev.c3_spec), identical augmentation function and salt (dev.augment, 'mc2-aug'), identical scoring
(uncalibrated log-odds >= 0) and metric function (classical.script_f1); ONLY the dictionaries change: per region, Model A's
dictionary builder and Model B's SpellDict builder are fitted on that region's permitted fitting pairs only. The vectorisers are
fitted inside fit_scorer on fitting + augmented fitting instances only. The original Prompt 2 artifacts are not modified.
The group-random control (oof__modelC_union_lr_aug.npz) already used fold-specific dictionaries (build_aug.py) and the same
scoring, so it is reused unchanged.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import cfg as F

ORIG_JSON = F.C_P2 / "diagnostics/block_vs_random_C3aug.json"
ORIG_CSV = F.C_P2 / "diagnostics/block_vs_random_C3aug.csv"


def _region_dicts(pairs_fit: pd.DataFrame):
    from ..model_c.phase2 import norm as NZ
    from ..phase3 import dictionary as DA
    a = DA.build(pairs_fit)
    return a, NZ.bangla_dict(pairs_fit)


def _mapping_diff(full: dict, reg: dict) -> dict:
    fk, rk = set(full.items()), set(reg.items())
    return {"n_full": len(full), "n_region": len(reg), "n_full_not_in_region": len(fk - rk), "n_region_not_in_full": len(rk - fk),
            "n_shared": len(fk & rk)}


def stage_dictionary_audit() -> dict:
    """Evidence only (no model fitting): which dictionaries the original used and how region dictionaries differ."""
    import inspect

    from ..model_c import data as D
    from ..model_c.phase2 import diag as DG
    from ..model_c.phase2 import norm as NZ
    from ..phase2 import diagnostics as dgA
    F.ensure_dirs()
    src = inspect.getsource(DG.stage_block_cv_aug)
    d = D.load()
    tr, pt = d["train"], d["pairs_train"]
    reg, purge = dgA.block_folds(tr)
    a_full, b_full = NZ.banglish_dict("full"), NZ.make("full", "N1", d).b
    rows = []
    for region in dgA.REGIONS:
        fm, tm = dgA.fit_mask(tr, reg, region)
        fit_pairs = pt[pt.pair_id.isin(set(tr[fm].pair_id))]
        held_pairs = pt[pt.pair_id.isin(set(tr[tm].pair_id))]
        a_r, b_r = _region_dicts(fit_pairs)
        ra, rb = _mapping_diff(a_full["mapping"], a_r["mapping"]), _mapping_diff(b_full.mapping, b_r.mapping)
        # mappings whose variant/canonical token occurs ONLY in held-out-region text (direct held-out vocabulary leak)
        from ..phase3.dictionary import latin_tokens
        held_tok = {t for x in held_pairs.text_banglish for t in latin_tokens(x)}
        fit_tok = {t for x in fit_pairs.text_banglish for t in latin_tokens(x)}
        only_held = held_tok - fit_tok
        leak_a = sum(1 for v, c in a_full["mapping"].items() if v in only_held or c in only_held)
        from ..model_b.phase2.spelldict import tokens as btok
        hb = {w for x in held_pairs.text_bangla for w in btok(x)}
        fb = {w for x in fit_pairs.text_bangla for w in btok(x)}
        only_hb = hb - fb
        leak_b = sum(1 for v, c in b_full.mapping.items() if v in only_hb or c in only_hb)
        rows.append({"region": region, "n_fit_pairs": len(fit_pairs), "n_heldout_pairs": len(held_pairs),
                     "fit_pairs_disjoint_from_heldout": not (set(fit_pairs.pair_id) & set(held_pairs.pair_id)),
                     "fit_groups_disjoint_from_heldout": not (set(fit_pairs.group_id) & set(held_pairs.group_id)),
                     **{f"banglish_{k}": v for k, v in ra.items()}, **{f"bangla_{k}": v for k, v in rb.items()},
                     "banglish_full_mappings_using_heldout_only_tokens": leak_a,
                     "bangla_full_mappings_using_heldout_only_tokens": leak_b})
    t = pd.DataFrame(rows)
    t.to_csv(F.DIAG / "block_dictionary_audit.csv", index=False)
    rep = {"original_code_uses_full_dictionaries": ('NZ.banglish_dict("full")' in src) and ('NZ.make("full"' in src),
           "original_docstring_assumption": "[Assumption] augmentation dictionaries are the full-training ones" in src,
           "original_source_file": "src/toxiscan/model_c/phase2/diag.py::stage_block_cv_aug",
           "full_dictionaries": {"banglish": "artifacts/phase3/dictionaries/dict_full_train.json (all 7,092 training pairs)",
                                 "bangla": "Model B SpellDict rebuilt on all 7,092 training pairs (== model_b/phase2/dictionaries/full_dictionary.json)"},
           "purge_table": purge.to_dict("records"), "per_region": rows,
           "verdict": "CONTAMINATED: the held-out region's text contributed to the spelling dictionaries used to augment the "
                      "fitting region (vocabulary/spelling information only; labels never used)"}
    (F.DIAG / "block_dictionary_audit.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return rep


def stage_corrected() -> dict:
    from ..model_c import data as D
    from ..model_c.classical import script_f1
    from ..model_c.phase2 import norm as NZ
    from ..model_c.phase2.dev import augment, c3_spec, fit_scorer
    from ..phase2 import diagnostics as dgA
    from ..phase3 import dictionary as DA
    F.ensure_dirs()
    out_json = F.DIAG / "block_vs_random_C3aug_corrected.json"
    if out_json.exists():
        raise SystemExit("REFUSED: corrected diagnostic already computed (single run)")
    t0 = time.time()
    d = D.load()
    tr, pt = d["train"], d["pairs_train"]
    spec = c3_spec()
    reg, _ = dgA.block_folds(tr)
    a_full_cl, b_full = DA.clusters_from(NZ.banglish_dict("full")), NZ.make("full", "N1", d).b
    n = len(tr)
    sb, sm = np.zeros(n), np.zeros((n, 9))
    audit = []
    for region in dgA.REGIONS:
        t1 = time.time()
        fm, tm = dgA.fit_mask(tr, reg, region)
        fit, held = tr[fm], tr[tm]
        fit_pairs = pt[pt.pair_id.isin(set(fit.pair_id))]
        assert set(fit_pairs.partition) == {"train"} and len(fit_pairs) * 2 == len(fit)
        a_r, b_r = _region_dicts(fit_pairs)
        aug = augment(fit, DA.clusters_from(a_r), b_r)
        aug_orig = augment(fit, a_full_cl, b_full)            # what the original diagnostic used (for the change count only)
        assert not (set(aug.pair_id) & set(held.pair_id)) and not (set(aug.group_id) & set(held.group_id))
        assert set(aug.pair_id) <= set(fit.pair_id)
        m_o = aug_orig.set_index("instance_id").text
        m_n = aug.set_index("instance_id").text
        common = m_o.index.intersection(m_n.index)
        sc = fit_scorer(pd.concat([fit, aug[fit.columns]], ignore_index=True), spec=spec)   # vectorisers fitted here only
        b, m, _ = sc.logits(held.text.tolist())
        sb[tm], sm[tm] = b, m
        audit.append({"region": region, "n_fit_instances": int(fm.sum()), "n_heldout_instances": int(tm.sum()),
                      "n_aug_corrected": len(aug), "n_aug_original": len(aug_orig),
                      "aug_by_script_corrected": aug.script.value_counts().to_dict(),
                      "aug_by_script_original": aug_orig.script.value_counts().to_dict(),
                      "aug_instances_only_in_original": int(len(m_o.index.difference(m_n.index))),
                      "aug_instances_only_in_corrected": int(len(m_n.index.difference(m_o.index))),
                      "aug_instances_with_different_text": int((m_o[common] != m_n[common]).sum()),
                      "aug_text_equal_heldout_text": int(len(set(aug.text) & set(held.text))),
                      "banglish_region_mappings": len(a_r["mapping"]), "bangla_region_mappings": len(b_r.mapping),
                      "seconds": round(time.time() - t1, 1)})
    np.savez(F.DIAG / "block_heldout_corrected_scores.npz", instance_id=np.asarray(tr.instance_id.values, dtype="U"),
             binary=sb, multilabel=sm)
    z = np.load(F.C_P2 / "predictions/oof__modelC_union_lr_aug.npz", allow_pickle=False)
    assert list(z["instance_id"]) == list(tr.instance_id)
    rows = []
    for scheme, (b, m) in (("block_heldout_corrected", (sb, sm)), ("group_random_cv", (z["binary"], z["multilabel"]))):
        for region in ["ALL (pooled)", *dgA.REGIONS]:
            mk = np.ones(n, bool) if region == "ALL (pooled)" else reg == region
            rb = script_f1(tr[F.BINARY].values[mk], (b[mk] >= 0).astype(int), tr.script.values[mk], "binary")
            rm = script_f1(tr[F.LABELS].values[mk], (m[mk] >= 0).astype(int), tr.script.values[mk], "multilabel")
            rows.append({"model": "modelC_union_lr_aug", "scheme": scheme, "region": region, "n_instances": int(mk.sum()),
                         **{f"binary_{k}": v for k, v in rb.items()}, **{f"ml_{k}": v for k, v in rm.items()}})
    t = pd.DataFrame(rows)
    orig = pd.read_csv(ORIG_CSV)
    orig = orig[orig.scheme == "block_heldout"].copy()
    orig["scheme"] = [("block_heldout_original_contaminated" if m == "modelC_union_lr_aug" else "block_heldout_prompt1_no_dictionaries")
                      for m in orig.model]
    both = pd.concat([orig[[c for c in t.columns if c in orig.columns]], t], ignore_index=True)
    both.to_csv(F.DIAG / "block_vs_random_C3aug_corrected.csv", index=False)
    pooled = both[both.region == "ALL (pooled)"].set_index(["model", "scheme"])
    g = lambda mdl, sch, col: float(pooled.loc[(mdl, sch), col])  # noqa: E731
    M = "modelC_union_lr_aug"
    summ = {}
    for col in ("ml_balanced", "ml_banglish", "ml_bangla", "ml_worst", "binary_balanced", "binary_banglish", "binary_bangla"):
        rnd, cor, org = g(M, "group_random_cv", col), g(M, "block_heldout_corrected", col), g(M, "block_heldout_original_contaminated", col)
        summ[col] = {"group_random": rnd, "block_corrected": cor, "block_original": org, "gap_corrected": rnd - cor,
                     "gap_original": rnd - org, "corrected_minus_original_block": cor - org}
    p1 = json.loads(ORIG_JSON.read_text())["pooled"]
    p1_rec = {r["scheme"]: r for r in p1 if r["model"].startswith("modelC_union_lr (Prompt 1")}
    rep = {"seconds": round(time.time() - t0, 1), "audit": audit, "summary_pooled": summ,
           "prompt1_C3_no_augmentation_reference": {"block_heldout_ml_balanced": p1_rec["block_heldout"]["ml_balanced"],
                                                     "group_random_ml_balanced": p1_rec["group_random_cv"]["ml_balanced"],
                                                     "gap": p1_rec["group_random_cv"]["ml_balanced"] - p1_rec["block_heldout"]["ml_balanced"],
                                                     "note": "no dictionaries involved; valid as computed in Prompt 1"},
           "scoring": "uncalibrated log-odds >= 0 (identical to the original diagnostic and the group-random control)",
           "control_reused": "artifacts/model_c/phase2/predictions/oof__modelC_union_lr_aug.npz (fold-specific dictionaries)",
           "deployment_bundle_untouched": True}
    out_json.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return rep
