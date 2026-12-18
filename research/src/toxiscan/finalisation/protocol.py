"""Coordinated evaluation protocol, candidate inventory, comparison plan and external-overlap plan (section 9-12).
Reads only frozen configs, ledger metadata and file BYTES (hashes). Previous protocols are not modified."""
from __future__ import annotations

import json
import time

from . import cfg as F
from .audit import sha

R = F.ROOT
A_PREDS = ["B4cal", "B3o", "B2a", "B3_matched", "XLMR", "B3n", "B3aug", "ENS"]


def _files(d):
    return {p.relative_to(R).as_posix(): sha(p) for p in sorted((R / d).rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def _write(obj, name):
    p = F.CONFIGS / name
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    return sha(p)


def candidate_inventory() -> dict:
    from .evaluator.scoring import MODEL_B, MODEL_C
    fb = json.loads(F.B_FROZEN.read_text(encoding="utf-8"))
    fc = json.loads(F.C_FROZEN.read_text(encoding="utf-8"))
    bplan = json.loads((F.B_P2 / "configs/final_evaluation_plan.json").read_text(encoding="utf-8"))
    cplan = json.loads((F.C_P2 / "configs/final_evaluation_plan.json").read_text(encoding="utf-8"))
    assert list(MODEL_B) == bplan["scored_models"], "Model B scored inventory differs from its frozen plan"
    assert list(MODEL_C) == cplan["scored_models"], "Model C scored inventory differs from its frozen plan"
    pinned = {}
    from ..model_b.phase2 import valstages as VS
    for n in MODEL_B:
        d = VS.CAND_DIRS[n]
        pinned.update(_files(d.relative_to(R)))
        cfg = json.loads((d / "model_config.json").read_text(encoding="utf-8"))
        if "source_bundle" in cfg:
            pinned.update(_files(cfg["source_bundle"]))
    for n, rel in MODEL_C.items():
        pinned.update(_files(rel))
        wr = R / rel / "WEIGHTS_REFERENCE.json"
        if wr.exists():
            w = json.loads(wr.read_text(encoding="utf-8"))["weights"]
            pinned[w] = sha(R / w)
    led = [json.loads(l) for l in F.A_LEDGER.read_text(encoding="utf-8").splitlines() if l.strip()]
    a_out = next(e for e in led if e["event"] == "test_access_completed")["output_sha256"]
    saved = {m: {"base": f"artifacts/phase3/final_test/predictions/{m}__base.npz",
                 "bench": f"artifacts/phase3/final_test/predictions/{m}__bench.npz"} for m in A_PREDS}
    for m in saved.values():
        for p in m.values():
            assert p in a_out, p
            pinned[p] = a_out[p]                                    # hash from Model A's own ledger (opaque)
    for p in ("artifacts/phase3/final_test/test_perturbations.csv", "artifacts/phase3/external/results/external_overlap_and_exclusions.csv",
              "artifacts/phase3/external/results/external_binary_results.csv"):
        pinned[p] = a_out[p]
    for p in ("artifacts/phase2/models/classical_B4cal/thresholds.json", "artifacts/data/paired_dataset_clean.csv",
              "artifacts/model_b/phase2/dictionaries/full_dictionary.json", "artifacts/phase3/dictionaries/dict_full_train.json",
              "artifacts/model_c/phase2/dictionaries/scriptnorm_full.json",
              "artifacts/model_b/phase2/predictions/external_boc_predictions.joblib", "artifacts/model_b/phase2/external/overlap_boc.csv",
              "artifacts/model_c/phase2/external/external_predictions.npz", "artifacts/model_b/phase2/external/bangla_online_comments/raw/bangla_online_comments_dataset.xlsx"):
        pinned[p] = sha(R / p)
    for p in (R / "artifacts/phase3/external/raw").rglob("*"):
        if p.is_file():
            pinned[p.relative_to(R).as_posix()] = sha(p)
    return {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "primary": {"model_a": "B4cal", "model_b": "R9c", "model_c": "C3aug"},
        "roles": {
            "B4cal": "Model A selected (Banglish); SAVED held-out predictions reused, never rescored",
            "R9c": fb["candidates"]["R9c"]["role"], "B2b_aug": fb["candidates"]["B2b_aug"]["role"], "F5c": fb["candidates"]["F5c"]["role"],
            "C3aug": fc["candidates"]["C3aug"]["role"], "C4": fc["candidates"]["C4"]["role"], "R9": fc["candidates"]["R9"]["role"],
            **{m: "Model A predeclared candidate - SAVED predictions only; descriptive reference (its held-out results are already known)"
               for m in A_PREDS if m != "B4cal"}},
        "score": {"model_b": list(MODEL_B), "model_c": list(MODEL_C)},
        "not_scored_frozen_references": {k: v["role"] + " (frozen but NOT in Model B's scored_models)" for k, v in fb["candidates"].items()
                                         if k not in MODEL_B},
        "model_a": {"primary": "B4cal", "thresholds": "artifacts/phase2/models/classical_B4cal/thresholds.json", "saved_predictions": saved,
                    "rule": "decisions = p >= binary_threshold; category = P >= multilabel_thresholds (frozen B4cal bundle)"},
        "perturbations": {"banglish_saved": "artifacts/phase3/final_test/test_perturbations.csv",
                          "bangla_generator": "model_b/phase2/pert_bn.py (mb2-perturb-1.0) + unicode_variants + fmt_variant",
                          "bangla_dictionary_reference": "artifacts/model_b/phase2/dictionaries/full_dictionary.json"},
        "data": {"paired_dataset": "artifacts/data/paired_dataset_clean.csv", "n_test_pairs": F.EXPECTED["test"],
                 "n_test_instances_model_c": 2 * F.EXPECTED["test"]},
        "label_order": F.LABELS, "binary_label": "is_toxic = 1 if any of the nine labels is 1",
        "model_b_frozen_candidates_sha256": sha(F.B_FROZEN), "model_c_frozen_config_sha256": sha(F.C_FROZEN),
        "model_a_frozen_candidates_sha256": sha(F.A_CONFIGS / "frozen_candidates.json"),
        "model_a_test_ledger_sha256": sha(F.A_LEDGER), "split_manifest_sha256": sha(F.SPLIT_MANIFEST),
        "split_fingerprint": F.SPLIT_FINGERPRINT, "pinned_files": pinned,
        "exports": {"modelA_v1": "artifacts/phase3/export/modelA_v1", "modelB_v1": "artifacts/model_b/phase2/export/modelB_v1",
                    "modelC_v1": "artifacts/model_c/phase2/export/modelC_v1"}}


PRIMARY = [
    {"id": "P1", "type": "clean_diff", "metric": "ml_macro_f1", "script": "banglish", "a": "C3aug", "b": "SPEC",
     "description": "Model C (C3aug) minus Model A (B4cal): clean Banglish ML macro-F1"},
    {"id": "P2", "type": "clean_diff", "metric": "ml_macro_f1", "script": "bangla", "a": "C3aug", "b": "SPEC",
     "description": "Model C (C3aug) minus Model B (R9c): clean Bangla ML macro-F1"},
    {"id": "P3", "type": "balanced_clean_diff", "metric": "ml_macro_f1", "a": "C3aug", "b": "SPEC",
     "description": "Model C minus A+B specialist reference: balanced clean ML macro-F1"},
    {"id": "P4", "type": "degradation_diff", "metric": "ml_macro_f1", "script": "banglish", "condition": "SYN-S2", "a": "C3aug", "b": "SPEC",
     "description": "SYN-S2 Banglish ML-F1 degradation: Model C minus Model A (positive = Model C degrades more)"},
    {"id": "P5", "type": "degradation_diff", "metric": "ml_macro_f1", "script": "bangla", "condition": "SYN-S2", "a": "C3aug", "b": "SPEC",
     "description": "SYN-S2 Bangla ML-F1 degradation: Model C minus Model B (positive = Model C degrades more)"},
    {"id": "P6", "type": "rbal_diff", "metric": "ml_macro_f1", "conditions": ["SYN-S2", "TYP-S2"], "a": "C3aug", "b": "SPEC",
     "description": "Balanced S2 robustness R_bal (mean perturbed ML F1 over {Banglish, Bangla} x {SYN-S2, TYP-S2}): Model C minus A+B"}]
SECONDARY = [
    {"id": "S1", "type": "clean_diff", "metric": "binary_macro_f1", "script": "banglish", "a": "C3aug", "b": "SPEC",
     "description": "binary macro-F1, Banglish: C3aug minus B4cal"},
    {"id": "S2", "type": "clean_diff", "metric": "binary_macro_f1", "script": "bangla", "a": "C3aug", "b": "SPEC",
     "description": "binary macro-F1, Bangla: C3aug minus R9c"},
    {"id": "S3", "type": "balanced_clean_diff", "metric": "binary_macro_f1", "a": "C3aug", "b": "SPEC",
     "description": "balanced binary macro-F1: C3aug minus A+B"},
    {"id": "S4", "type": "degradation_diff", "metric": "ml_macro_f1", "script": "banglish", "condition": "TYP-S2", "a": "C3aug", "b": "SPEC",
     "description": "TYP-S2 Banglish ML degradation: C3aug minus B4cal"},
    {"id": "S5", "type": "degradation_diff", "metric": "ml_macro_f1", "script": "bangla", "condition": "TYP-S2", "a": "C3aug", "b": "SPEC",
     "description": "TYP-S2 Bangla ML degradation: C3aug minus R9c"},
    {"id": "S6", "type": "worst_clean_diff", "metric": "ml_macro_f1", "a": "C3aug", "b": "SPEC",
     "description": "worst-script clean ML macro-F1: C3aug minus A+B"}]
DESCRIPTIVE = [
    {"id": "D1", "type": "balanced_clean_diff", "metric": "ml_macro_f1", "a": "C4", "b": "C3aug", "description": "C4 minus C3aug (Model C alternative)"},
    {"id": "D2", "type": "balanced_clean_diff", "metric": "ml_macro_f1", "a": "R9", "b": "C3aug", "description": "R9 minus C3aug (Model C alternative)"},
    {"id": "D3", "type": "balanced_clean_diff", "metric": "ml_macro_f1", "a": "R9", "b": "SPEC", "description": "R9 minus A+B"},
    {"id": "D4", "type": "clean_diff", "metric": "ml_macro_f1", "script": "bangla", "a": "B2b_aug", "b": "R9c", "description": "B2b_aug minus R9c (Model B fallback)"},
    {"id": "D5", "type": "clean_diff", "metric": "ml_macro_f1", "script": "bangla", "a": "F5c", "b": "R9c", "description": "F5c minus R9c (Model B neural fallback)"},
    {"id": "D6", "type": "rbal_diff", "metric": "ml_macro_f1", "conditions": ["SYN-S2", "TYP-S2"], "a": "R9", "b": "C3aug", "description": "R9 minus C3aug R_bal"}]


def comparison_plan() -> dict:
    return {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "n_boot": 2000, "seed": 42,
            "resampling_unit": "held-out leakage group (group_id); both script instances and every perturbed variant of a pair move together",
            "sensitivity_unit": "contiguous source-row blocks (source_row // block_rows)", "block_rows": 500,
            "interval": "2.5 / 97.5 percentile", "p_value": "two-sided bootstrap: min(1, 2*min(P(d<=0), P(d>=0)))",
            "multiplicity": "Holm within the primary family (6) and separately within the secondary family (6); descriptive "
                            "comparisons carry intervals only (no p-values); the original Model A / B / C families are preserved "
                            "and NOT pooled with these",
            "cohorts": {"clean": "all 1,534 held-out pairs (one instance per script)",
                        "degradation": "pairs whose perturbation status for that script and condition is not 'unchanged' in the SHARED "
                                       "perturbation set (Banglish: Model A's saved set; Bangla: the single generated set); clean and "
                                       "perturbed F1 on the same pairs",
                        "R_bal": "each of the four cells uses its own changed-pair cohort"},
            "missing_data": "no imputation: a candidate missing any prediction row aborts the run (recorded as evaluation_failed); "
                            "cells with < 30 changed pairs are reported as insufficient support and excluded from interpretation",
            "SPEC": "A+B specialist reference = Model A B4cal (saved predictions) on Banglish + Model B R9c on Bangla; an analytical "
                    "combination of predictions on their own scripts, NOT an implemented router",
            "primary_family": PRIMARY, "secondary_family": SECONDARY, "descriptive_comparisons": DESCRIPTIVE,
            "disclosures": ["specified AFTER Model A's held-out evaluation (2026-12-04): not fully prospective with respect to all Model A "
                            "test evidence; the comparisons mirror the Model C Prompt 2 frozen plan (A vs C, B vs C, A+B vs C, robustness) "
                            "and were not chosen from Model A's test outcomes (none were read for this plan)",
                            "bootstrap intervals cover evaluation-sample variation only, not training-seed variance",
                            "non-significance does not establish equivalence"]}


def external_plan() -> dict:
    return {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "principles": ["external results never influence selection, thresholds, calibration or normalisers",
                       "binary evaluation only (category schemes differ); frozen thresholds",
                       "re-aggregation of SAVED predictions is distinguished from NEW scoring in every output row",
                       "Model A is never rescored on the internal held-out partition"],
        "overlap_checks": {"exact": "identical text", "normalised": "NFKC, lower-case, mentions/URLs/non-letters removed (norm_key)",
                           "near_duplicate": "character 3-5 gram TF-IDF cosine >= 0.90 (Model A / Model B procedure)",
                           "internal": "duplicates or empty rows inside the external set",
                           "references": "ToxiScan development text (train + validation, both scripts) AND the held-out test text of the "
                                         "matching script (computed inside the authorised run)",
                           "cross_script": "BOC (Bangla script) is also checked against held-out Bangla text; TB-OLID / Mendeley "
                                           "(romanised) against held-out Banglish text (Model A's saved flags)"},
        "datasets": {
            "tb_olid": {"script": "banglish", "status": "ELIGIBLE (independent; AGPL-3.0)", "dev_overlap": 0,
                        "treatment": "reuse Model A's saved exclusion flags (dev + held-out + internal); re-aggregate Model C's saved row-level "
                                     "predictions on exactly that cohort; Model A has aggregate results only -> unpaired comparison"},
            "boc": {"script": "bangla", "status": "ELIGIBLE (dev overlap 0.78% < 1%)",
                    "treatment": "compute held-out overlap now; exclude dev + held-out overlaps; re-aggregate Model B and Model C saved "
                                 "predictions on the common cohort; paired row bootstrap C3aug - R9c (exploratory)"}},
        "exploratory_datasets": {"mendeley_58sff5bdxd": {
            "source_name": "mendeley_58sff5bdxd", "doi": "10.17632/58sff5bdxd.1", "script": "banglish",
            "status": "EXPLORATORY ONLY - shared origin with the ToxiScan corpus (277 exact / 435 near development overlaps)",
            "treatment": "Model C candidates scored NEW on Model A's post-exclusion set (dev + held-out + internal exclusions); reported "
                         "separately, never pooled, never described as independent"}},
        "excluded_datasets": {"karim_v2": "EXCLUDED: 2.2% development overlap already exceeds Model B's frozen 1% policy; the policy is "
                                          "not relaxed; no scoring"},
        "model_a_exclusions": "artifacts/phase3/external/results/external_overlap_and_exclusions.csv",
        "model_a_exclusion_flags": ["exact_toxiscan_dev", "normalised_toxiscan_dev", "near_toxiscan_dev", "exact_toxiscan_test",
                                    "normalised_toxiscan_test", "near_toxiscan_test", "internal_duplicate_or_empty"],
        "model_a_aggregate_results": "artifacts/phase3/external/results/external_binary_results.csv",
        "model_c_external_predictions": "artifacts/model_c/phase2/external/external_predictions.npz",
        "model_b_boc_predictions": "artifacts/model_b/phase2/predictions/external_boc_predictions.joblib",
        "model_b_boc_predictions_note": "pickled joblib written by Model B Prompt 2; loaded only after its SHA-256 is verified against the "
                                        "candidate inventory (trusted project artifact); all NEW outputs use np.savez without pickle",
        "model_b_boc_dev_overlap": "artifacts/model_b/phase2/external/overlap_boc.csv",
        "not_opened_in_prompt_1": ["Model A's external_overlap_and_exclusions.csv (contains held-out overlap flags)",
                                   "Model A's external_binary_results.csv (held-out-period results)"]}


PROTOCOL_MD = """# ToxiScan - Coordinated Held-out Evaluation Protocol (v1)

Created by Finalisation Prompt 1 (pre-test readiness). **Not executed.** Readiness is not authorisation.
Machine-readable version: `coordinated_evaluation_protocol.json`. Hashes: `evaluator_manifest.json`, `readiness_checkpoint.json`.

## 1. Scope
* Shared held-out partition: 1,534 source pairs (3,068 Model C instances). Split manifest SHA-256 `{manifest}`, fingerprint `{fp}`.
* Model A (B4cal): **saved** held-out predictions from its completed 2026-12-04 evaluation are reused; Model A is never rescored.
* Model B (R9c selected; B2b_aug, F5c research references): scored on Bangla instances.
* Model C (C3aug selected; C4, R9 research references): scored on Banglish and Bangla instances.
* Previous protocols (Model A Phase 3, Model B Prompt 2, Model C Prompt 2) are preserved and not edited; this protocol reconciles them.

## 2. Frozen behaviour
* No model switching, threshold / calibration / normaliser change, retraining or adaptation based on held-out or external results.
* Precision: CPU float32 for every neural candidate (reference precision of both prompts).
* Long inputs: each candidate is scored with exactly its validation recipe (Model B neural: truncation at 128 tokens; Model C R9:
  windows + max logit + calibration; classical: whole text). No instance is dropped; per-instance long-input flags are saved and a
  within-limit common-cohort sensitivity analysis is reported.
* Perturbations: Banglish = Model A's saved held-out set (p3-perturb-1.0), reused for Model C; Bangla = generated once with
  mb2-perturb-1.0 and the full-training SpellDict (verified equal to Model B's saved dictionary), shared by B and C. Conditions:
  SYN/TYP/NAT S1-S3, FAM-*-S2, Bangla U-NFD / U-PRECOMPOSED / U-NFC, Bangla FMT-* (formatting diagnostics, separate). Complete,
  partial and unchanged statuses are preserved; degradation uses changed pairs only.
* Advisory normalisation: Model A N1/N2 (saved), Model B SpellDict N1, Model C script-aware N1 - S2 conditions.

## 3. Metrics (definitions)
balanced_ml_f1 = (ML_F1_banglish + ML_F1_bangla) / 2; pooled F1 reported separately; worst-script and gap.
Absolute degradation = clean F1 - perturbed F1 (matched cohort); relative = absolute / clean F1; recovery = F1(N(pert)) - F1(pert);
clean-text cost = F1(clean) - F1(N(clean)); recovery fraction = recovery / degradation only when degradation > 0 (never clipped).
Clean metrics: binary macro-F1, ML macro / micro F1, per-category P/R/F1, accuracy, balanced accuracy, ROC-AUC, AP, FPR, FNR,
Brier, log loss, ECE, binary/category disagreement. Consistency: binary agreement and category Jaccard across scripts (clean and
both-scripts-perturbed).

## 4. Statistics
2,000 paired cluster-bootstrap resamples over held-out leakage groups (seed 42); source-row-block (//500) sensitivity intervals;
Holm within the primary family (P1-P6) and separately within the secondary family (S1-S6); descriptive comparisons without p-values.
Specified after Model A's held-out evaluation - not fully prospective with respect to Model A evidence (see comparison_plan.json).

## 5. Execution control
Owner-created authorisation at `artifacts/finalisation/coordinated_final/AUTHORISATION.json` (see AUTHORISATION_GUIDE.md);
all guards in `evaluator/guards.py`; exclusive lock; append-only hash-chained ledger
`artifacts/finalisation/coordinated_final/coordinated_test_ledger.jsonl`; start record before first content access; any failure
after access -> `evaluation_failed` and no automatic restart (recovery requires separate owner review and a new authorisation).
"""


def stage_protocol() -> dict:
    F.ensure_dirs()
    inv = candidate_inventory()
    h_inv = _write(inv, "candidate_inventory.json")
    h_cmp = _write(comparison_plan(), "comparison_plan.json")
    h_ext = _write(external_plan(), "external_overlap_plan.json")
    proto = {"id": "toxiscan-coordinated-AC-BC-v1", "created": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "FROZEN - NOT EXECUTED",
             "reconciles": {"model_a_pretest_protocol_sha256": sha(F.A_CONFIGS / "pretest_protocol.json"),
                            "model_b_final_evaluation_plan_sha256": sha(F.B_P2 / "configs/final_evaluation_plan.json"),
                            "model_b_pretest_protocol_sha256": sha(F.B_P2 / "configs/pretest_protocol.json"),
                            "model_c_final_evaluation_plan_sha256": sha(F.C_P2 / "configs/final_evaluation_plan.json"),
                            "model_c_pretest_protocol_sha256": sha(F.C_P2 / "configs/pretest_protocol.json")},
             "held_out": {"pairs": 1534, "model_c_instances": 3068, "split_manifest_sha256": F.MANIFEST_SHA256,
                          "split_fingerprint": F.SPLIT_FINGERPRINT},
             "model_a_reuse": "saved predictions only (B4cal + predeclared references), decisions from frozen thresholds; never rescored",
             "scored": inv["score"], "primary": inv["primary"], "precision": "CPU float32",
             "long_input_policy": "frozen validation recipe per candidate; no drops; per-instance flags; within-limit sensitivity cohort",
             "perturbations": inv["perturbations"], "normalisation": {"A": "saved N1/N2", "B": "SpellDict N1", "C": "script-aware N1",
                                                                       "conditions": ["SYN-S2", "TYP-S2", "NAT-S2"]},
             "min_support_changed_pairs": 30, "candidate_inventory_sha256": h_inv, "comparison_plan_sha256": h_cmp,
             "external_overlap_plan_sha256": h_ext,
             "forbidden": ["model switching", "threshold / calibration / normaliser changes", "retraining", "re-running after any access",
                           "Model A held-out rescoring", "using held-out or external results for selection"],
             "outputs": "artifacts/finalisation/coordinated_final/ (no raw comment text; np.savez Unicode ids; checksums in ledger)"}
    h_pro = _write(proto, "coordinated_evaluation_protocol.json")
    (F.CONFIGS / "COORDINATED_EVALUATION_PROTOCOL.md").write_text(
        PROTOCOL_MD.replace("{manifest}", F.MANIFEST_SHA256).replace("{fp}", F.SPLIT_FINGERPRINT), encoding="utf-8")
    return {"protocol_sha256": h_pro, "candidate_inventory_sha256": h_inv, "comparison_plan_sha256": h_cmp,
            "external_overlap_plan_sha256": h_ext, "n_pinned_files": len(inv["pinned_files"]), "score": inv["score"],
            "not_scored": inv["not_scored_frozen_references"]}
