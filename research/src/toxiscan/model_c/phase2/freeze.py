"""Freeze for the coordinated Model B / Model C held-out evaluation (protocol section 26). Writes frozen_candidates.json,
pretest_protocol.json and final_evaluation_plan.json. Reads NO test data; creates NO authorisation file."""
from __future__ import annotations

import time

from ..valstage import bundle_hashes
from . import cfg as C
from . import declog as L
from .io import load_json, save_json, sha

FROZEN = C.CONFIGS / "frozen_candidates.json"
PRETEST = C.CONFIGS / "pretest_protocol.json"
PLAN = C.CONFIGS / "final_evaluation_plan.json"
FINAL_TEST = C.P2 / "final_test"
SPLIT_MANIFEST = C.ROOT / "artifacts" / "splits" / "split_manifest.csv"
MODEL_B_FROZEN = C.ROOT / "artifacts" / "model_b" / "phase2" / "configs" / "frozen_candidates.json"


def generator_hashes() -> dict:
    return {p: sha(C.ROOT / p) for p in ("src/toxiscan/phase3/perturb.py", "src/toxiscan/model_b/phase2/pert_bn.py",
                                          "src/toxiscan/model_c/phase2/pert.py", "src/toxiscan/model_c/phase2/norm.py",
                                          "artifacts/phase3/dictionaries/dict_full_train.json",
                                          "artifacts/model_c/phase2/dictionaries/scriptnorm_full.json")}


def stage_freeze_final():
    if FROZEN.exists():
        raise SystemExit("REFUSED: final freeze already written")
    sel = load_json(C.CONFIGS / "provisional_model_selection.json")
    pins = load_json(C.EXPORT / "export_pins.json")
    fr = load_json(C.CONFIGS / "validation_batch_freeze.json")
    roles = {sel["recommended"]: "recommended unified candidate (export modelC_v1)"}
    for role in ("classical_alternative", "neural_alternative"):
        k = sel["roles"].get(role)
        if k and k not in roles:
            roles[k] = role.replace("_", " ")
    cands = {k: {"role": r, "bundle": fr["models"][k]["bundle"], "bundle_hashes": bundle_hashes(C.ROOT / fr["models"][k]["bundle"])}
             for k, r in roles.items()}
    fc = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "status": sel["status"], "candidates": cands,
          "export": {"bundles": pins["bundles"], "runtime_sha256": pins["runtime_sha256"]},
          "export_files": {b["bundle"]: load_json(C.EXPORT / b["bundle"] / "manifest.json")["files"] for b in pins["bundles"]},
          "selection_sha256": sha(C.CONFIGS / "provisional_model_selection.json"),
          "validation_batch_freeze_sha256": sha(C.CONFIGS / "validation_batch_freeze.json"),
          "dev_protocol_sha256": sha(C.CONFIGS / "dev_protocol.json"),
          "perturbation_and_normaliser_hashes": generator_hashes(),
          "model_b_frozen_candidates_sha256": sha(MODEL_B_FROZEN) if MODEL_B_FROZEN.exists() else None,
          "split": {"manifest": "artifacts/splits/split_manifest.csv", "manifest_sha256": sha(SPLIT_MANIFEST),
                    "fingerprint": C.SPLIT_FINGERPRINT}}
    save_json(fc, FROZEN)
    pre = {"frozen_at": fc["frozen_at"], "test_accessed_in_model_c": False,
           "held_out_test": "1,534 rows of the shared split (3,068 Model C instances); never read by Model C (Prompt 1 or 2)",
           "model_c_frozen_config_sha256": sha(FROZEN),
           "note": "this hash is what the Model B guarded evaluator expects as 'model_c_frozen_config_sha256' in its authorisation",
           "requirements_before_any_test_access": [
               "explicit owner authorisation of the coordinated Model B / Model C protocol (separate prompt)",
               "an authorisation file created by the owner, never by the assistant",
               "all hashes in this frozen_candidates.json and Model B's frozen_candidates.json re-verified",
               "split manifest SHA-256 and fingerprint re-verified",
               "no previous Model C test ledger entry; a NEW append-only ledger artifacts/model_c/phase2/final_test/test_ledger.jsonl"],
           "forbidden": ["changing any model, calibrator, threshold, normaliser, perturbation rule or dictionary after test access",
                         "choosing among candidates using test results", "re-running the final evaluator",
                         "using Model A test predictions for Model C decisions"]}
    save_json(pre, PRETEST)
    plan = {"frozen_at": fc["frozen_at"], "scored_models": list(cands), "primary_model": sel["recommended"],
            "comparisons_preregistered": [
                "Model C primary vs Model A frozen (Banglish instances)", "Model C primary vs Model B frozen (Bangla instances)",
                "Model C primary vs A+B specialist system (both scripts)", "Model C primary vs Model C alternatives"],
            "metrics": ["binary macro-F1", "ML macro-F1 (per script, balanced, worst-script)", "per-label F1", "ECE", "Brier",
                        "cross-script consistency (binary disagreement, category Jaccard)", "R_bal on test perturbations"],
            "robustness": "test perturbations generated ONLY after authorisation with the frozen generators "
                          "(p3-perturb-1.0 / mb2-perturb-1.0) and full-training dictionaries; SYN/TYP S1-S3, FAM, U, FMT",
            "statistics": {"bootstrap": "2,000 pair-cluster (group) resamples", "multiplicity": "Holm over the pre-registered comparisons"},
            "evaluator": "scripts/model_c_final_evaluate.py (guarded; scoring body NOT implemented; NOT executed in Prompt 2)",
            "coordination": "joint with scripts/model_b_final_evaluate.py; nothing here is executed"}
    save_json(plan, PLAN)
    L.decision("MC2-DEC-FINAL-FREEZE", "frozen candidates / pre-test protocol / evaluation plan written (no test access)",
               frozen_sha256=sha(FROZEN), pretest_sha256=sha(PRETEST), plan_sha256=sha(PLAN))
    return {"candidates": {k: v["role"] for k, v in cands.items()}, "frozen_sha256": sha(FROZEN)}


def guards(auth=None, ledger=None, frozen=None, split_manifest=None) -> list[str]:
    """Every reason the final evaluator must refuse. Checked BEFORE any data file is opened. Parameters exist for synthetic-
    fixture tests only."""
    auth = auth or FINAL_TEST / "AUTHORISATION.json"
    ledger = ledger or FINAL_TEST / "test_ledger.jsonl"
    frozen = frozen or FROZEN
    errs = []
    if not auth.exists():
        errs.append("missing final_test/AUTHORISATION.json (coordinated B/C protocol authorisation, created by the owner)")
    else:
        a = load_json(auth)
        for k in ("coordinated_protocol", "owner_approval_date", "model_b_frozen_candidates_sha256", "model_c_frozen_config_sha256"):
            if not a.get(k):
                errs.append(f"authorisation lacks '{k}'")
        if frozen.exists() and a.get("model_c_frozen_config_sha256") and a["model_c_frozen_config_sha256"] != sha(frozen):
            errs.append("authorisation does not match the frozen Model C configuration")
    if ledger.exists():
        errs.append("Model C test ledger already exists: the test partition may be scored only once")
    if not frozen.exists():
        errs.append("frozen_candidates.json missing")
        return errs
    f = load_json(frozen)
    for n, v in f["candidates"].items():
        b = C.ROOT / v["bundle"]
        if not b.exists() or bundle_hashes(b) != v["bundle_hashes"]:
            errs.append(f"bundle {n} changed after freeze")
    sm = split_manifest or (C.ROOT / f["split"]["manifest"])
    if not sm.exists() or sha(sm) != f["split"]["manifest_sha256"]:
        errs.append("split manifest changed")
    return errs
