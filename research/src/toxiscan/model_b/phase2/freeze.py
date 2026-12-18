"""Freeze for the coordinated Model B / Model C held-out evaluation (protocol s17). Writes frozen_candidates.json,
pretest_protocol.json and final_evaluation_plan.json. Reads NO test data."""
from __future__ import annotations

import json
import time

from ...utils import sha256_file
from .. import mb_config as C1
from . import cfg as C
from . import devstages as DS
from . import valstages as VS

FROZEN = C.CONFIGS / "frozen_candidates.json"
PRETEST = C.CONFIGS / "pretest_protocol.json"
PLAN = C.CONFIGS / "final_evaluation_plan.json"


def stage_freeze_final():
    if FROZEN.exists():
        raise SystemExit("final freeze already written")
    sel = json.loads((C.CONFIGS / "provisional_model_selection.json").read_text(encoding="utf-8"))
    pins = json.loads((C.EXPORT / "export_pins.json").read_text(encoding="utf-8"))
    roles = {"R9c": "recommended academic model (export modelB_v1)", "B2b_aug": "lightweight classical fallback",
             "F5c": "permissive-licence neural fallback (not eligible on binary F1)", "F4c": "Prompt 1 reference (recalibrated)",
             "F1_B2bcal": "Prompt 1 classical reference"}
    fc = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "status": sel["status"],
          "candidates": {n: {"role": r, "bundle_hashes": VS._bundle_hashes(n)} for n, r in roles.items()},
          "export_manifest_pins": pins["pins"], "selection_sha256": sha256_file(C.CONFIGS / "provisional_model_selection.json"),
          "validation_batch_freeze_sha256": sha256_file(VS.FREEZE), "perturbation_rules": DS.rule_hashes(),
          "split": {"manifest": "artifacts/splits/split_manifest.csv", "manifest_sha256": sha256_file(C.ROOT / "artifacts" / "splits" / "split_manifest.csv"),
                    "fingerprint": C1.SPLIT_FINGERPRINT}}
    DS._save_json(fc, FROZEN)
    pre = {"frozen_at": fc["frozen_at"], "test_accessed_in_prompt2": False,
           "held_out_test": "1,534 rows of the shared split; never read by Model B (Prompt 1 or 2)",
           "requirements_before_any_test_access": [
               "explicit owner authorisation of a coordinated Model B / Model C test protocol",
               "Model C configuration frozen and its hashes recorded",
               "all hashes in frozen_candidates.json re-verified",
               "split manifest SHA-256 and fingerprint re-verified",
               "no previous Model B test ledger entry",
               "a NEW append-only ledger at artifacts/model_b/phase2/final_test/test_ledger.jsonl"],
           "forbidden": ["changing any model, calibrator, threshold, normaliser or perturbation rule after test access",
                         "choosing among candidates using test results", "re-running the final evaluator"]}
    DS._save_json(pre, PRETEST)
    plan = {"frozen_at": fc["frozen_at"], "scored_models": ["R9c", "B2b_aug", "F5c"],
            "primary_model": "R9c", "metrics": ["binary macro-F1", "ML macro-F1", "per-label F1", "ECE", "Brier"],
            "robustness": "test perturbations generated ONLY after authorisation, with the frozen generator (mb2-perturb-1.0) "
                          "and the full-train dictionary; SYN/TYP S1-S3, U, FMT",
            "statistics": {"bootstrap": "2,000 group-cluster resamples", "multiplicity": "Holm over the pre-registered B/C comparisons"},
            "coordination": "Model C comparisons to be added only in the coordinated protocol; nothing here is executed",
            "evaluator": "scripts/model_b_final_evaluate.py (guarded; NOT executed in Prompt 2)"}
    DS._save_json(plan, PLAN)
    return {"frozen_candidates": FROZEN.name, "pretest": PRETEST.name, "plan": PLAN.name}
