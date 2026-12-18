"""Model C Prompt 2 paths, frozen references and constants."""
from __future__ import annotations

from .. import cfg as C1

ROOT = C1.ROOT
P1 = C1.P1
P2 = C1.MC / "phase2"
AUDIT = P2 / "audit"
CONFIGS = P2 / "configs"
MODELS = P2 / "models"
CHECKPOINTS = P2 / "checkpoints"
PREDICTIONS = P2 / "predictions"
METRICS = P2 / "metrics"
PERTURBATIONS = P2 / "perturbations"
DICTIONARIES = P2 / "dictionaries"
REVIEW = P2 / "review"
DIAGNOSTICS = P2 / "diagnostics"
EXTERNAL = P2 / "external"
FRESH = P2 / "fresh_data"
FIGURES = P2 / "figures"
EXPORT = P2 / "export"
LOGS = P2 / "logs"
ALL_DIRS = [AUDIT, CONFIGS, MODELS, CHECKPOINTS, PREDICTIONS, METRICS, PERTURBATIONS, DICTIONARIES, REVIEW, DIAGNOSTICS,
            EXTERNAL, FRESH, FIGURES, EXPORT, LOGS]

LABELS, BINARY, SCRIPTS, SEED, REPEAT_SEED = C1.LABELS, C1.BINARY, C1.SCRIPTS, C1.SEED, C1.REPEAT_SEED
N_BOOT, MARGIN_SMALL, MARGIN_MEANINGFUL, MAX_INPUT_CHARS = C1.N_BOOT, C1.MARGIN_SMALL, C1.MARGIN_MEANINGFUL, C1.MAX_INPUT_CHARS
SPLIT_FINGERPRINT, MANIFEST_SHA256 = C1.SPLIT_FINGERPRINT, C1.MANIFEST_SHA256

# Approved Prompt 2 shortlist (owner review of Prompt 1) and preserved references.
SHORTLIST = {"C3": "modelC_union_lr", "C4": "modelC_union_svm", "R2": "mc_xlmr_T3_s42"}
REFERENCES = {"R1": "mc_charcnn_T3_pw-sqrt_s42", "R4": "mc_xlmr_T1_s42", "R5": "mc_xlmr_T2_s42", "R6": "mc_xlmr_T4_s42",
              "R7": "mc_xlmr_T3_cons0.5_s42", "R8": "mc_xlmr_T3_s17",
              "C3_T1": "modelC_union_lr_T1_banglish_only", "C3_T2": "modelC_union_lr_T2_bangla_only"}
NON_SELECTABLE = {"mc_xlmr_T3_s17", "R8", "R10"}
P1_FROZEN = P1 / "configs" / "finalists_frozen.json"
P1_LEDGER = P1 / "logs" / "validation_ledger.jsonl"
P1_VALPRED = P1 / "predictions" / "validation"

# Paths owned by Prompt 2 (every other project file - including all of Model C Prompt 1 - is protected).
OWNED = ["artifacts/model_c/phase2", "src/toxiscan/model_c/phase2", "tests/test_model_c_phase2.py", "Combined_Phase2.ipynb",
         "reports/MODEL_C_PHASE_1_REVIEW_ADDENDUM.md", "reports/MODEL_C_PHASE_2_REPORT.md",
         "requirements-model-c-phase2.txt", "requirements-model-c-phase2-lock.txt",
         "scripts/model_c_phase2.py", "scripts/model_c_phase2_train.py", "scripts/model_c_phase2_export.py",
         "scripts/model_c_fresh_evaluate.py", "scripts/build_combined_phase2_notebook.py", "scripts/model_c_final_evaluate.py"]
SKIP_PARTS = C1.SKIP_PARTS


def ensure_dirs() -> None:
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)
