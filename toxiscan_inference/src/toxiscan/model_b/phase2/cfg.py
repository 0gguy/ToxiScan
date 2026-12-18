"""Model B Prompt 2 paths, frozen references and constants."""
from __future__ import annotations

from .. import mb_config as C1

ROOT = C1.ROOT
P2 = C1.MB / "phase2"
AUDIT = P2 / "audit"
CONFIGS = P2 / "configs"
PREPROCESSING = P2 / "preprocessing"
CHECKPOINTS = P2 / "checkpoints"
MODELS = P2 / "models"
DICTIONARIES = P2 / "dictionaries"
PERTURBATIONS = P2 / "perturbations"
REVIEW = P2 / "review"
PREDICTIONS = P2 / "predictions"
METRICS = P2 / "metrics"
DIAGNOSTICS = P2 / "diagnostics"
EXTERNAL = P2 / "external"
FRESH = P2 / "fresh_data"
FIGURES = P2 / "figures"
EXPORT = P2 / "export"
LOGS = P2 / "logs"
FINAL_TEST = P2 / "final_test"        # reserved: the ONLY place a future authorised B/C run may write
ALL_DIRS = [AUDIT, CONFIGS, PREPROCESSING, CHECKPOINTS, MODELS, DICTIONARIES, PERTURBATIONS, REVIEW, PREDICTIONS,
            METRICS, DIAGNOSTICS, EXTERNAL, FRESH, FIGURES, EXPORT, LOGS]

TEXT, LABELS, BINARY = C1.TEXT, C1.LABELS, C1.BINARY
SEED, N_BOOT = 42, 2000
MARGIN_NEGLIGIBLE, MARGIN_MEANINGFUL = 0.005, 0.010
MAX_INPUT_CHARS = C1.MAX_INPUT_CHARS

# Frozen Prompt 1 references (never overwritten)
P1_MODELS = C1.MODELS
REF = {"F4": "mb_banglabert_P2E0_pw-none_s42", "F1": "modelB_B2bcal", "F5": "mb_xlmr_P1E0_pw-none_s42",
       "F2": "modelB_B4cal", "F6": "modelB_B3_matched", "F3": "mb_charcnn_P1E0_pw-sqrt_s42"}

# Paths owned by Prompt 2 (everything else in the project is protected and only hashed)
OWNED = ["artifacts/model_b/phase2", "src/toxiscan/model_b/phase2", "tests/test_model_b_phase2.py",
         "Bangla_Phase2.ipynb", "reports/MODEL_B_PHASE_1_REVIEW_ADDENDUM.md", "reports/MODEL_B_PHASE_2_REPORT.md",
         "requirements-model-b-phase2.txt", "requirements-model-b-phase2-lock.txt", "requirements-model-b-phase2-normalizer.txt",
         "scripts/model_b_phase2.py", "scripts/model_b_phase2_train.py", "scripts/model_b_phase2_export.py",
         "scripts/model_b_fresh_evaluate.py", "scripts/model_b_final_evaluate.py",
         "scripts/build_bangla_phase2_notebook.py", "scripts/model_b_phase2_probe.py"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".venv", ".hf_cache", ".venv_normalizer"}


def ensure_dirs():
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)
