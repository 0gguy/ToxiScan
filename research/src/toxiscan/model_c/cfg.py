"""Model C Prompt 1 paths, frozen identities and constants.

Everything Model C writes lives under ``artifacts/model_c/phase1`` (plus the owned source, script, test,
notebook, report and requirements files listed in OWNED). Every other project file is protected and only hashed.
"""
from __future__ import annotations

import os

from .. import config
from ..model_b import mb_config as MB

ROOT = config.ROOT
MC = config.ARTIFACTS / "model_c"
P1 = MC / "phase1"
AUDIT = P1 / "audit"
CONFIGS = P1 / "configs"
DATA = P1 / "data"
EDA = P1 / "eda"
PREP = P1 / "preprocessing"
TOKENIZATION = P1 / "tokenization"
MODELS = P1 / "models"
CHECKPOINTS = P1 / "checkpoints"
PREDICTIONS = P1 / "predictions"
METRICS = P1 / "metrics"
DIAGNOSTICS = P1 / "diagnostics"
FIGURES = P1 / "figures"
LOGS = P1 / "logs"
ALL_DIRS = [AUDIT, CONFIGS, DATA, EDA, PREP, TOKENIZATION, MODELS, CHECKPOINTS, PREDICTIONS, METRICS,
            DIAGNOSTICS, FIGURES, LOGS]

os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))       # D: drive cache shared with Models A/B
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# ---- frozen shared identities (verified, never regenerated) ---------------------------------
MANIFEST_SHA256 = MB.MANIFEST_SHA256
SPLIT_FINGERPRINT = MB.SPLIT_FINGERPRINT
EXPECTED_PAIRS = {"train": 7092, "validation": 1532, "test": 1534}
EXPECTED_INNER_PAIRS = dict(MB.EXPECTED_INNER)          # fit 5653, dev_sel 722, dev_cal 717
EXPECTED_INSTANCES = {k: 2 * v for k, v in {**EXPECTED_PAIRS, **EXPECTED_INNER_PAIRS}.items()}

LABELS = list(MB.LABELS)          # authoritative order from artifacts/data/label_definitions.json
BINARY = MB.BINARY
NON_TOXIC = MB.NON_TOXIC
SCRIPTS = ("banglish", "bangla")
SOURCE_COL = {"banglish": "text_banglish", "bangla": "text_bangla"}
SHORT = {"banglish": "bl", "bangla": "bn"}

# Never classifier features (identifiers, provenance, partition, labels, script metadata).
FORBIDDEN_FEATURES = ["pair_id", "instance_id", "source_row", "excel_row", "group_id", "group_size", "partition",
                      "role", "fold", "script", BINARY, NON_TOXIC, *LABELS]

SEED = 42
REPEAT_SEED = 17
N_BOOT = 2000
MARGIN_SMALL, MARGIN_MEANINGFUL = 0.005, 0.010
MAX_INPUT_CHARS = 2000
HF = {k: MB.HF_CANDIDATES[k] for k in ("xlmr", "banglabert")}
HF["muril"] = {"hf_id": "google/muril-base-cased", "revision": "afd9f36c7923d54e97903922ff1b260d091d202f", "licence": "Apache-2.0",
               "role": "tokenizer audit only (Model A checkpoint); not trained"}

OWNED = ["artifacts/model_c", "src/toxiscan/model_c", "tests/test_model_c_phase1.py", "Combined_Phase1.ipynb",
         "reports/MODEL_C_PHASE_1_REPORT.md", "requirements-model-c.txt", "requirements-model-c-lock.txt",
         "scripts/model_c_audit.py", "scripts/model_c_phase1.py", "scripts/model_c_train.py",
         "scripts/model_c_gpu_check.py", "scripts/build_combined_phase1_notebook.py", "scripts/model_c_probe.py"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".venv", ".hf_cache", ".venv_normalizer"}


def ensure_dirs() -> None:
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)
