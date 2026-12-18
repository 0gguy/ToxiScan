"""Phase 3 paths and frozen identities. Everything Phase 3 writes lives under ``artifacts/phase3``."""
from __future__ import annotations

import os

from .. import config
from ..phase2 import p2config as P2C

P3 = config.ARTIFACTS / "phase3"
AUDIT = P3 / "audit"
CONFIGS = P3 / "configs"
DICTIONARIES = P3 / "dictionaries"
PERTURBATIONS = P3 / "perturbations"
REVIEW = P3 / "review"
PREDICTIONS = P3 / "predictions"
METRICS = P3 / "metrics"
DIAGNOSTICS = P3 / "diagnostics"
FIGURES = P3 / "figures"
MODELS = P3 / "models"
EXPORT = P3 / "export"
EXTERNAL = P3 / "external"
FRESH = P3 / "fresh_data"
LOGS = P3 / "logs"
TEST = P3 / "final_test"          # the ONLY place held-out test outputs may be written
ALL_DIRS = [AUDIT, CONFIGS, DICTIONARIES, PERTURBATIONS, REVIEW, PREDICTIONS, METRICS, DIAGNOSTICS,
            FIGURES, MODELS, EXPORT, EXTERNAL, FRESH, LOGS, TEST]

os.environ.setdefault("HF_HOME", str(P2C.HF_HOME))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

SPLIT_FINGERPRINT = P2C.SPLIT_FINGERPRINT
MANIFEST_SHA256 = P2C.MANIFEST_SHA256
EXPECTED_SIZES = {"train": 7092, "validation": 1532, "test": 1534}
EXPECTED_INNER = {"fit": 5653, "dev_sel": 722, "dev_cal": 717}

TEXT = P2C.TEXT
LABELS = P2C.LABELS
BINARY = P2C.BINARY
SEED = 42
N_BOOT = 2000
ECE_BINS = P2C.ECE_BINS

# Frozen Phase 2 bundles used in Phase 3 (never overwritten)
P2_MODELS = P2C.MODELS
SHORTLIST = ["classical_B3o", "classical_B4cal", "xlmr_E0_pw-sqrt_s42"]
SUPPORT = ["classical_B3_matched"]          # leakage-safe ensemble partner (fitted on FIT only)
DIAGNOSTIC_REFERENCE = ["classical_B2a"]    # character-only TF-IDF, declared diagnostic reference
