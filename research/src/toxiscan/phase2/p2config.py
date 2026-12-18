"""Phase 2 paths and frozen protocol constants.

Everything Phase 2 writes lives under ``artifacts/phase2`` so no Phase 1 artifact is overwritten.
"""
from __future__ import annotations

import os

from .. import config

P2 = config.ARTIFACTS / "phase2"
CONFIGS = P2 / "configs"
CHECKPOINTS = P2 / "checkpoints"      # resumable training state (large, not needed for inference)
MODELS = P2 / "models"                # inference bundles (safetensors / joblib + json)
TOKENIZERS = P2 / "tokenizers"
CALIBRATION = P2 / "calibration"
THRESHOLDS = P2 / "thresholds"
PREDICTIONS = P2 / "predictions"
METRICS = P2 / "metrics"
FIGURES = P2 / "figures"
DIAGNOSTICS = P2 / "diagnostics"
LOGS = P2 / "logs"
ALL_DIRS = [CONFIGS, CHECKPOINTS, MODELS, TOKENIZERS, CALIBRATION, THRESHOLDS, PREDICTIONS, METRICS,
            FIGURES, DIAGNOSTICS, LOGS]

# Hugging Face cache inside the project (D: drive), never the user profile.
HF_HOME = config.ROOT / ".hf_cache"
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# ---- Frozen Phase 1 identities ------------------------------------------------
SPLIT_FINGERPRINT = "5e6569af38ab40f54d7bff763cef797633f968a4cc1d990f3373a35749c0a78c"
MANIFEST_SHA256 = "d274ed7cecd18a5423006f70a3b0f36b6917dd80578f810a08d15af4215c0e20"

# ---- Development protocol -----------------------------------------------------
# The official training partition is divided with the SAME group-aware stratified 5-fold
# assignment used for Phase 1 cross-validation (seed 42):
#   folds 0-3            -> FIT      (model weights)
#   fold 4, group half A -> DEV_SEL  (early stopping, checkpoint and configuration selection)
#   fold 4, group half B -> DEV_CAL  (probability calibration and decision thresholds)
# The official validation partition is touched only for frozen finalists (see ledger).
FIT_FOLDS = (0, 1, 2, 3)
DEV_FOLD = 4
SEED = config.SEED
REPEAT_SEEDS = (17, 123)

TEXT = "text_banglish"            # Model A input: Banglish ONLY
LABELS = list(config.TOXIC_LABELS)
BINARY = config.BINARY_TARGET

# Calibration / thresholds
ECE_BINS = 15                      # equal-width bins on [0, 1]
THRESHOLD_GRID = [round(0.10 + 0.05 * i, 2) for i in range(17)]   # 0.10 ... 0.90
THRESHOLD_SHRINK_K = 50            # per-label threshold weight = n_pos / (n_pos + K) towards the global one

# Bootstrap
N_BOOT = 2000
