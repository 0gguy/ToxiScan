"""Model B paths and frozen constants.

All outputs go under ``artifacts/model_b/phase1`` so nothing from Model A is overwritten.
"""
from __future__ import annotations

import json
import os

from .. import config

ROOT = config.ROOT
MB = config.ARTIFACTS / "model_b"
P1 = MB / "phase1"
AUDIT = P1 / "audit"
CONFIGS = P1 / "configs"
EDA = P1 / "eda"
PREP = P1 / "preprocessing"
TOKENIZATION = P1 / "tokenization"
METRICS = P1 / "metrics"
DIAGNOSTICS = P1 / "diagnostics"
PREDICTIONS = P1 / "predictions"
MODELS = P1 / "models"              # inference bundles
CHECKPOINTS = P1 / "checkpoints"    # resumable training state (deleted after a run completes)
FIGURES = P1 / "figures"
LOGS = P1 / "logs"
ALL_DIRS = [AUDIT, CONFIGS, EDA, PREP, TOKENIZATION, METRICS, DIAGNOSTICS, PREDICTIONS, MODELS, CHECKPOINTS,
            FIGURES, LOGS]

# Hugging Face cache stays inside the project on the D: drive (same cache as Model A).
HF_HOME = ROOT / ".hf_cache"
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# ---- Frozen shared split identities (Phase 1 of Model A) -------------------------------------
MANIFEST_SHA256 = "d274ed7cecd18a5423006f70a3b0f36b6917dd80578f810a08d15af4215c0e20"
SPLIT_FINGERPRINT = "5e6569af38ab40f54d7bff763cef797633f968a4cc1d990f3373a35749c0a78c"
EXPECTED_SIZES = {"train": 7092, "validation": 1532, "test": 1534, "excluded": 76}
EXPECTED_INNER = {"fit": 5653, "dev_sel": 722, "dev_cal": 717}
ORIGINAL_ROWS = 10234
RETAINED_ROWS = 10158

# ---- Model B input --------------------------------------------------------------------------
TEXT = "text_bangla"          # the ONLY classifier input of Model B
PAIR_TEXT = "text_banglish"   # development-only paired analysis; never a model feature

_LABEL_DEFS = json.loads((config.DATA_DIR / "label_definitions.json").read_text(encoding="utf-8"))
LABELS: list[str] = list(_LABEL_DEFS["toxic_labels_in_order"])     # authoritative order
assert LABELS == list(config.TOXIC_LABELS), "label order differs between label_definitions.json and config"
BINARY = _LABEL_DEFS["binary_target"]
NON_TOXIC = _LABEL_DEFS["non_toxic_column"]

# Columns that must NEVER be model features (identifiers, provenance, partition, labels, the other script).
FORBIDDEN_FEATURES = ["pair_id", "source_row", "excel_row", "group_id", "group_size", "partition",
                      PAIR_TEXT, BINARY, NON_TOXIC, *LABELS, "flag_alignment_suspect",
                      "flag_banglish_has_bengali_chars", "flag_bangla_has_latin_chars"]

SEED = 42
REPEAT_SEEDS = (17, 123)
FIT_FOLDS = (0, 1, 2, 3)
N_BOOT = 2000
ECE_BINS = 15
TIE_MARGIN = 0.005

# ---- Pretrained checkpoints (pinned revisions, verified on 2026-12-07) -----------------------
HF_CANDIDATES = {
    "xlmr": {"hf_id": "FacebookAI/xlm-roberta-base", "revision": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
             "licence": "MIT", "weights": "model.safetensors", "role": "N2 common cross-script reference"},
    "banglabert": {"hf_id": "csebuetnlp/banglabert", "revision": "9ce791f330578f50da6bc52b54205166fb5d1c8c",
                   "licence": "CC BY-NC-SA 4.0 (model card front matter)", "weights": "pytorch_model.bin",
                   "role": "N3 Bangla-specific encoder"},
    # Audited only (not trained):
    "l3cube_bengali_bert": {"hf_id": "l3cube-pune/bengali-bert", "revision": "d49f41273a28c1b13641033952e65fac6d4bc610",
                            "licence": "CC BY 4.0", "weights": "model.safetensors", "role": "audited alternative"},
    "sagor_bangla_bert": {"hf_id": "sagorsarker/bangla-bert-base", "revision": "875aa80a42ec196c16bd931ae5d85ad949f58b16",
                          "licence": "MIT", "weights": "model.safetensors", "role": "audited, rejected"},
}

MAX_INPUT_CHARS = 2000      # inference input policy (same limit as the Model A export)


def ensure_dirs() -> None:
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)
