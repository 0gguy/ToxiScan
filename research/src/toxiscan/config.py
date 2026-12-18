"""Central configuration for ToxiScan Phase 1.

Every path is resolved relative to the project root so the code runs on any
machine (no Google Colab ``/content/`` paths).
"""
from __future__ import annotations

from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    """Walk upwards from ``start`` until the folder containing Banglish.xlsx is found."""
    here = (start or Path.cwd()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "Banglish.xlsx").exists() and (candidate / "Bangla.xlsx").exists():
            return candidate
    # Fall back to the location of this file: <root>/src/toxiscan/config.py
    return Path(__file__).resolve().parents[2]


ROOT = find_project_root()

# ---- Original, read-only inputs -------------------------------------------
BANGLISH_XLSX = ROOT / "Banglish.xlsx"
BANGLA_XLSX = ROOT / "Bangla.xlsx"
ORIGINAL_NOTEBOOK = ROOT / "Banglish.ipynb"
ORIGINAL_FILES = [ORIGINAL_NOTEBOOK, BANGLISH_XLSX, BANGLA_XLSX]

# SHA-256 hashes recorded during the read-only audit (before any work was done).
ORIGINAL_SHA256 = {
    "Banglish.ipynb": "a2089ed7b0889aa913dcf89b7c9ac0b889821e54cba45394602b6a4dfd92e6d9",
    "Banglish.xlsx": "fafc1f1d3dc3f50b01a3004bc68e57ef21c652af8233710eae6245e1fb1da67e",
    "Bangla.xlsx": "0f53d73c55299d6fdc37a133ac26866634ca700df25cac27d8e27e0a1ba9c0fd",
}

# ---- Derived outputs ---------------------------------------------------------
ARTIFACTS = ROOT / "artifacts"
DATA_DIR = ARTIFACTS / "data"
SPLITS_DIR = ARTIFACTS / "splits"
MODELS_DIR = ARTIFACTS / "models"
METRICS_DIR = ARTIFACTS / "metrics"
FIGURES_DIR = ARTIFACTS / "figures"
LOGS_DIR = ARTIFACTS / "logs"
REPORTS_DIR = ROOT / "reports"

ALL_OUTPUT_DIRS = [DATA_DIR, SPLITS_DIR, MODELS_DIR, METRICS_DIR, FIGURES_DIR, LOGS_DIR, REPORTS_DIR]

# ---- Labels ------------------------------------------------------------------
TEXT_COL = "Text"
TOXIC_LABELS = [
    "Vulgar-based",
    "Religious-Hostility",
    "Troll-based",
    "Insult-based",
    "Loathe-based",
    "Threat-based",
    "Race-based",
    "Sexual-based",
    "Political-Chaos",
]
NON_TOXIC_COL = "Non-Toxic"
ALL_LABEL_COLS = TOXIC_LABELS + [NON_TOXIC_COL]
EXPECTED_COLUMNS = [TEXT_COL] + ALL_LABEL_COLS
BINARY_TARGET = "is_toxic"  # derived: 1 if any of the nine toxic labels is 1

# ---- Reproducibility --------------------------------------------------------
SEED = 42
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}

# ---- Near-duplicate detection (conservative) ---------------------------------
NEAR_DUP_COSINE_CANDIDATE = 0.80   # char n-gram TF-IDF cosine used only to find candidates
NEAR_DUP_SEQ_RATIO = 0.90          # difflib SequenceMatcher ratio required to link a pair ...
NEAR_DUP_MIN_CHARS = 20            # ... when both texts have at least this many characters
NEAR_DUP_SHORT_SEQ_RATIO = 0.95    # stricter ratio for short texts ...
NEAR_DUP_SHORT_MIN_CHARS = 10      # ... with 10-19 characters; texts < 10 chars are never fuzzy-linked

# ---- Baseline experiment budget ---------------------------------------------
CV_FOLDS = 5
