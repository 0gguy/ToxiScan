"""Finalisation paths and frozen reference constants (no data access)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIN = ROOT / "artifacts" / "finalisation"
PRE = FIN / "pretest"
AUDIT, CONFIGS, DIAG, EVIDENCE, LOGS = (PRE / d for d in ("audit", "configs", "diagnostics", "evidence", "logs"))
# Real coordinated-evaluation outputs (created ONLY by an authorised run; never in Prompt 1).
FINAL = FIN / "coordinated_final"
AUTH_PATH = FINAL / "AUTHORISATION.json"          # the ONLY path the coordinated evaluator recognises
LEDGER_PATH = FINAL / "coordinated_test_ledger.jsonl"
LOCK_PATH = FINAL / "coordinated_evaluation.lock"
# Readiness revision. v0 (Finalisation Prompt 1) and rev1 (per-system Model A thresholds) files are kept unchanged as history; the
# ACTIVE checkpoint is revision 2 (RD-2: pickle-free external prediction compat artifacts + external-stage failure isolation).
# The evaluator reads only the active files below.
REVISION = "rev2"
TEMPLATE_PATH = PRE / "AUTHORISATION_TEMPLATE_rev2.json"
GUIDE_PATH = PRE / "AUTHORISATION_GUIDE_rev2.md"
MANIFEST_NAME = "evaluator_manifest_rev2.json"
READINESS_NAME = "readiness_checkpoint_rev2.json"
FAILURE_POLICY_NAME = "failure_policy_rev2.json"          # versioned failure-policy amendment (pinned)
EXTERNAL_COMPAT_NAME = "external_compat_rev2.json"        # provenance of the pickle-free external compat artifacts (pinned)
V0 = {"template": PRE / "AUTHORISATION_TEMPLATE.json", "guide": PRE / "AUTHORISATION_GUIDE.md",
      "manifest": PRE / "configs" / "evaluator_manifest.json", "readiness": PRE / "configs" / "readiness_checkpoint.json"}
REV1 = {"template": PRE / "AUTHORISATION_TEMPLATE_rev1.json", "guide": PRE / "AUTHORISATION_GUIDE_rev1.md",
        "manifest": PRE / "configs" / "evaluator_manifest_rev1.json", "readiness": PRE / "configs" / "readiness_checkpoint_rev1.json"}

# Files owned by this prompt; every other project file is protected.
OWNED = ["artifacts/finalisation", "src/toxiscan/finalisation", "scripts/coordinated_final_evaluate.py",
         "scripts/finalisation_pretest.py", "tests/test_finalisation_pretest.py",
         "reports/FINALISATION_PRETEST_CORRECTIONS.md", "reports/FINAL_EVALUATION_READINESS_REPORT.md",
         "reports/FINAL_EVALUATION_READINESS_REVISION_1.md",
         "reports/FINAL_EVALUATION_READINESS_REVISION_2.md"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".venv", ".hf_cache", ".venv_normalizer"}

# Shared split (expected, verified by the audit against the files).
MANIFEST_SHA256 = "d274ed7cecd18a5423006f70a3b0f36b6917dd80578f810a08d15af4215c0e20"
SPLIT_FINGERPRINT = "5e6569af38ab40f54d7bff763cef797633f968a4cc1d990f3373a35749c0a78c"
SPLIT_MANIFEST = ROOT / "artifacts" / "splits" / "split_manifest.csv"
EXPECTED = {"original_pairs": 10234, "excluded_pairs": 76, "retained_pairs": 10158, "train": 7092, "validation": 1532,
            "test": 1534, "FIT": 5653, "DEV_SEL": 722, "DEV_CAL": 717}

# Protected references.
A_LEDGER = ROOT / "artifacts/phase3/final_test/test_access_ledger.jsonl"
A_FINAL = ROOT / "artifacts/phase3/final_test"
A_CONFIGS = ROOT / "artifacts/phase3/configs"
B_P2 = ROOT / "artifacts/model_b/phase2"
C_P2 = ROOT / "artifacts/model_c/phase2"
B_FROZEN = B_P2 / "configs/frozen_candidates.json"
C_FROZEN = C_P2 / "configs/frozen_candidates.json"
B_FINAL_DIR, C_FINAL_DIR = B_P2 / "final_test", C_P2 / "final_test"

LABELS = ["Vulgar-based", "Religious-Hostility", "Troll-based", "Insult-based", "Loathe-based", "Threat-based",
          "Race-based", "Sexual-based", "Political-Chaos"]
BINARY = "is_toxic"


def ensure_dirs():
    for d in (AUDIT, CONFIGS, DIAG, EVIDENCE, LOGS):
        d.mkdir(parents=True, exist_ok=True)
