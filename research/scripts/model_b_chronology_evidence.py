"""Collects METADATA evidence for the shared-test chronology audit (Model B Prompt 1, section 4).

Reads only timestamps, log/ledger event records, file modification times and the source code of Model A
scripts. It never opens held-out comment text, labels or Model A test metrics.

    .venv\\Scripts\\python.exe scripts\\model_b_chronology_evidence.py
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/model_b/phase1/audit"

FILES = [
    ("artifacts/splits/split_manifest.csv", "Phase 1 split written (labels of all retained rows used for stratification)"),
    ("artifacts/splits/near_duplicate_candidates.csv", "Phase 1 near-duplicate grouping over the full corpus (pre-split integrity step)"),
    ("artifacts/metrics/eda_verification.csv", "Phase 1 re-computation of the ORIGINAL full-corpus EDA findings"),
    ("artifacts/phase2/configs/finalists_frozen.json", "Phase 2 finalists frozen (validation only)"),
    ("artifacts/phase3/configs/DEV_PROTOCOL.md", "Phase 3 development protocol frozen"),
    ("artifacts/phase3/external/overlap_development.csv", "External overlap vs ToxiScan TRAIN+VALIDATION only"),
    ("artifacts/phase3/external/label_agreement_on_overlap_mendeley.json", "Label agreement on external overlap (TRAIN+VALIDATION only)"),
    ("artifacts/phase3/configs/provisional_model_selection.json", "Provisional winner chosen on development data"),
    ("artifacts/phase3/configs/frozen_candidates.json", "Pre-test checkpoint: candidates frozen"),
    ("artifacts/phase3/configs/pretest_protocol.json", "Pre-test checkpoint: protocol frozen (declares test-overlap exclusion inside the guarded run)"),
    ("artifacts/phase3/dryrun_validation/final_test_run.json", "Dry run on 60 VALIDATION rows (its 'test_overlap' fields refer to those validation rows)"),
    ("artifacts/phase3/final_test/test_perturbations.csv", "Guarded run: test perturbations generated"),
    ("artifacts/phase3/final_test/test_metrics_long.csv", "Guarded run: test scoring"),
    ("artifacts/phase3/external/results/external_overlap_and_exclusions.csv", "Guarded run: external overlap vs TEST text computed"),
    ("artifacts/phase3/external/results/external_summary.json", "Guarded run: external results with test-overlap exclusion"),
    ("artifacts/phase3/configs/final_recommendation.json", "Post-test recommendation (winner unchanged)"),
]


def mtime(p: Path) -> str:
    return dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def main():
    rows = []
    for rel, what in FILES:
        p = ROOT / rel
        rows.append({"time": mtime(p) if p.exists() else "missing", "source": "file mtime", "item": rel, "meaning": what})
    for rel, src in (("artifacts/phase3/final_test/test_access_ledger.jsonl", "test ledger"),
                     ("artifacts/phase2/logs/validation_ledger.jsonl", "validation ledger"),
                     ("artifacts/phase3/logs/deviations.jsonl", "deviation log"),
                     ("artifacts/phase3/logs/decisions.jsonl", "decision log"),
                     ("artifacts/phase3/logs/pretest_notes.jsonl", "pre-test note")):
        for line in (ROOT / rel).read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                label = e.get("event") or e.get("id") or e.get("access")
                rows.append({"time": e["timestamp"], "source": src, "item": rel, "meaning": str(label)})
    tl = pd.DataFrame(rows).sort_values("time", kind="stable")
    tl.to_csv(OUT / "shared_test_chronology_timeline.csv", index=False, encoding="utf-8")
    print(tl.to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
