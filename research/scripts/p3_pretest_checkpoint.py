"""Mandatory pre-test checkpoint (spec section 20). Freezes and verifies everything the single test
evaluation depends on, BEFORE any test row is read.

    .venv\\Scripts\\python.exe scripts\\p3_pretest_checkpoint.py

Writes configs/pretest_protocol.json and configs/frozen_candidates.json. The test script refuses to run
unless checkpoint_passed is true and every recorded hash still matches.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.phase2 import data as d2  # noqa: E402
from toxiscan.phase3 import analysis as A, io, p3config as C  # noqa: E402
from toxiscan.phase3.scoring import EnsembleScorer, P2BundleScorer, P3ClassicalScorer  # noqa: E402
from toxiscan.utils import sha256_file  # noqa: E402

PLAN = {"B3o": ["N1", "N2"], "B4cal": ["N1", "N2"], "B2a": ["N1", "N2"], "B3_matched": ["N1", "N2"],
        "XLMR": ["N1", "N2"], "B3n": [], "B3aug": ["N2"], "ENS": ["N2"]}
ROLES = {"B3o": "shortlist (frozen Phase 2 reference)", "B4cal": "shortlist; PROVISIONAL WINNER",
         "XLMR": "shortlist (frozen Phase 2 neural)", "B3n": "new candidate (experiment E)",
         "B3aug": "new candidate (experiment F)", "ENS": "bounded ensemble; REJECTED by rule s8, evaluated for research",
         "B3_matched": "ensemble member (FIT-only classical)", "B2a": "declared diagnostic reference"}


def rel(p: Path) -> str:
    return str(p.resolve().relative_to(ROOT)).replace("\\", "/")


def hashes(paths) -> dict:
    return {rel(p): sha256_file(p) for p in sorted(paths) if p.is_file()}


def main():
    code = list((ROOT / "src" / "toxiscan").rglob("*.py"))
    files = (code
             + [C.CONFIGS / f for f in ("DEV_PROTOCOL.md", "dev_protocol.json", "provisional_model_selection.json")]
             + [C.LOGS / "deviations.jsonl", C.LOGS / "decisions.jsonl", C.DICTIONARIES / "dict_full_train.json",
                ROOT / "scripts" / "p3_final_evaluate.py", ROOT / "scripts" / "p3_external_prepare.py",
                C.EXTERNAL / "external_candidates.csv", C.EXTERNAL / "label_compatibility.md",
                C.EXTERNAL / "provenance.json", C.PERTURBATIONS / "validation_perturbations.csv"]
             + list(C.METRICS.glob("dev_*.csv")))
    # ---- frozen candidates ---------------------------------------------------------------------------
    cands = {}
    for m, d in A.BUNDLES.items():
        fs = [p for p in d.rglob("*") if p.is_file()]
        cands[m] = {"bundle": rel(d), "role": ROLES[m], "files": hashes(fs)}
    # ensemble members' files are frozen through B3_matched and XLMR entries
    # ---- integrity + loading + reproduction of saved development predictions -----------------------
    val = d2.load_dev()[1].reset_index(drop=True).head(64)
    xl = P2BundleScorer(C.P2_MODELS / "xlmr_E0_pw-sqrt_s42", "cpu", fp32=True)
    ens_cfg = json.loads((C.MODELS / "ensemble_B3m_xlmr" / "ensemble_config.json").read_text())
    mk = {"B3o": lambda: P2BundleScorer(C.P2_MODELS / "classical_B3o"),
          "B4cal": lambda: P2BundleScorer(C.P2_MODELS / "classical_B4cal"),
          "B2a": lambda: P2BundleScorer(C.P2_MODELS / "classical_B2a"),
          "B3_matched": lambda: P2BundleScorer(C.P2_MODELS / "classical_B3_matched"),
          "XLMR": lambda: xl, "B3n": lambda: P3ClassicalScorer(C.MODELS / "classical_B3n"),
          "B3aug": lambda: P3ClassicalScorer(C.MODELS / "classical_B3aug"),
          "ENS": lambda: EnsembleScorer(P2BundleScorer(C.P2_MODELS / "classical_B3_matched"), xl, ens_cfg)}
    repro = {}
    for m, f in mk.items():
        sc = f()
        pb, pm = sc.proba(val[C.TEXT].tolist())
        saved = io.load_scores(C.PREDICTIONS / "dev_validation" / f"{m}__base.npz")
        d = max(float(np.abs(pb - saved["orig__pb"][:64]).max()), float(np.abs(pm - saved["orig__pm"][:64]).max()))
        tb, tm = A.thresholds(m)
        assert abs(tb - sc.t_bin) < 1e-12 and np.allclose(tm, sc.t_ml)
        tol = 1e-4 if m in ("XLMR", "ENS") else 1e-6        # saved XLM-R dev scores: GPU fp32 (float32 storage)
        repro[m] = {"max_abs_diff_vs_saved_dev_predictions": d, "tolerance": tol, "ok": d <= tol}
        print(m, repro[m], flush=True)
    ok = all(r["ok"] for r in repro.values())
    proto = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "statement": "Frozen before any access to the held-out test partition. Nothing below may change after test access.",
        "split": {"manifest_sha256": C.MANIFEST_SHA256 if hasattr(C, "MANIFEST_SHA256") else d2.verify_split()["manifest_sha256"],
                  "fingerprint": d2.verify_split()["fingerprint"], "sizes": C.EXPECTED_SIZES},
        "test_access": "single run via scripts/p3_final_evaluate.py; append-only ledger artifacts/phase3/final_test/test_access_ledger.jsonl; repeat access refused",
        "test_perturbations": "regenerated on test with the frozen generator (perturb.VERSION) and NAT clusters from dict_full_train.json; same conditions as validation (9 group x severity + 7 family-S2)",
        "test_condition_plan": PLAN,
        "normalisers": {"N1": "exact dictionary mapping", "N2": "N1 + unique-skeleton fuzzy match (Levenshtein <= 2); adopted by DEC-1",
                        "dictionary": "dict_full_train.json (training partition only)"},
        "precision": {"XLM-R": "CPU float32 for the test (GPU float32 used in development; max |dp| ~1e-5)", "classical": "CPU float64"},
        "seeds": {"global": C.SEED, "bootstrap": C.SEED, "n_boot": C.N_BOOT, "perturbation": "SHA-256 of (pair_id, group, severity, families, version)"},
        "metrics": {"primary": ["binary macro-F1", "multi-label macro-F1"],
                    "secondary": ["full binary/multi-label set", "Brier", "log loss", "ECE (15 bins)", "flips", "|dp|", "category changes"],
                    "robustness": "degradation A-B; relative (A-B)/A; recovery D-B; clean cost A-C; recovery fraction only if degradation>0, never clipped",
                    "cohort": "comments with >=1 realised modification per condition",
                    "uncertainty": "paired bootstrap over source comments, 2000 resamples, 95% percentile CI; 500-row source-block cluster bootstrap as sensitivity",
                    "primary_comparisons_holm": ["rel ML degradation B3o-XLMR SYN-S2", "rel ML degradation B3o-XLMR TYP-S2",
                                                 "N1 recovery B3o SYN-S2", "N1 recovery XLMR SYN-S2", "clean ML F1 B3n-B3o",
                                                 "clean ML F1 ENS-B3o"]},
        "selection_rule": "protocol s9 applied on development data only; provisional winner = B4cal. The test result is REPORTED and cannot change the winner, weights, thresholds, calibration, normaliser or ensemble weights.",
        "external_data": "binary-only exploratory evaluation of TB-OLID and Mendeley 58sff5bdxd with frozen thresholds; rows overlapping ToxiScan train/validation/test (exact, normalised, cosine>=0.90) or internally duplicated are excluded",
        "fresh_data": "templates only; pending owner collection and three independent annotators",
        "file_sha256": hashes(files),
        "reproduction_check_64_validation_rows": repro,
        "checkpoint_passed": ok,
    }
    frozen = {"timestamp": proto["timestamp"], "provisional_winner": "B4cal", "candidates": cands}
    (C.CONFIGS / "frozen_candidates.json").write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    (C.CONFIGS / "pretest_protocol.json").write_text(json.dumps(proto, indent=1, default=float), encoding="utf-8")
    print("checkpoint_passed:", ok, "| files hashed:", len(proto["file_sha256"]),
          "| model files:", sum(len(c["files"]) for c in cands.values()))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
