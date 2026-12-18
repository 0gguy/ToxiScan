r"""ToxiScan coordinated held-out evaluation (Model A saved outputs + Model B and Model C first held-out scoring). ONE SHOT.

    .venv\Scripts\python.exe scripts\coordinated_final_evaluate.py --operator "<name>"            # the authorised run
    .venv\Scripts\python.exe scripts\coordinated_final_evaluate.py --preflight-only                # metadata checks only

Refuses (exit code 2, no held-out content touched) unless ALL of the following hold:
  * artifacts/finalisation/coordinated_final/AUTHORISATION.json exists, written by the owner, matching
    the active AUTHORISATION_GUIDE_rev2.md (exact approval statement, scope, run id, dates, every hash);
  * readiness checkpoint status READY_FOR_OWNER_AUTHORISATION; evaluator manifest, protocol, candidate inventory,
    comparison and external plans, frozen Model B / Model C configurations, all pinned bundle / Model A files and the split
    manifest still have their frozen SHA-256; split fingerprint verified; frozen bundles re-hashed with their own functions;
  * Model A's original test ledger is intact (one started + one completed access), unchanged since the freeze;
  * no Model B / Model C final_test files exist; the coordinated ledger state is 'not_started'; no lock; empty output dir.

The 'evaluation_started' ledger record is appended BEFORE any held-out content is read. Failure policy rev2
(artifacts/finalisation/pretest/configs/failure_policy_rev2.json): internal failure -> 'evaluation_failed'; a recoverable external
data-contract failure after the verified 'internal_completed' boundary -> 'external_failed' + 'evaluation_completed_external_incomplete'
(NOT a success); integrity / security / unexpected failures -> 'evaluation_failed'. There is NO automatic restart in any outcome
(the ledger state and the lock both refuse a second launch).

Exit codes: 0 complete success | 2 refused (nothing accessed) | 3 internal complete, external INCOMPLETE | 1 failed (traceback).
This script supersedes scripts/model_b_final_evaluate.py and scripts/model_c_final_evaluate.py (which must not be run).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--operator", default="owner-authorised operator")
    ap.add_argument("--preflight-only", action="store_true", help="run the metadata guards and exit (no content access)")
    a = ap.parse_args()
    from toxiscan.finalisation.evaluator import guards as G
    from toxiscan.finalisation.evaluator import run as R
    from toxiscan.finalisation.evaluator.context import real_context
    ctx = real_context()
    errs, auth = G.preflight(ctx)
    if errs:
        print("REFUSED - coordinated held-out evaluation will not start:")
        for e in errs:
            print("  -", e)
        return 2
    if a.preflight_only:
        print("Preflight passed. No held-out content was accessed (--preflight-only).")
        return 0
    try:
        res = R.run(ctx, auth, operator=a.operator)
    except R.Refused as e:
        print("REFUSED - coordinated held-out evaluation will not start:", e)
        return 2
    if res["state"] == "completed":
        print(f"Coordinated evaluation COMPLETED (internal and external): run {res['run_id']}, {len(res['outputs'])} outputs, "
              f"{res['seconds']} s.")
        return 0
    print(f"INTERNAL EVALUATION COMPLETED AND VERIFIED; EXTERNAL EVALUATION INCOMPLETE ({res['external_evaluation']}) - this is "
          f"NOT a complete evaluation. Run {res['run_id']}; external dataset status: {res['external_datasets']}. "
          "See external_failures.json and the 'external_failed' ledger event. Do NOT relaunch: any external-only recovery needs a "
          "separate owner decision.")
    return 3


if __name__ == "__main__":
    sys.exit(main())
