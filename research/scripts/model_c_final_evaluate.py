r"""GUARDED final held-out-test evaluator for Model C (coordinated B/C protocol only).

    NOT EXECUTED IN PROMPT 2. The scoring body is intentionally NOT implemented: it is added only in the separately authorised
    coordinated Model B / Model C prompt.

All guards are checked BEFORE any data file is opened (toxiscan.model_c.phase2.freeze.guards):
  1. artifacts/model_c/phase2/final_test/AUTHORISATION.json exists (created by the owner), names the coordinated protocol, the
     approval date and the Model B and Model C frozen-configuration hashes;
  2. every hash in configs/frozen_candidates.json still matches the bundles on disk;
  3. the split manifest SHA-256 matches;
  4. no Model C test ledger exists (single access).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from toxiscan.model_c.phase2.freeze import guards  # noqa: E402


def main():
    errs = guards()
    if errs:
        print("[REFUSED - final Model C evaluation not authorised]\n  " + "\n  ".join(errs))
        return 2
    raise SystemExit("Guards passed, but the scoring body is intentionally added only in the authorised coordinated B/C prompt. "
                     "Nothing was read.")


if __name__ == "__main__":
    sys.exit(main())
