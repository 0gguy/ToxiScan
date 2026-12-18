r"""GUARDED final held-out-test evaluator for Model B (coordinated B/C protocol only).

    NOT EXECUTED IN PROMPT 2. Running it requires a separately authorised coordinated Model B / Model C protocol.

All guards are checked BEFORE any data file is opened:
  1. artifacts/model_b/phase2/final_test/AUTHORISATION.json exists, names the coordinated B/C protocol, the owner's
     approval date and the frozen Model C configuration hash;
  2. every hash in configs/frozen_candidates.json still matches the bundles on disk;
  3. the split manifest SHA-256 matches;
  4. no Model B test ledger exists (single access);
Only then is the test partition loaded, scored once, and the ledger written.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.model_b.phase2 import cfg as C  # noqa: E402
from toxiscan.utils import sha256_file  # noqa: E402

AUTH = C.FINAL_TEST / "AUTHORISATION.json"
LEDGER = C.FINAL_TEST / "test_ledger.jsonl"


def guards() -> list[str]:
    errs = []
    if not AUTH.exists():
        errs.append(f"missing {AUTH.relative_to(ROOT)} (coordinated B/C protocol authorisation)")
    else:
        a = json.loads(AUTH.read_text(encoding="utf-8"))
        for k in ("coordinated_protocol", "owner_approval_date", "model_c_frozen_config_sha256"):
            if not a.get(k):
                errs.append(f"authorisation lacks '{k}'")
    if LEDGER.exists():
        errs.append("Model B test ledger already exists: the test partition may be scored only once")
    fz = C.CONFIGS / "frozen_candidates.json"
    if not fz.exists():
        errs.append("frozen_candidates.json missing")
        return errs
    from toxiscan.model_b.phase2 import valstages as VS
    f = json.loads(fz.read_text(encoding="utf-8"))
    for n, v in f["candidates"].items():
        if VS._bundle_hashes(n) != v["bundle_hashes"]:
            errs.append(f"bundle {n} changed after freeze")
    if sha256_file(ROOT / f["split"]["manifest"]) != f["split"]["manifest_sha256"]:
        errs.append("split manifest changed")
    return errs


def main():
    errs = guards()
    if errs:
        print("[REFUSED - final Model B evaluation not authorised]\n  " + "\n  ".join(errs))
        return 2
    raise SystemExit("Guards passed, but the scoring body is intentionally added only in the authorised coordinated "
                     "B/C prompt, after Model C is frozen. Nothing was read.")


if __name__ == "__main__":
    sys.exit(main())
