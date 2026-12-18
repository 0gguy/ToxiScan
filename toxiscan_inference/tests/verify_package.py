"""Verify this package against PACKAGE_MANIFEST.json (SHA-256 of every file). No model is loaded; no network.

    python -I tests/verify_package.py                 # all three models
    python -I tests/verify_package.py --models A C    # Model B's bundle is skipped (e.g. its Git LFS weights were not downloaded)

Detects Git LFS *pointer files* (weights not downloaded) and reports them with the fix (`git lfs pull`).
Exit code 0 only if every checked file matches.
"""
import argparse, hashlib, json, sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
BUNDLE_PREFIX = {"A": "artifacts/phase3/export/", "B": "artifacts/model_b/", "C": "artifacts/model_c/"}
ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="*", default=["A", "B", "C"], choices=["A", "B", "C"])
a = ap.parse_args()
skip = tuple(p for m, p in BUNDLE_PREFIX.items() if m not in a.models)
man = json.loads((PKG / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
volatile = {"tests/smoke_test_results.json"}          # rewritten by every smoke-test run
missing, mismatch, pointers, checked = [], [], [], 0
for rel, h in man["files"].items():
    if rel.startswith(skip) or rel in volatile:
        continue
    p = PKG / rel
    if not p.is_file():
        missing.append(rel)
        continue
    b = p.read_bytes()
    checked += 1
    if hashlib.sha256(b).hexdigest() != h:
        (pointers if b.startswith(b"version https://git-lfs.github.com/spec/") else mismatch).append(rel)
for name, lst in (("missing", missing), ("Git LFS pointer instead of content (run: git lfs pull)", pointers), ("checksum mismatch", mismatch)):
    for r in lst:
        print(f"FAIL {name}: {r}")
ok = not (missing or mismatch or pointers)
print(f"{'OK' if ok else 'FAILED'}: {checked} files checked for models {a.models}" + (f"; skipped bundles {list(skip)}" if skip else ""))
if mismatch:
    print("Hint: a mismatch in text files usually means Git converted line endings; the repository's .gitattributes marks "
          "toxiscan_inference/** as -text to prevent this. Make a fresh clone with that .gitattributes in place "
          "and ask the project owner if it persists. Do not edit or re-save files under toxiscan_inference/.")
sys.exit(0 if ok else 1)
