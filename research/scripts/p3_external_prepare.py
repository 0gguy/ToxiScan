"""External dataset preparation (spec section 18), BEFORE any evaluation.

    .venv\\Scripts\\python.exe scripts\\p3_external_prepare.py

Writes artifacts/phase3/external/{provenance.json, label_compatibility.md, overlap_development.csv,
external_candidates.csv}. Overlap against ToxiScan TRAINING and VALIDATION only; overlap against the
test partition is computed inside the guarded final evaluation (scripts/p3_final_evaluate.py).
No model is run here.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.phase2 import data as d2  # noqa: E402
from toxiscan.phase3 import external as X, p3config as C  # noqa: E402
from toxiscan.utils import sha256_file  # noqa: E402

LABEL_NOTE = """# External label compatibility (written before any external evaluation)

ToxiScan `is_toxic` = 1 if ANY of nine categories is present: Vulgar, Religious-Hostility, Troll,
Insult, Loathe, Threat, Race, Sexual, Political-Chaos.

| Dataset | External label | Mapping | Compatibility |
|---|---|---|---|
| TB-OLID | offensive_gold O/N (OLID level A) | O -> 1, N -> 0 | Partial. "Offensive" covers insults, profanity, threats and targeted abuse; ToxiScan additionally counts trolling and political chaos, which annotators may mark not offensive. |
| Mendeley 58sff5bdxd | Hate Yes/No (types Sexual, Slang, Racial, Religious, Appearance, Others) | Yes -> 1, No -> 0 | Partial. "Hate" with Slang/Sexual/Appearance types is close to Vulgar/Sexual/Insult; Troll, Threat and Political-Chaos have no explicit counterpart. |

Decision (pre-declared): evaluate BINARY only, report as an exploratory external-validity check, never
as a replacement for the ToxiScan test result. No multi-label evaluation (category schemes differ).
Thresholds are the frozen ToxiScan thresholds; nothing is re-fitted on external data. Rows that overlap
ToxiScan (exact, normalised or near-duplicate, cosine >= 0.90) or that are duplicated / empty inside the
external set are excluded from the clean external set; counts are reported.
Expected effect of label mismatch: lower recall on ToxiScan-only categories is NOT necessarily a model
error, and external "hate" positives may be labelled differently in ToxiScan.
"""


def main():
    train, val = d2.load_dev()
    dev_texts = pd.concat([train[C.TEXT], val[C.TEXT]]).astype(str).tolist()
    prov = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "downloaded": "2026-12-04",
            "sources": {}, "rejected": X.REJECTED, "near_threshold": X.NEAR_THRESHOLD}
    frames, ov = [], []
    for name, meta in X.SOURCES.items():
        ext = X.load(name)
        files = {f: sha256_file(X.RAW / name / f) for f in meta["files"]}
        if "published_sha256" in meta:
            assert files[meta["files"][0]] == meta["published_sha256"], "download hash mismatch"
        o = X.overlap(ext, dev_texts, "toxiscan_dev")
        ext = ext.merge(o, on="ext_id")
        ext["internal_duplicate_or_empty"] = X.internal_duplicates(ext).values
        frames.append(ext)
        prov["sources"][name] = {**meta, "file_sha256": files, "n_rows": int(len(ext)),
                                 "positive_rate": float(ext.is_toxic_ext.mean()),
                                 "exact_overlap_dev": int(ext.exact_toxiscan_dev.sum()),
                                 "normalised_overlap_dev": int(ext.normalised_toxiscan_dev.sum()),
                                 "near_overlap_dev": int(ext.near_toxiscan_dev.sum()),
                                 "internal_duplicates_or_empty": int(ext.internal_duplicate_or_empty.sum())}
    allx = pd.concat(frames, ignore_index=True)
    # cross-dataset duplication (same comment in both external sets)
    keys = allx.groupby("norm_key").source.nunique()
    allx["in_both_external"] = allx.norm_key.map(keys).fillna(1).gt(1).values
    prov["cross_external_shared_normalised_texts"] = int((keys > 1).sum())
    allx.drop(columns=["text"]).to_csv(C.EXTERNAL / "overlap_development.csv", index=False, encoding="utf-8-sig")
    allx.drop(columns=["norm_key"]).to_csv(C.EXTERNAL / "external_candidates.csv", index=False, encoding="utf-8-sig")
    (C.EXTERNAL / "provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    (C.EXTERNAL / "label_compatibility.md").write_text(LABEL_NOTE, encoding="utf-8")
    print(json.dumps({k: {kk: v[kk] for kk in ("n_rows", "positive_rate", "exact_overlap_dev",
                                                 "normalised_overlap_dev", "near_overlap_dev",
                                                 "internal_duplicates_or_empty")}
                      for k, v in prov["sources"].items()}, indent=1))
    print("cross-external shared:", prov["cross_external_shared_normalised_texts"])


if __name__ == "__main__":
    main()
