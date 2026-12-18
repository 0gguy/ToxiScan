"""Builds the frozen training-only dictionary, the per-fold dictionaries, the validation (development)
perturbation benchmark and the human linguistic-review export.

    .venv\\Scripts\\python.exe scripts\\p3_build_benchmark.py

Never reads test text. The validation partition is development data in Phase 3.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan import baselines as bs  # noqa: E402
from toxiscan.phase2 import data as d2  # noqa: E402
from toxiscan.phase3 import dictionary as D, p3config as C, perturb as P  # noqa: E402
from toxiscan.phase3.normalise import Normaliser  # noqa: E402


def main():
    for p in C.ALL_DIRS:
        p.mkdir(parents=True, exist_ok=True)
    train, val = d2.load_dev()
    # ---- dictionaries ---------------------------------------------------------------------
    full = D.build(train)
    h = D.save(full, C.DICTIONARIES / "dict_full_train.json", C.DICTIONARIES / "dict_full_train_records.csv")
    folds = bs.cv_folds(train)
    fold_meta = {}
    for k in range(5):
        dk = D.build(train[folds != k])
        fold_meta[k] = {"sha256": D.save(dk, C.DICTIONARIES / f"dict_fold{k}.json"), "n_mappings": len(dk["mapping"]),
                        "n_rows": dk["n_rows"]}
    json.dump({"full_train": {"sha256": h, "n_mappings": len(full["mapping"]), "n_canonical": len(full["canonical_forms"]),
                              "n_rows": full["n_rows"], "n_aligned_rows": full["n_aligned_rows"]},
               "folds": fold_meta, "dictionary_version": D.VERSION},
              open(C.DICTIONARIES / "dictionary_manifest.json", "w"), indent=1)
    # ---- validation perturbation benchmark --------------------------------------------------
    pt = P.Perturber(D.clusters_from(full))
    bench = P.generate(val, pt)
    bench = bench.merge(val[["pair_id", "is_toxic"]], on="pair_id")
    bench.to_csv(C.PERTURBATIONS / "validation_perturbations.csv", index=False, encoding="utf-8-sig")
    cov = (bench.groupby(["condition", "status"]).size().unstack(fill_value=0)
           .assign(n=lambda x: x.sum(axis=1)))
    cov["share_modified"] = (cov.get("complete", 0) + cov.get("partial", 0)) / cov["n"]
    mod = bench[bench.status != "unchanged"]
    cov = cov.join(mod.groupby("condition").agg(mean_modified_tokens=("n_modified_tokens", "mean"),
                                                mean_norm_edit=("norm_edit_distance", "mean"),
                                                mean_char_edit=("char_edit_distance", "mean")))
    cov.to_csv(C.PERTURBATIONS / "validation_perturbation_coverage.csv", encoding="utf-8-sig")
    print(cov.round(3).to_string())
    # ---- human review export (development comments only) -----------------------------------
    rng = np.random.default_rng(C.SEED)
    parts = []
    for cond, g in mod.groupby("condition"):
        n = 8 if not cond.startswith("FAM-") else 6
        for tox in (0, 1):
            gg = g[g.is_toxic == tox]
            parts.append(gg.iloc[rng.permutation(len(gg))[: n // 2]])
    rev = pd.concat(parts)
    lab = val.set_index("pair_id")[C.LABELS]
    rev = rev.assign(gold_binary=rev.is_toxic,
                     gold_categories=rev.pair_id.map(lambda p: "|".join(l for l in C.LABELS if lab.loc[p, l] == 1)))
    rev = rev.sample(frac=1, random_state=C.SEED).reset_index(drop=True)
    rev.insert(0, "review_id", [f"R{i:03d}" for i in range(len(rev))])
    cols = ["review_id", "condition", "group", "severity", "families_applied", "edits", "original", "perturbed",
            "gold_binary", "gold_categories"]
    out = rev[cols].copy()
    for c in ("meaning_preserved", "toxicity_preserved", "categories_preserved", "naturalness_1to5",
              "reviewer_id", "reviewer_notes"):
        out[c] = ""
    out.to_csv(C.REVIEW / "perturbation_review_sheet.csv", index=False, encoding="utf-8-sig")
    print("review rows", len(out))


if __name__ == "__main__":
    main()
