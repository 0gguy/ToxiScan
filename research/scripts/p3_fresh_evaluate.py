"""Evaluates the frozen Model A export on the owner-collected fresh comments (spec section 19).

    .venv\\Scripts\\python.exe scripts\\p3_fresh_evaluate.py

Refuses to run until the templates in artifacts/phase3/fresh_data/ contain genuine collected comments
and three independent annotations per comment. Never simulates votes. Nothing is tuned on the result.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.phase3 import p3config as C  # noqa: E402


def fleiss_kappa(votes: np.ndarray) -> float:
    """votes: (n_items, n_annotators) of 0/1."""
    n, k = votes.shape
    counts = np.stack([(votes == 0).sum(1), (votes == 1).sum(1)], 1)
    p = counts.sum(0) / (n * k)
    P = ((counts ** 2).sum(1) - k) / (k * (k - 1))
    pe = (p ** 2).sum()
    return float((P.mean() - pe) / (1 - pe)) if pe < 1 else float("nan")


def check(com: pd.DataFrame, ann: pd.DataFrame) -> list[str]:
    errs = []
    if not 30 <= len(com) <= 40:
        errs.append(f"need 30-40 comments, found {len(com)}")
    if (com["status"] != "collected").any() or com["text"].str.strip().eq("").any():
        errs.append("some comments are pending or empty")
    if (com["public_comment_confirmed"] != "yes").any() or (com["personal_info_removed"] != "yes").any():
        errs.append("public/personal-info confirmations missing")
    if (ann["status"] != "annotated").any():
        errs.append("some annotations are pending")
    per = ann.groupby("comment_id").annotator_id.nunique()
    if set(per.index) != set(com.comment_id) or (per < 3).any():
        errs.append("every comment needs three independent annotators")
    for c in ["is_toxic"] + C.LABELS:
        if not ann[c].astype(str).isin(["0", "1"]).all():
            errs.append(f"column {c} must be 0/1 for every annotation")
    return errs


def main():
    com = pd.read_csv(C.FRESH / "fresh_comments_template.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    ann = pd.read_csv(C.FRESH / "fresh_annotations_template.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    errs = check(com, ann)
    if errs:
        print("[Not executed - fresh data pending]\n  " + "\n  ".join(errs))
        return 1
    from toxiscan.phase3.inference import ToxiScanA
    cols = ["is_toxic"] + C.LABELS
    wide = {c: ann.pivot(index="comment_id", columns="annotator_id", values=c).astype(int).loc[com.comment_id]
            for c in cols}
    maj = {c: (wide[c].values.sum(1) >= 2).astype(int) for c in cols}
    model = ToxiScanA.load()
    out = model.predict_batch(com["text"].tolist())
    pred_b = np.array([o["raw"]["is_toxic"] for o in out], int)
    res = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "n": int(len(com)),
           "fleiss_kappa_binary": fleiss_kappa(wide["is_toxic"].values),
           "binary_accuracy_vs_majority": float((pred_b == maj["is_toxic"]).mean()),
           "per_category": {}}
    for i, l in enumerate(C.LABELS):
        pl = np.array([o["raw"]["category_decisions"][l] for o in out], int)
        res["per_category"][l] = {"fleiss_kappa": fleiss_kappa(wide[l].values), "majority_positives": int(maj[l].sum()),
                                  "model_positives": int(pl.sum()), "agreement": float((pl == maj[l]).mean())}
    (C.FRESH / "fresh_evaluation.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
