r"""Evaluates the frozen Model B export on owner-collected fresh native-Bangla comments (Prompt 2 protocol s14).

    .venv\Scripts\python.exe scripts\model_b_fresh_evaluate.py

Refuses to run until artifacts/model_b/phase2/fresh_data/ holds genuine collected comments and three independent
annotations per comment (>= 12 toxic and >= 12 non-toxic after majority vote). Never simulates votes. Nothing is
tuned on the result; it may be run once (an append-only ledger refuses a second run).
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

from toxiscan.model_b import mb_config as C1  # noqa: E402
from toxiscan.model_b.phase2 import cfg as C  # noqa: E402

LEDGER = C.FRESH / "fresh_evaluation_ledger.jsonl"


def fleiss_kappa(votes: np.ndarray) -> float:
    n, k = votes.shape
    counts = np.stack([(votes == 0).sum(1), (votes == 1).sum(1)], 1)
    p = counts.sum(0) / (n * k)
    P = ((counts ** 2).sum(1) - k) / (k * (k - 1))
    pe = (p ** 2).sum()
    return float((P.mean() - pe) / (1 - pe)) if pe < 1 else float("nan")


def check(com: pd.DataFrame, ann: pd.DataFrame) -> list[str]:
    errs = []
    n_col = int((com.status == "collected").sum())
    if n_col < 24:
        errs.append(f"need at least 24 collected comments, found {n_col}")
    com = com[com.status == "collected"] if n_col else com
    if (com["status"] != "collected").any() or com["text_bangla"].str.strip().eq("").any():
        errs.append("some comments are pending or empty")
    if (com["public_comment_confirmed"] != "yes").any() or (com["personal_info_removed"] != "yes").any():
        errs.append("public-availability / de-identification confirmations missing")
    a = ann[ann.comment_id.isin(com.comment_id)]
    if a.empty or (a["status"] != "annotated").any():
        errs.append("some annotations are pending")
    per = a.groupby("comment_id").annotator_id.nunique() if not a.empty else pd.Series(dtype=int)
    if set(per.index) != set(com.comment_id) or (per < 3).any():
        errs.append("every comment needs three independent annotators")
    for c in ["is_toxic"] + C1.LABELS:
        if not a[c].astype(str).isin(["0", "1"]).all() or a.empty:
            errs.append(f"column {c} must be 0/1 for every annotation")
            break
    if not errs:
        maj = a.groupby("comment_id").is_toxic.apply(lambda s: int((s.astype(int)).sum() >= 2))
        if (maj == 1).sum() < 12 or (maj == 0).sum() < 12:
            errs.append(f"need >= 12 toxic and >= 12 non-toxic after majority vote (found {(maj == 1).sum()}/{(maj == 0).sum()})")
    if LEDGER.exists():
        errs.append("fresh evaluation already run once (ledger exists); refusing a second run")
    return errs


def main():
    com = pd.read_csv(C.FRESH / "fresh_comments_template.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    ann = pd.read_csv(C.FRESH / "fresh_annotations_template.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    errs = check(com, ann)
    if errs:
        print("[Not executed - fresh data pending]\n  " + "\n  ".join(errs))
        return 1
    com = com[com.status == "collected"].reset_index(drop=True)
    from toxiscan.model_b.phase2.export_runtime import ToxiScanB
    cols = ["is_toxic"] + C1.LABELS
    wide = {c: ann.pivot(index="comment_id", columns="annotator_id", values=c).astype(int).loc[com.comment_id] for c in cols}
    maj = {c: (wide[c].values.sum(1) >= 2).astype(int) for c in cols}
    cat_any = np.stack([maj[l] for l in C1.LABELS], 1).sum(1) > 0
    unresolved = (maj["is_toxic"] == 1) & ~cat_any
    model = ToxiScanB()
    out = model.predict(com["text_bangla"].tolist())
    pb = np.array([o["binary"]["is_toxic"] if o["status"] == "ok" else -1 for o in out])
    res = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "n": int(len(com)), "n_unresolved_categories": int(unresolved.sum()),
           "fleiss_kappa_binary": fleiss_kappa(wide["is_toxic"].values),
           "binary_accuracy_vs_majority": float((pb == maj["is_toxic"]).mean()), "per_category": {}}
    keep = ~unresolved
    for l in C1.LABELS:
        pl = np.array([o["categories"][l]["decision"] if o["status"] == "ok" else -1 for o in out])
        res["per_category"][l] = {"fleiss_kappa": fleiss_kappa(wide[l].values[keep]), "majority_positives": int(maj[l][keep].sum()),
                                  "model_positives": int((pl[keep] == 1).sum()), "agreement": float((pl[keep] == maj[l][keep]).mean())}
    (C.FRESH / "fresh_evaluation.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": res["timestamp"], "n": res["n"], "model": model.version}) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
