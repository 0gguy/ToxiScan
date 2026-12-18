"""Fresh genuinely-mixed-script data package (protocol section 21) + the guard used by scripts/model_c_fresh_evaluate.py.

Nothing is collected or annotated by the assistant. Target 40 public comments that NATURALLY mix Bangla script and romanised
Banglish (never converted from existing dataset comments); minimum viable sample = 24 comments with >= 12 toxic and >= 12
non-toxic after majority vote. Three independent annotators; individual votes kept; majority-vote ground truth; adjudication rule
for inconsistent binary/category majorities. A cross-project collection index prevents counting one comment in A, B and C.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import textprep as TP
from . import cfg as C
from .io import csv, save_json

TARGET, MIN_COMMENTS, MIN_PER_CLASS = 40, 24, 12
README = """# Fresh mixed-script evaluation data for Model C (PENDING - nothing collected, nothing annotated)

**Do not fill these files with AI-generated, translated or automatically converted text, and never simulate votes.**

## 1. Collect (`fresh_comments_template.csv`)
* Target **40** public comments that *naturally* mix Bangla script and romanised Banglish (e.g. `ভাই tumi ki bolcho 😂`).
  Minimum viable sample for the guarded evaluator: **24** comments with at least **12 toxic and 12 non-toxic** after majority vote.
* Several topics (politics, sport, entertainment, religion, everyday life) and several mixing styles (Bangla base with Banglish
  words, Banglish base with Bangla words, alternating sentences, emoji-rich).
* Keep the original spelling exactly. Remove personal information (`[NAME]`, `[PHONE]`, no profile links).
* Never copy from the ToxiScan dataset, the external datasets, or the Model A / Model B fresh packages. Before adding a comment,
  check `cross_project_collection_index.csv` and register the new comment there (project = C).
* Fill `source_platform`, `collection_date` (YYYY-MM-DD), `collector_id` (initials), `public_comment_confirmed` (yes/no),
  `personal_info_removed` (yes/no) and set `status` = `collected`.

## 2. Annotate (`fresh_annotations_template.csv`)
* Three annotators (A1, A2, A3) label every comment independently, without seeing any model output, using the ToxiScan label
  definitions (`artifacts/phase3/fresh_data/ANNOTATION_GUIDELINES.md`). `is_toxic` = 1 if any of the nine categories applies.
* Record `confidence_1to3` and notes; set `status` = `annotated`.

## 3. Majority vote and adjudication
* Binary ground truth = majority of the three `is_toxic` votes; each category = majority of its three votes.
* Inconsistent majorities: (a) binary toxic but no category has a majority -> category vector `unresolved` (kept for binary metrics,
  excluded from category metrics); (b) binary non-toxic but a category has a majority -> binary is set by the adjudicator
  (`adjudications.csv`), the original votes are kept unchanged.

## 4. Evaluation (owner authorisation required)
`scripts/model_c_fresh_evaluate.py` refuses to run on incomplete data or inadequate class support, scores the frozen export
`artifacts/model_c/phase2/export/modelC_v1` once (append-only ledger) and tunes nothing.
"""


def stage_fresh_package():
    C.FRESH.mkdir(parents=True, exist_ok=True)
    com = pd.DataFrame({"comment_id": [f"CFRESH-{i:03d}" for i in range(1, TARGET + 1)], "text_mixed": "", "mixing_style": "",
                        "topic": "", "source_platform": "", "collection_date": "", "collector_id": "", "public_comment_confirmed": "",
                        "personal_info_removed": "", "status": "pending_collection"})
    ann = pd.DataFrame([{"comment_id": c, "annotator_id": a, "is_toxic": "", **{l: "" for l in C.LABELS}, "confidence_1to3": "",
                         "notes": "", "status": "pending_annotation"} for c in com.comment_id for a in ("A1", "A2", "A3")])
    idx = pd.DataFrame({"project": [], "comment_id": [], "normalised_text_sha256": [], "source_platform": [], "collection_date": []})
    adj = pd.DataFrame({"comment_id": [], "issue": [], "decision": [], "adjudicator_id": [], "notes": []})
    csv(com, C.FRESH / "fresh_comments_template.csv", encoding="utf-8-sig")
    csv(ann, C.FRESH / "fresh_annotations_template.csv", encoding="utf-8-sig")
    csv(idx, C.FRESH / "cross_project_collection_index.csv", encoding="utf-8-sig")
    csv(adj, C.FRESH / "adjudications.csv", encoding="utf-8-sig")
    (C.FRESH / "README.md").write_text(README, encoding="utf-8")
    rep = {"target": TARGET, "minimum_viable": MIN_COMMENTS, "min_per_class": MIN_PER_CLASS, "status": "pending - nothing collected",
           "files": sorted(p.name for p in C.FRESH.iterdir())}
    save_json(rep, C.FRESH / "package_summary.json")
    return rep


def check(com: pd.DataFrame, ann: pd.DataFrame, a_index: set | None = None) -> list[str]:
    """Every refusal reason (empty list = data complete). Used by the guarded evaluator and the tests."""
    errs = []
    col = com[com.status == "collected"]
    if len(col) < MIN_COMMENTS:
        errs.append(f"need at least {MIN_COMMENTS} collected comments, found {len(col)}")
    if len(col) and col.text_mixed.astype(str).str.strip().eq("").any():
        errs.append("some collected comments are empty")
    if len(col) and ((col.public_comment_confirmed != "yes").any() or (col.personal_info_removed != "yes").any()):
        errs.append("public-availability / de-identification confirmations missing")
    if len(col):
        scripts = [TP.script_info(t)["script"] for t in col.text_mixed.astype(str)]
        n_mixed = sum(s == "mixed" for s in scripts)
        if n_mixed < 0.5 * len(col):
            errs.append(f"only {n_mixed}/{len(col)} collected comments are detected as mixed-script")
    if a_index is not None and len(col) and col.comment_id.isin(a_index).any():
        errs.append("some comments are already registered by another project (cross-project index)")
    a = ann[ann.comment_id.isin(col.comment_id)]
    if a.empty or (a.status != "annotated").any():
        errs.append("some annotations are pending")
    per = a.groupby("comment_id").annotator_id.nunique() if not a.empty else pd.Series(dtype=int)
    if len(col) and (set(per.index) != set(col.comment_id) or (per < 3).any()):
        errs.append("every comment needs three independent annotators")
    if not a.empty and not all(a[c].astype(str).isin(["0", "1"]).all() for c in ["is_toxic", *C.LABELS]):
        errs.append("every vote must be 0/1")
    if not errs:
        maj = a.groupby("comment_id").is_toxic.apply(lambda s: int(s.astype(int).sum() >= 2))
        if (maj == 1).sum() < MIN_PER_CLASS or (maj == 0).sum() < MIN_PER_CLASS:
            errs.append(f"need >= {MIN_PER_CLASS} toxic and >= {MIN_PER_CLASS} non-toxic after majority vote")
    return errs


def majority(ann: pd.DataFrame) -> pd.DataFrame:
    g = ann.groupby("comment_id")
    out = pd.DataFrame({"is_toxic": g.is_toxic.apply(lambda s: int(s.astype(int).sum() >= 2))})
    for l in C.LABELS:
        out[l] = g[l].apply(lambda s: int(s.astype(int).sum() >= 2))
    out["category_unresolved"] = (out.is_toxic == 1) & (out[C.LABELS].sum(axis=1) == 0)
    out["needs_adjudication"] = (out.is_toxic == 0) & (out[C.LABELS].sum(axis=1) > 0)
    return out
