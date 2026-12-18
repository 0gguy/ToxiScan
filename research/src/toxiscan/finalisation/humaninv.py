"""§16 Human-review readiness inventory. Counts rows and FILLED reviewer-response cells only; no text is copied or printed.
Nothing is simulated: empty response columns are reported as pending."""
from __future__ import annotations

import json
import time

import pandas as pd

from . import cfg as F

SHEETS = {
    "model_a_perturbation_review": ("artifacts/phase3/review/perturbation_review_sheet.csv",
                                    ["meaning_preserved", "toxicity_preserved", "categories_preserved", "naturalness_1to5", "reviewer_id"]),
    "model_a_fresh_comments": ("artifacts/phase3/fresh_data/fresh_comments_template.csv", None),
    "model_a_fresh_annotations": ("artifacts/phase3/fresh_data/fresh_annotations_template.csv", None),
    "model_b_perturbation_review": ("artifacts/model_b/phase2/review/perturbation_review_sheet.csv",
                                    ["meaning_preserved", "plausible_real_world_spelling", "toxicity_preserved", "categories_preserved",
                                     "naturalness_1to5", "reviewer_id"]),
    "model_b_counterfactual_review": ("artifacts/model_b/phase2/review/counterfactual_review_sheet.csv",
                                      ["grammatical_yes_no", "meaning_matches_reference_yes_no", "expected_toxic_agree_yes_no", "reviewer_id"]),
    "model_b_troll_loathe_insult": ("artifacts/model_b/phase2/review/troll_loathe_insult_sheet.csv",
                                    ["reviewer_troll", "reviewer_loathe", "reviewer_insult", "label_boundary_clear_yes_no", "reviewer_id"]),
    "model_b_fresh_comments": ("artifacts/model_b/phase2/fresh_data/fresh_comments_template.csv", None),
    "model_b_fresh_annotations": ("artifacts/model_b/phase2/fresh_data/fresh_annotations_template.csv", None),
    "model_c_reviewer_R1": ("artifacts/model_c/phase2/review/reviewer_R1_sheet.csv",
                            ["meaning_preserved", "toxicity_preserved", "categories_preserved", "naturalness_1to5", "reviewer_pseudonym"]),
    "model_c_reviewer_R2": ("artifacts/model_c/phase2/review/reviewer_R2_sheet.csv",
                            ["meaning_preserved", "toxicity_preserved", "categories_preserved", "naturalness_1to5", "reviewer_pseudonym"]),
    "model_c_adjudication_R3": ("artifacts/model_c/phase2/review/adjudication_R3_sheet.csv",
                                ["meaning_preserved_final", "toxicity_preserved_final", "categories_preserved_final"]),
    "model_c_reuse_index": ("artifacts/model_c/phase2/review/banglish_bangla_reuse_index.csv", None),
    "model_c_reviewer_KEY": ("artifacts/model_c/phase2/review/mixed_review_KEY_do_not_share_with_reviewers.csv", None),
    "model_c_fresh_comments": ("artifacts/model_c/phase2/fresh_data/fresh_comments_template.csv", None),
    "model_c_fresh_annotations": ("artifacts/model_c/phase2/fresh_data/fresh_annotations_template.csv", None),
    "model_c_fresh_adjudications": ("artifacts/model_c/phase2/fresh_data/adjudications.csv", None),
}
ID_COLS = {"reviewer_id", "reviewer_pseudonym", "annotator_id", "collector_id"}
FRESH_RESPONSE = {"comments": ["collection_date", "collector_id", "public_comment_confirmed"],
                  "annotations": ["annotator_id", "is_toxic"]}


def _sheet(rel, resp):
    p = F.ROOT / rel
    if not p.exists():
        return {"path": rel, "exists": False}
    d = pd.read_csv(p, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    if resp is None:
        kind = "comments" if "comments" in rel else "annotations" if "annotations" in rel else None
        resp = [c for c in FRESH_RESPONSE.get(kind, []) if c in d.columns]
        if "text_bangla" in d.columns or "text_mixed" in d.columns:
            resp = resp + [c for c in ("text_bangla", "text_mixed") if c in d.columns]
    resp = [c for c in resp if c in d.columns]
    filled = {c: int((d[c].str.strip() != "").sum()) for c in resp}
    ids = {c for c in resp if c in ID_COLS}            # pre-assigned pseudonyms (A1-A3, R1, R2) are not responses
    answered = {c: v for c, v in filled.items() if c not in ids}
    status = sorted(d["status"].unique().tolist()) if "status" in d.columns else None
    return {"path": rel, "exists": True, "rows": len(d), "response_columns": resp, "filled_cells": filled,
            "pre_assigned_id_columns": sorted(ids), "any_response_filled": any(v > 0 for v in answered.values()), "status_values": status,
            "sha256": F_sha(p)}


def F_sha(p):
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stage_inventory() -> dict:
    F.ensure_dirs()
    inv = {k: _sheet(*v) for k, v in SHEETS.items()}
    summ = {}
    for f in ("artifacts/model_c/phase2/review/review_package_summary.json", "artifacts/model_c/phase2/fresh_data/package_summary.json"):
        p = F.ROOT / f
        if p.exists():
            summ[f] = json.loads(p.read_text(encoding="utf-8"))
    any_done = any(v.get("any_response_filled") and not k.endswith(("KEY", "reuse_index")) for k, v in inv.items())
    plan = {
        "perturbation_validity": {
            "model_a_banglish_rows": inv["model_a_perturbation_review"].get("rows"),
            "model_b_bangla_rows": inv["model_b_perturbation_review"].get("rows"),
            "model_c_new_mixed_rows": inv["model_c_reviewer_R1"].get("rows"),
            "model_c_reuses": "60 Model A Banglish + 60 Model B Bangla rows via banglish_bangla_reuse_index.csv (no duplicate collection)",
            "reviewers": "R1 + R2 independent; R3 adjudicates disagreements; KEY file never shared with reviewers",
            "reported_after_review": ["meaning / toxicity / category preservation rates with Wilson 95% CIs", "Cohen's kappa R1 vs R2",
                                      "naturalness median", "share of perturbations judged invalid -> robustness results re-read"]},
        "fresh_data": {"target_per_script_group": 40, "script_groups": ["Banglish (Model A package)", "Bangla (Model B package)",
                                                                         "mixed (Model C package)"],
                       "minimum_viable_per_group": 24, "annotators_per_comment": 3, "min_per_class": 12,
                       "cross_project_duplicate_check": "artifacts/model_c/phase2/fresh_data/cross_project_collection_index.csv "
                                                        "(normalised SHA-256, before annotation)",
                       "overlap_check_against_toxiscan": "exact / normalised / char TF-IDF cosine >= 0.90 vs all 10,234 pairs",
                       "use": "one-shot descriptive check of the selected models after the held-out run; never used for selection"},
        "status": "complete" if any_done else "PENDING - no human review or fresh annotation has been performed; nothing simulated",
        "independent_of_held_out_run": True}
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "sheets": inv, "package_summaries": summ, "plan": plan}
    (F.EVIDENCE / "human_review_inventory.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"status": plan["status"], "rows": {k: v.get("rows") for k, v in inv.items()},
            "any_filled": {k: v.get("any_response_filled") for k, v in inv.items()}}
