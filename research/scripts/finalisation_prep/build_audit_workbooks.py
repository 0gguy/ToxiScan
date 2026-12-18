"""Prompt 3A section 3/8: build FRESH_COLLECTION_AUDIT.xlsx (coordinator-only, NO comment text), FRESH_SOURCE_VERIFICATION.xlsx
(collector-facing, contains the supplied text and source reference, verification fields blank) and FRESH_COLLECTION_REMAINING_TASKS.md.
Reads preparation/data + ADMIN_PRIVATE outputs of fresh_audit.py only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_common as P  # noqa: E402

PREP, ADMIN, DATA = P.PREP, P.PREP / "ADMIN_PRIVATE", P.PREP / "data"


def add_dv(ws, col_letter, formula, n_rows, first=2):
    dv = DataValidation(type="list", formula1=formula, allow_blank=True, showErrorMessage=True,
                        errorTitle="Invalid value", error="Choose a value from the list.")
    ws.add_data_validation(dv)
    dv.add(f"{col_letter}{first}:{col_letter}{first + n_rows - 1}")


def main() -> int:
    master = pd.read_csv(ADMIN / "fresh_pool_master_PRIVATE.csv", encoding="utf-8-sig", keep_default_na=False)
    adequacy = pd.read_csv(DATA / "fresh_collection_adequacy.csv", encoding="utf-8-sig", keep_default_na=False)
    pairs = pd.read_csv(DATA / "fresh_pool_pairwise_near_duplicates.csv", encoding="utf-8-sig") if (DATA / "fresh_pool_pairwise_near_duplicates.csv").stat().st_size > 5 else pd.DataFrame()
    summ = json.loads((DATA / "fresh_audit_summary.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------------------- FRESH_COLLECTION_AUDIT.xlsx
    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    lines = [
        "FRESH COLLECTION AUDIT (coordinator-only; contains NO comment text)",
        "Status: PREPARATION ARTIFACT. Nothing here is annotated, verified or evaluation-ready.",
        "Inputs: fresh_bangla_cleaned.xlsx, fresh_banglish_cleaned.xlsx, fresh_mixed_script_cleaned.xlsx (read-only; byte-identical after the audit).",
        "Method: scripts/finalisation_prep/fresh_audit.py. Overlap screening re-uses the frozen exact / normalised / char 3-5 TF-IDF cosine >= 0.90 procedure.",
        "Script evidence is heuristic and is NOT proof of language or authorship. Confirmed eligible = 0 for every script until source verification and human script confirmation are done.",
        "Overlap checks establish only that no surface-text (character n-gram) match was found against the listed local reference sets. They cannot establish absence of paraphrase, translation or transliteration overlap (NOT EXECUTED: no offline transliteration utility exists in the project).",
        "Collector provisional/original labels are counted only; they are never copied, shown to reviewers, or used for selection.",
        "Provenance: the Banglish and Bangla workbooks disclose Claude-in-Chrome assisted collection; genuine origin and verbatim transcription are unverified for all three pools.",
    ]
    for i, t in enumerate(lines, 1):
        P.put_text(ws, i, 1, t, bold=(i == 1))
    ws.column_dimensions["A"].width = 150

    ws = wb.create_sheet("Adequacy")
    P.write_table(ws, adequacy, widths={"topic_distribution": 55, "platform_distribution": 40, "source_class_counts": 45})

    ws = wb.create_sheet("PerComment_NoText")
    cols = ["comment_id", "pool", "intended_script", "topic", "source_platform", "source_class", "video_id", "collector_id", "script_class_auto", "script_status",
            "script_reason", "n_tokens", "n_bn_tokens", "n_latin_tokens", "n_latin_tokens_ge2_nonacronym", "n_latin_acronym_tokens", "n_mixed_tokens",
            "bn_letters", "latin_letters", "share_bengali_letters", "n_emoji", "n_digits", "n_chars", "n_lines", "roman_bn_function_hits", "en_function_hits",
            "starts_formula_char", "has_control_chars", "has_zero_width", "not_nfc", "multiline", "has_phone_like", "has_email", "has_url", "has_at_mention",
            "has_address_keyword", "possible_name_tokens", "collector_private_flag", "privacy_review_needed", "privacy_hold_from_reviewers",
            "max_pool_cosine"] + [c for c in master.columns if c.startswith("ov_") and c.endswith(("_exact", "_norm", "_cos", "_near", "_possible"))] + \
           ["screen_status", "include_in_reviewer_workbooks_by_default", "confirmed_eligible", "pending_source_verification", "provenance_status",
            "collection_method_statement", "collector_status", "collector_audit_notes"]
    P.write_table(ws, master[cols].astype(object), widths={"script_reason": 60, "provenance_status": 60, "collection_method_statement": 60, "collector_audit_notes": 70})

    ws = wb.create_sheet("Overlap_Summary")
    ov = pd.DataFrame([{"reference_set": k, **{kk: vv for kk, vv in v.items() if kk != "by_pool"}, **{f"any_overlap_{p}": n for p, n in v["by_pool"].items()}}
                       for k, v in summ["overlap"].items()])
    P.write_table(ws, ov)
    ws = wb.create_sheet("Pairwise_Pool_Similarity")
    P.write_table(ws, pairs if len(pairs) else pd.DataFrame({"result": ["no comment pair among the 138 pooled comments reached char TF-IDF cosine >= 0.80"]}))
    ws = wb.create_sheet("Integrity_Privacy")
    flat = []
    for k in ("integrity", "privacy", "within_pool"):
        for kk, vv in summ[k].items():
            flat.append({"group": k, "check": kk, "count": vv})
    for p, w in summ["workbooks"].items():
        flat.append({"group": "workbook", "check": f"{p}: sha256", "count": w["sha256"]})
        flat.append({"group": "workbook", "check": f"{p}: formula cells / provisional-label cells filled / excluded rows in audit sheet",
                     "count": f"{w['formula_cells']} / {w['provisional_label_cells_filled']} / {w['excluded_rows_in_audit']}"})
    P.write_table(ws, pd.DataFrame(flat), widths={"check": 80, "count": 70})
    wb.save(PREP / "FRESH_COLLECTION_AUDIT.xlsx")

    # ------------------------------------------------------------------------------- FRESH_SOURCE_VERIFICATION.xlsx
    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    ins = [
        "SOURCE VERIFICATION SHEET (collectors only). CONTAINS RAW COMMENT TEXT: do not publish, post or forward.",
        "CONTENT WARNING: the comments may contain abusive, obscene, hateful or sexual language. You may skip distressing items and tell the coordinator.",
        "Purpose: confirm that each comment really exists publicly, was copied verbatim, and that no private information remains. Nothing here is a toxicity label.",
        "1. Open the video/post in `source_reference_supplied` yourself (manual browsing; no scraping, no private accounts, no logging in to see hidden content).",
        "2. Find the comment. Paste a comment-level link (for YouTube: the comment's own link, `&lc=...`) or describe where it is in `comment_permalink_or_location`.",
        "3. `comment_found_verbatim`: yes / no / not_found. `text_matches_exactly`: yes only if the supplied text is character-for-character what is shown (including spelling and emoji).",
        "4. If the comment cannot be found or the text differs, do NOT fix it. Mark `not_found` / `no` and describe the difference in `notes`. Never invent a source or rewrite a comment.",
        "5. Generic homepage links (www.facebook.com, www.youtube.com, www.instagram.com) are NOT evidence of a specific source. Replace them with the real public post/video link in `verified_specific_url`.",
        "6. `personal_info_present`: yes if you see a phone number, e-mail, address, @handle, profile name or a named PRIVATE person. Describe any change you propose in `redaction_proposed` (e.g. replace the name with [NAME]). Do not edit the comment yourself in the audit files; the coordinator applies agreed redactions and records them.",
        "7. Fill `verified_by` (your initials) and `verification_date` (YYYY-MM-DD). Leave a cell empty if you have not checked it. An empty cell means NOT CHECKED.",
        "8. Save as FRESH_SOURCE_VERIFICATION_<your initials>.xlsx and return it to the coordinator. Do not change the shaded-free (locked) columns.",
        "Verification status after your work is 'collector-confirmed' only; independent verification by a second person is a separate step.",
    ]
    for i, t in enumerate(ins, 1):
        P.put_text(ws, i, 1, t, bold=(i == 1))
    ws.column_dimensions["A"].width = 160
    inputs = ["verified_specific_url", "comment_permalink_or_location", "comment_found_verbatim", "text_matches_exactly", "public_at_collection",
              "still_available", "personal_info_present", "redaction_proposed", "verified_by", "verification_date", "notes"]
    for pool, who in (("banglish", "M1"), ("bangla", "M2"), ("mixed", "M3")):
        g = master[master.pool == pool]
        df = pd.DataFrame({"comment_id": g.comment_id, "collector_id": g.collector_id, "source_platform": g.source_platform,
                           "source_reference_supplied": g.source_reference, "source_class": g.source_class,
                           "audit_flag_for_collector": [("PRIVACY: possible private person/tag - verify and propose redaction" if pf else "") +
                                                        ("; SCRIPT: confirm eligibility" if s == "NEEDS_HUMAN_SCRIPT_CHECK" else "")
                                                        for pf, s in zip(g.collector_private_flag, g.script_status)],
                           "comment_text_for_locating": g.text})
        for c in inputs:
            df[c] = None
        ws = wb.create_sheet(f"{pool}_{who}")
        P.write_table(ws, df, widths={"comment_text_for_locating": 70, "source_reference_supplied": 55, "audit_flag_for_collector": 40, "notes": 40,
                                       "redaction_proposed": 35, "comment_permalink_or_location": 40, "verified_specific_url": 45}, input_cols=inputs)
        n, hdr = len(df), list(df.columns)
        from openpyxl.utils import get_column_letter
        for c in ("comment_found_verbatim",):
            add_dv(ws, get_column_letter(hdr.index(c) + 1), '"yes,no,not_found"', n)
        for c in ("text_matches_exactly", "public_at_collection", "still_available"):
            add_dv(ws, get_column_letter(hdr.index(c) + 1), '"yes,no,unsure"', n)
        add_dv(ws, get_column_letter(hdr.index("personal_info_present") + 1), '"yes,no,unsure"', n)
    wb.save(PREP / "FRESH_SOURCE_VERIFICATION.xlsx")

    # ------------------------------------------------------------------------------- remaining-tasks note
    a = {r["pool"]: r for r in adequacy.to_dict("records")}
    s = summ
    md = f"""# Fresh collection: remaining tasks (PREPARATION STATUS)

**Status: PENDING HUMAN REVIEW.** No comment has been verified or annotated. These counts come from automatic screening only
(`data/fresh_collection_adequacy.csv`, `data/fresh_audit_summary.json`). Do not describe any pool as final, verified or evaluation-ready.

## 1. Where the pools stand

| Script | Candidates | Provisionally eligible | Pending script check | Ineligible | Duplicate / overlap exclusions | Confirmed eligible | Held from reviewer files (privacy) | Target |
|---|---|---|---|---|---|---|---|---|
| Banglish | {a['banglish']['original_candidate_count']} | {a['banglish']['provisionally_eligible']} | {a['banglish']['pending_script_verification']} | {a['banglish']['ineligible']} | {a['banglish']['duplicate_or_overlap_exclusions']} | 0 | {a['banglish']['held_out_of_reviewer_files']} | 40 |
| Native Bangla | {a['bangla']['original_candidate_count']} | {a['bangla']['provisionally_eligible']} | {a['bangla']['pending_script_verification']} | {a['bangla']['ineligible']} | {a['bangla']['duplicate_or_overlap_exclusions']} | 0 | {a['bangla']['held_out_of_reviewer_files']} | 40 |
| Mixed-script | {a['mixed']['original_candidate_count']} | {a['mixed']['provisionally_eligible']} | {a['mixed']['pending_script_verification']} | {a['mixed']['ineligible']} | {a['mixed']['duplicate_or_overlap_exclusions']} | 0 | {a['mixed']['held_out_of_reviewer_files']} | 40 |
| **Total** | {len(master)} | {sum(a[k]['provisionally_eligible'] for k in a)} | {sum(a[k]['pending_script_verification'] for k in a)} | 0 | 0 | 0 | {sum(a[k]['held_out_of_reviewer_files'] for k in a)} | 120 |

"Confirmed eligible" is 0 everywhere: confirmation needs (a) comment-level source verification and (b) human script confirmation, and neither has happened.

## 2. How many more genuine comments are needed

The class balance (20 toxic / 20 non-toxic per script) is unknown until three people annotate, and some candidates will fail source or script verification.
So there are two numbers:

| Script | Minimum additional (best case: every pending item passes) | Recommended additional (reach a 60-comment pool; pending items counted at 50%) |
|---|---|---|
| Banglish | {a['banglish']['min_additional_needed_best_case']} | {a['banglish']['recommended_additional_to_reach_pool_60']} |
| Native Bangla | {a['bangla']['min_additional_needed_best_case']} | {a['bangla']['recommended_additional_to_reach_pool_60']} |
| Mixed-script | {a['mixed']['min_additional_needed_best_case']} (assumes the 3 privacy-held rows are resolved by redaction; otherwise 5) | {a['mixed']['recommended_additional_to_reach_pool_60']} |

The 60-comment pool is a planning rule (1.5 x the target) so the final 40 can be chosen with a predeclared rule from a reserve, not a recommendation to lower any standard.
It is possible that a class (toxic or non-toxic) will still be short after annotation: collect more of the short class then. Never relabel or edit comments to fix balance.

## 3. Tasks by person

**M1 (Banglish, {a['banglish']['original_candidate_count']} comments).**
1. Verify every comment at comment level (see `FRESH_SOURCE_VERIFICATION.xlsx`, sheet `banglish_M1`). Only video-level links were supplied ({a['banglish']['n_distinct_videos']} distinct videos, largest share {a['banglish']['top_video_share']}).
2. {a['banglish']['pending_script_verification']} comments are flagged for a script check (little romanised-Bangla evidence or possible English-only text). Decide with the annotators; do not rewrite them.
3. Collect {a['banglish']['recommended_additional_to_reach_pool_60']} more genuine public Banglish comments from videos/posts NOT yet used, across more topics (current topics: {a['banglish']['topic_distribution']}).

**M2 (Native Bangla, {a['bangla']['original_candidate_count']} comments).**
1. Verify every comment at comment level (`bangla_M2`). {a['bangla']['n_distinct_videos']} distinct videos, largest share {a['bangla']['top_video_share']}.
2. The Bangla and Banglish pools share {s['shared_youtube_videos_banglish_bangla']} YouTube videos. Check that no Bangla comment is simply the Bengali-script version of a Banglish comment (transliteration duplicates were NOT TESTED automatically).
3. Collect {a['bangla']['recommended_additional_to_reach_pool_60']} more genuine public Bangla-script comments from other sources and topics (current topics: {a['bangla']['topic_distribution']}).

**M3 (Mixed-script, {a['mixed']['original_candidate_count']} comments).**
1. All records carry only a platform homepage. Supply the real public post/video link for each comment (`mixed_M3`); generic homepages are not evidence.
2. {a['mixed']['pending_script_verification']} comments are flagged because the Latin part may be a name/acronym or a single word (not meaningful mixed-script use). Digits, emoji, URLs, proper names and acronyms alone do not make a comment mixed-script.
3. {a['mixed']['collector_private_flags']} comments were flagged by the collector as possible private-person identification. They are HELD OUT of the reviewer workbooks until the owner decides (redact / include / exclude, see `ADMIN_PRIVATE/pool_resolutions_TEMPLATE.csv`).
4. Topic diversity is low (current topics: {a['mixed']['topic_distribution']}). Collect {a['mixed']['recommended_additional_to_reach_pool_60']} more (at least {a['mixed']['min_additional_needed_best_case']}), from varied topics and from public posts that can be linked.
5. The collection method for this pool is not stated in the workbook notes: please add it (was an AI assistant used?).

**Everyone.**
- Record the real collection method for every pool (Claude-in-Chrome assistance is disclosed for Banglish and Bangla; confirm supervisor approval).
- Do not generate, translate, transliterate or "improve" comments. Relative comment dates (e.g. "1 year ago") are approximate.
- No network access, scraping or private-account access is performed by the preparation scripts.

## 4. Regenerating the annotation files after new comments arrive

1. Append the new rows to a NEW workbook with the same columns (do not edit the three original files) and list it in `scripts/finalisation_prep/prep_common.py::POOLS` (or pass it as an additional pool).
2. Re-run, in order: `fresh_audit.py`, `build_audit_workbooks.py`, `build_annotation_workbooks.py`. Row order is regenerated from the recorded seeds, so existing comments keep their IDs and the procedure is deterministic.
3. Re-issue the three reviewer files only BEFORE anyone starts annotating. After annotation starts, add new comments as a separate batch file.
"""
    (PREP / "FRESH_COLLECTION_REMAINING_TASKS.md").write_text(md, encoding="utf-8")
    print("built audit workbook, source verification workbook, remaining tasks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
