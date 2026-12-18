"""Prompt 3A section 3: non-destructive audit of the three fresh-data collection workbooks.

* Inputs are opened read-only and never saved. Comment text is preserved verbatim everywhere (no NFC conversion of stored text).
* Overlap screening re-uses the FROZEN Model A / Model B methodology (src/toxiscan/model_b/phase2/external.py::overlap):
  exact text, NFC/lower/letters-only normalised key, and character 3-5-gram TF-IDF cosine >= 0.90. It reads only the 'Text' columns of the
  original corpus workbooks (contamination screening; no labels, no partition, no model) and the local external datasets. No network.
* Nothing here assigns toxicity labels, relabels, translates, transliterates or repairs a comment.
* Output audit workbook contains NO comment text (IDs + evidence flags only); the source-verification workbook (collector-facing)
  contains text and source references.
"""
from __future__ import annotations

import collections
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import prep_common as P  # noqa: E402

from toxiscan.model_b.phase2.external import NEAR_DUP, norm_key, overlap as frozen_overlap, tfidf_key  # noqa: E402

PREP = P.PREP
ADMIN = PREP / "ADMIN_PRIVATE"
DATA = PREP / "data"
TARGET, RESERVE_POOL = 40, 60


def reference_sets() -> dict[str, list[str]]:
    from toxiscan.model_b.phase2.external import load_boc, load_karim
    from toxiscan.phase3 import external as E3
    refs = {}
    for f, k in (("Banglish.xlsx", "toxiscan_banglish_corpus"), ("Bangla.xlsx", "toxiscan_bangla_corpus")):
        d = pd.read_excel(P.ROOT / f, usecols=["Text"])           # TEXT COLUMN ONLY (no labels)
        refs[k] = d["Text"].astype(str).tolist()
    refs["tb_olid"] = E3.load("tb_olid")["text"].astype(str).tolist()
    refs["mendeley_58sff5bdxd"] = E3.load("mendeley_58sff5bdxd")["text"].astype(str).tolist()
    refs["boc"] = load_boc()["text"].tolist()
    refs["karim_v2"] = load_karim()["text"].tolist()
    return refs


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    ADMIN.mkdir(parents=True, exist_ok=True)
    rows, integrity_summary = [], {}
    for name, (path, _, script_name) in P.POOLS.items():
        c, a, notes, types, fcells = P.load_pool(name)
        assert c.comment_id.is_unique
        a = a.set_index("comment_id")
        for i, r in c.iterrows():
            ar = a.loc[r.comment_id] if r.comment_id in a.index else None
            rows.append(dict(pool=name, intended_script=script_name, pool_order=i + 1, comment_id=r.comment_id,
                             text=str(r.comment_text), source_platform=r.source_platform, source_reference=r.source_reference,
                             topic=r.topic, collection_date=r.collection_date, comment_date=r.comment_date, collector_id=r.collector_id,
                             redaction_notes=r.redaction_notes,
                             collector_status=None if ar is None else ar.collection_status,
                             collector_audit_notes="" if ar is None else str(ar.audit_notes),
                             original_label_present_in_audit=False if ar is None else (ar.original_provisional_label not in (None, "")),
                             provisional_label_present=r.provisional_label not in (None, "")))
        integrity_summary[name] = dict(workbook=path.name, sha256=P.sha256_file(path), sheets=["comments", "collection_audit", "notes"],
                                       n_comments=len(c), n_audit_rows=len(a), n_notes_rows=len(notes), cell_types={f"{k[0]}:{k[1]}": v for k, v in types.items()},
                                       formula_cells=len(fcells), excluded_rows_in_audit=int((a.collection_status == "Excluded").sum()),
                                       excluded_text_rows=int(a.excluded_comment_text.notna().sum()),
                                       provisional_label_cells_filled=int(c.provisional_label.notna().sum()))
    m = pd.DataFrame(rows)

    # ------------------------------------------------------------------ structural / integrity / script / privacy
    feats = pd.DataFrame([P.script_features(t) for t in m.text])
    m = pd.concat([m, feats], axis=1)
    m["script_class_auto"] = [P.classify_script(f) for f in feats.to_dict("records")]
    m = pd.concat([m, pd.DataFrame([P.integrity_flags(t) for t in m.text]), pd.DataFrame([P.privacy_flags(t) for t in m.text])], axis=1)
    m = m.loc[:, ~m.columns.duplicated()]

    def script_status(r):
        cls = r.script_class_auto
        if r.pool == "banglish":
            if cls == "LATIN_ONLY":
                if r.roman_bn_function_hits >= 1 and r.roman_bn_function_hits >= r.en_function_hits:
                    return "AUTO_SUPPORTED", "Latin-only with romanised-Bangla function-word evidence"
                return "NEEDS_HUMAN_SCRIPT_CHECK", "Latin-only but little/no romanised-Bangla evidence or more English function words (possible English-only)"
            if cls in ("MIXED_STRONG", "MIXED_WEAK"):
                return "NEEDS_HUMAN_SCRIPT_CHECK", "contains Bengali-script text; may belong to the mixed-script pool (not relabelled)"
            return "INELIGIBLE_SCRIPT", f"class {cls}"
        if r.pool == "bangla":
            if cls == "BENGALI_ONLY":
                return "AUTO_SUPPORTED", "Bengali script only (digits/emoji/punctuation ignored)"
            if cls in ("MIXED_STRONG", "MIXED_WEAK"):
                return "NEEDS_HUMAN_SCRIPT_CHECK", "contains Latin letters; may be mixed-script or quoted English (not relabelled)"
            return "INELIGIBLE_SCRIPT", f"class {cls}"
        # mixed
        if cls == "MIXED_STRONG":
            return "AUTO_SUPPORTED", "Bengali (>=2 words) and Latin (>=2 non-acronym words) content both present; human confirmation still required"
        if cls == "MIXED_WEAK":
            return "NEEDS_HUMAN_SCRIPT_CHECK", "Latin part is a single word, acronym or possible name (or Bengali part is a single word)"
        return "INELIGIBLE_SCRIPT", f"class {cls} (single script)"
    ss = m.apply(script_status, axis=1, result_type="expand")
    m["script_status"], m["script_reason"] = ss[0], ss[1]

    # ------------------------------------------------------------------ duplicates (within pool, across pools)
    m["norm"] = [norm_key(t) for t in m.text]
    m["dup_group_exact"] = m.groupby("text").ngroup()
    m["dup_group_norm"] = m.groupby("norm").ngroup()
    m = m.sort_values(["pool_order"], kind="stable").reset_index(drop=True)
    first_exact = m.drop_duplicates("text").index
    first_norm = m.drop_duplicates("norm").index
    pool_rank = {"banglish": 0, "bangla": 1, "mixed": 2}
    m["_ord"] = m.pool.map(pool_rank) * 1000 + m.pool_order
    ordered = m.sort_values("_ord")
    keep_exact = set(ordered.drop_duplicates("text").index)
    keep_norm = set(ordered.drop_duplicates("norm").index)
    m["dup_exact_later_copy"] = ~m.index.isin(keep_exact)
    m["dup_norm_later_copy"] = ~m.index.isin(keep_norm)
    m["dup_exact_within_pool"] = m.duplicated(["pool", "text"], keep=False)
    m["dup_norm_within_pool"] = m.duplicated(["pool", "norm"], keep=False)
    m["dup_norm_cross_pool"] = m.groupby("norm").pool.transform("nunique") > 1

    # char-TF-IDF near duplicates among the 138 pooled comments (frozen preprocessing; vectoriser fit on the pooled set)
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, sublinear_tf=True, dtype=np.float32)
    X = vec.fit_transform([tfidf_key(t) for t in m.text])
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, 0.0)
    pair_rows = []
    for i in range(len(m)):
        for j in range(i + 1, len(m)):
            if S[i, j] >= 0.80:
                pair_rows.append(dict(id_a=m.comment_id[i], id_b=m.comment_id[j], pool_a=m.pool[i], pool_b=m.pool[j], char_tfidf_cosine=round(float(S[i, j]), 4),
                                      class_="near_duplicate(>=0.90)" if S[i, j] >= NEAR_DUP else "possible(0.80-0.90)",
                                      exact=m.text[i] == m.text[j], normalised_equal=m.norm[i] == m.norm[j]))
    pairs = pd.DataFrame(pair_rows)
    m["max_pool_cosine"] = S.max(axis=1).round(4)
    m["pool_near_dup_ge090"] = m.max_pool_cosine >= NEAR_DUP
    m["pool_possible_dup_080_090"] = (m.max_pool_cosine >= 0.80) & ~m.pool_near_dup_ge090

    # ------------------------------------------------------------------ overlap with ToxiScan corpus + external datasets
    ref = reference_sets()
    q = pd.DataFrame({"ext_id": m.comment_id, "text": m.text})
    ov_summary = {}
    for k, texts in ref.items():
        o = frozen_overlap(q, texts)
        m[f"ov_{k}_exact"] = o.exact_overlap.values
        m[f"ov_{k}_norm"] = o.normalised_overlap.values
        m[f"ov_{k}_cos"] = o.max_char_tfidf_cosine.round(4).values
        m[f"ov_{k}_near"] = o.near_duplicate.values
        m[f"ov_{k}_possible"] = ((o.max_char_tfidf_cosine >= 0.80) & ~o.near_duplicate).values
        m[f"ov_{k}_any"] = o.any_overlap.values
        ov_summary[k] = dict(n_reference_texts=len(texts), exact=int(o.exact_overlap.sum()), normalised=int(o.normalised_overlap.sum()),
                             near_ge090=int(o.near_duplicate.sum()), possible_080_090=int(m[f"ov_{k}_possible"].sum()),
                             max_cosine=float(o.max_char_tfidf_cosine.max()),
                             by_pool={p: int(m.loc[m.pool == p, f"ov_{k}_any"].sum()) for p in P.POOLS})
    ov_cols = [c for c in m.columns if c.startswith("ov_") and c.endswith("_any")]
    m["overlap_confirmed_any"] = m[ov_cols].any(axis=1)
    m["overlap_possible_any"] = m[[c for c in m.columns if c.endswith("_possible")]].any(axis=1) | m.pool_possible_dup_080_090

    # ------------------------------------------------------------------ provenance
    sc = m.source_reference.map(P.source_class)
    m["source_class"] = [x[0] for x in sc]
    m["video_id"] = [x[1] for x in sc]
    m["provenance_status"] = "UNVERIFIED (collector-reported; no comment-level reference; not independently verified)"
    claude_assisted = {"banglish": "Claude-in-Chrome assistance DISCLOSED in the workbook notes (collector M1)",
                       "bangla": "Claude-in-Chrome assistance DISCLOSED in the workbook notes (collector M2)",
                       "mixed": "collection method NOT STATED in the workbook notes (collector M3); notes record only that all 44 original records used platform homepages"}
    m["collection_method_statement"] = m.pool.map(claude_assisted)

    # ------------------------------------------------------------------ privacy
    m["collector_private_flag"] = m.collector_audit_notes.str.contains("private", case=False)
    m["hard_privacy_flag"] = m[["has_phone_like", "has_long_digit_run", "has_email", "has_url", "has_at_mention", "has_address_keyword"]].any(axis=1)
    m["privacy_review_needed"] = m.hard_privacy_flag | m.collector_private_flag | (m.possible_name_tokens > 0)
    m["privacy_hold_from_reviewers"] = m.hard_privacy_flag | m.collector_private_flag      # ambiguous/clear private-identifier risk -> owner decides

    # ------------------------------------------------------------------ eligibility screen
    def status(r):
        if r.dup_exact_later_copy or r.dup_norm_later_copy:
            return "EXCLUDED_DUPLICATE"
        if r.overlap_confirmed_any:
            return "EXCLUDED_OVERLAP"
        if r.script_status == "INELIGIBLE_SCRIPT":
            return "INELIGIBLE_SCRIPT"
        if r.script_status == "NEEDS_HUMAN_SCRIPT_CHECK":
            return "PENDING_SCRIPT_VERIFICATION"
        return "PROVISIONALLY_ELIGIBLE"
    m["screen_status"] = m.apply(status, axis=1)
    m["include_in_reviewer_workbooks_by_default"] = m.screen_status.isin(["PROVISIONALLY_ELIGIBLE", "PENDING_SCRIPT_VERIFICATION"]) & ~m.privacy_hold_from_reviewers
    m["confirmed_eligible"] = False      # requires source verification + human script confirmation (neither done)
    m["pending_source_verification"] = True

    # ------------------------------------------------------------------ per-pool adequacy table
    adequacy = []
    for p, g in m.groupby("pool", sort=False):
        cnt = g.screen_status.value_counts().to_dict()
        prov, pend = cnt.get("PROVISIONALLY_ELIGIBLE", 0), cnt.get("PENDING_SCRIPT_VERIFICATION", 0)
        vc = g.video_id[g.video_id != ""].value_counts()
        top_share = float(vc.iloc[0] / vc.sum()) if len(vc) else None
        best_short = max(0, TARGET - (prov + pend))
        rec_add = max(0, int(np.ceil(RESERVE_POOL - prov - 0.5 * pend)))
        adequacy.append(dict(
            pool=p, intended_script=g.intended_script.iloc[0], original_candidate_count=len(g), collector_excluded_rows_not_in_pool=integrity_summary[p]["excluded_rows_in_audit"],
            confirmed_eligible=0, provisionally_eligible=prov, pending_script_verification=pend,
            ineligible=cnt.get("INELIGIBLE_SCRIPT", 0), duplicate_or_overlap_exclusions=cnt.get("EXCLUDED_DUPLICATE", 0) + cnt.get("EXCLUDED_OVERLAP", 0),
            pending_source_verification=len(g), source_class_counts=json.dumps(g.source_class.value_counts().to_dict()),
            n_distinct_videos=int(vc.size), top_video_share=None if top_share is None else round(top_share, 3),
            topic_distribution=json.dumps(g.topic.value_counts().to_dict(), ensure_ascii=False),
            platform_distribution=json.dumps(g.source_platform.value_counts().to_dict()),
            collector_private_flags=int(g.collector_private_flag.sum()), hard_privacy_flags=int(g.hard_privacy_flag.sum()),
            heuristic_name_token_flags=int((g.possible_name_tokens > 0).sum()), privacy_hold_count=int(g.privacy_hold_from_reviewers.sum()),
            held_out_of_reviewer_files=int((~g.include_in_reviewer_workbooks_by_default).sum()),
            target_eligible=TARGET, min_additional_needed_best_case=best_short,
            recommended_additional_to_reach_pool_60=rec_add))
    adequacy = pd.DataFrame(adequacy)

    # ------------------------------------------------------------------ cross-pool same-video exposure (transliteration risk not testable)
    vids = {p: set(g.video_id[g.video_id != ""]) for p, g in m.groupby("pool")}
    shared_videos = sorted(vids.get("banglish", set()) & vids.get("bangla", set()))

    # ------------------------------------------------------------------ save machine-readable pieces
    keep_cols = [c for c in m.columns if c not in ("text", "norm")]
    audit_public = m[keep_cols].copy()
    audit_public.to_csv(DATA / "fresh_pool_audit_no_text.csv", index=False, encoding="utf-8-sig")
    m.drop(columns=["norm", "_ord"]).to_csv(ADMIN / "fresh_pool_master_PRIVATE.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(DATA / "fresh_pool_pairwise_near_duplicates.csv", index=False)
    adequacy.to_csv(DATA / "fresh_collection_adequacy.csv", index=False)
    summary = dict(
        generated_with="scripts/finalisation_prep/fresh_audit.py", frozen_overlap_method="src/toxiscan/model_b/phase2/external.py::overlap (exact / norm_key / char 3-5 TF-IDF cosine >= 0.90)",
        workbooks=integrity_summary, total_candidates=int(len(m)),
        screen_status=m.screen_status.value_counts().to_dict(), script_class_auto=pd.crosstab(m.pool, m.script_class_auto).to_dict("index"),
        script_status=pd.crosstab(m.pool, m.script_status).to_dict("index"),
        overlap=ov_summary,
        within_pool=dict(exact_dup_rows=int(m.dup_exact_within_pool.sum()), norm_dup_rows=int(m.dup_norm_within_pool.sum()), cross_pool_norm_dup_rows=int(m.dup_norm_cross_pool.sum()),
                         pairwise_near_dup_ge090=int((pairs.class_ == "near_duplicate(>=0.90)").sum()) if len(pairs) else 0,
                         pairwise_possible_080_090=int((pairs.class_ == "possible(0.80-0.90)").sum()) if len(pairs) else 0),
        shared_youtube_videos_banglish_bangla=len(shared_videos),
        integrity=dict(formula_like_start=int(m.starts_formula_char.sum()), control_chars=int(m.has_control_chars.sum()), zero_width=int(m.has_zero_width.sum()),
                       not_nfc=int(m.not_nfc.sum()), multiline=int(m.multiline.sum()), blank=int(m.blank.sum()), leading_trailing_space=int(m.leading_trailing_space.sum())),
        privacy=dict(hard=int(m.hard_privacy_flag.sum()), collector_private=int(m.collector_private_flag.sum()), heuristic_name_token=int((m.possible_name_tokens > 0).sum()),
                     held_from_reviewers=int(m.privacy_hold_from_reviewers.sum())),
        provenance=dict(source_class=pd.crosstab(m.pool, m.source_class).to_dict("index"), verified_comment_level=0),
        adequacy=adequacy.to_dict("records"),
        original_labels_in_workbooks=dict(provisional_label_cells_in_comments_sheet=int(m.provisional_label_present.sum()),
                                          original_labels_in_audit_sheets_counted_only=int(m.original_label_present_in_audit.sum()),
                                          note="counted only; never copied into any reviewer file, never used for selection"))
    (DATA / "fresh_audit_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("total_candidates", "screen_status", "script_status", "within_pool", "integrity", "privacy", "shared_youtube_videos_banglish_bangla")}, indent=1))
    print(adequacy[["pool", "provisionally_eligible", "pending_script_verification", "ineligible", "duplicate_or_overlap_exclusions", "held_out_of_reviewer_files", "min_additional_needed_best_case", "recommended_additional_to_reach_pool_60", "n_distinct_videos", "top_video_share"]].to_string())
    print({k: (v["exact"], v["normalised"], v["near_ge090"], v["possible_080_090"], round(v["max_cosine"], 3)) for k, v in ov_summary.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
