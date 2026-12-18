"""Finalisation Prompt 3B: annotation audit, change history, agreement by stage, consensus, adequacy and PROPOSED prediction-blind selection.

READ-ONLY on every supplied workbook (never saved). No model, no inference, no network. Comment text is read only to verify it is unchanged
relative to the blank workbooks; it is never written to any output (outputs contain IDs, labels and flags only).
Honest framing: stages are AI drafts -> returned AI-assisted human-reviewed files -> AI-assisted correction drafts -> owner-accepted final copies.
They are NOT three independent human annotation sets.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
HV = ROOT / "artifacts/finalisation/human_validation"
OUT = HV / "analysis"
SEL = OUT / "selection_proposed"
LABELS = json.loads((ROOT / "artifacts/data/label_definitions.json").read_text(encoding="utf-8"))["toxic_labels_in_order"]
REV = ["R1", "R2", "R3"]
HELD = {"C028", "C039", "C040"}
SEED = 4662026
STAGES = {"ai": ("ai_drafts", "FRESH_ANNOTATION_{r}_AI_DRAFT.xlsx"), "hr": ("human_reviewed", "FRESH_ANNOTATION_{r}_HUMAN_REVIEWED.xlsx"),
          "cd": ("correction_drafts", "FRESH_ANNOTATION_{r}_CORRECTION_DRAFT.xlsx"), "final": ("final_annotations", "FRESH_ANNOTATION_{r}_FINAL.xlsx")}
STAGE_NAME = {"ai": "AI draft", "hr": "returned AI-assisted human-reviewed", "cd": "AI-assisted correction draft", "final": "owner-accepted final copy"}
LOCKED = ["item_no", "comment_id", "expected_script", "comment_text", "reviewer_id"]
MEANING = ["script_check", "binary_label"] + LABELS + ["uncertain", "context_needed", "skip_comment"]
AUX = ["uncertainty_reason", "reviewer_notes"]
RESP = MEANING[:2] + MEANING[2:] + AUX
VALID = {"script_check": {"yes", "no", "unsure"}, "uncertain": {"yes", "no"}, "context_needed": {"yes", "no"}, "skip_comment": {"yes"},
         "uncertainty_reason": {"sarcasm_or_irony", "missing_context", "ambiguous_target", "quoted_or_reported_language", "unclear_or_garbled_text", "borderline_severity", "other"}}
VALID.update({c: {0, 1} for c in ["binary_label"] + LABELS})


def norm(field, v):
    if v is None or (isinstance(v, float) and v != v):
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, str):
        v = v.strip()
        if v == "":
            return None
        if field in ["binary_label"] + LABELS and v in ("0", "1"):
            return int(v)
        if field in VALID and field not in ["binary_label"] + LABELS:
            return v.lower()
        return v
    return v


def load(path: Path) -> pd.DataFrame:
    wb = load_workbook(path)
    rows = list(wb["Annotation"].iter_rows(values_only=True))
    df = pd.DataFrame(rows[1:], columns=list(rows[0]))
    meta = dict(sheets=wb.sheetnames, annotation_protected=bool(wb["Annotation"].protection.sheet), n_dv=len(wb["Annotation"].data_validations.dataValidation))
    for c in RESP:
        df[c] = [norm(c, v) for v in df[c]]
    df.attrs["meta"] = meta
    return df


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse_log(path: Path) -> pd.DataFrame:
    rows = list(load_workbook(path)["Correction_Log"].iter_rows(values_only=True))
    hdr = next(i for i, r in enumerate(rows) if r[0] == "Comment ID")
    out = [dict(comment_id=r[0], excel_row=r[1], field=r[2], original=r[3], proposed=r[4], reason=r[5], status=r[6]) for r in rows[hdr + 1:] if r[0]]
    return pd.DataFrame(out)


def fleiss(counts: np.ndarray):
    N, k = counts.shape
    n = counts.sum(axis=1)[0]
    if N == 0:
        return None
    Pi = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    pj = counts.sum(axis=0) / (N * n)
    Pe = (pj ** 2).sum()
    return None if np.isclose(Pe, 1.0) else float((Pi.mean() - Pe) / (1 - Pe))


def agree(vals: dict[str, pd.Series], cats):
    """vals: reviewer -> Series(index comment_id). Complete cases across three reviewers."""
    df = pd.DataFrame(vals)
    comp = df.dropna()
    res = dict(n_complete=len(comp))
    for a, b in itertools.combinations(REV, 2):
        pc = df[[a, b]].dropna()
        res[f"pairwise_{a}_{b}"] = float((pc[a] == pc[b]).mean()) if len(pc) else None
        res[f"n_pair_{a}_{b}"] = len(pc)
    res["unanimous"] = float((comp.nunique(axis=1) == 1).mean()) if len(comp) else None
    counts = np.array([[int((row == c).sum()) for c in cats] for _, row in comp.iterrows()]) if len(comp) else np.zeros((0, len(cats)))
    res["fleiss_kappa"] = fleiss(counts) if len(comp) else None
    return res


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    SEL.mkdir(parents=True, exist_ok=True)
    # Reference for the locked columns: rebuilt from the PRIVATE row mapping + master pool (independent of any workbook), because the file
    # preparation/FRESH_ANNOTATION_R1.xlsx was found to have been overwritten with R1's returned file (see audit["blank_workbook_findings"]).
    mp = pd.read_csv(HV / "preparation/ADMIN_PRIVATE/annotation_row_mapping_PRIVATE.csv")
    mst = pd.read_csv(HV / "preparation/ADMIN_PRIVATE/fresh_pool_master_PRIVATE.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str).set_index("comment_id")
    EXP = {"banglish": "Banglish", "bangla": "Native Bangla", "mixed": "Mixed-script"}
    blank = {}
    for r in REV:
        m_ = mp[mp.reviewer == r].sort_values("item_no")
        blank[r] = pd.DataFrame({"item_no": m_.item_no.values, "comment_id": m_.comment_id.values, "expected_script": [EXP[mst.loc[c, "pool"]] for c in m_.comment_id],
                                 "comment_text": [mst.loc[c, "text"] for c in m_.comment_id], "reviewer_id": r})
    blank_files = {r: load(HV / "preparation" / f"FRESH_ANNOTATION_{r}.xlsx") for r in REV}
    D = {s: {r: load(HV / d / f.format(r=r)) for r in REV} for s, (d, f) in STAGES.items()}
    logs = {r: parse_log(HV / "correction_drafts" / f"FRESH_ANNOTATION_{r}_CORRECTION_DRAFT.xlsx") for r in REV}
    master = pd.read_csv(HV / "preparation/ADMIN_PRIVATE/fresh_pool_master_PRIVATE.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str).set_index("comment_id")

    # ---------------------------------------------------------------------------------------------- 1. file audit
    audit = dict(files={}, expected_pool={}, notes=[])
    hashes = {}
    for s, (d, f) in STAGES.items():
        for r in REV:
            p = HV / d / f.format(r=r)
            hashes[f"{d}/{p.name}"] = sha(p)
    for r in REV:
        hashes[f"preparation/FRESH_ANNOTATION_{r}.xlsx"] = sha(HV / "preparation" / f"FRESH_ANNOTATION_{r}.xlsx")
    audit["sha256"] = hashes
    audit["blank_workbook_findings"] = {r: dict(file_sha256=hashes[f"preparation/FRESH_ANNOTATION_{r}.xlsx"],
                                                 identical_bytes_to_human_reviewed_file=hashes[f"preparation/FRESH_ANNOTATION_{r}.xlsx"] == hashes[f"human_reviewed/FRESH_ANNOTATION_{r}_HUMAN_REVIEWED.xlsx"],
                                                 has_any_filled_response_cell=bool(blank_files[r][["script_check", "binary_label"] + LABELS].notna().any().any()),
                                                 locked_columns_equal_reference=bool(blank_files[r][LOCKED].astype(str).equals(blank[r][LOCKED].astype(str)))) for r in REV}
    audit["blank_workbook_note"] = "A returned reviewer file was saved over the blank preparation workbook for R1; the blank R1 is therefore not preserved byte-for-byte in preparation/. It is reconstructable from the private mapping (locked columns verified), and was not modified, renamed or deleted by this analysis."
    audit["final_identical_to_correction_draft_bytes"] = {r: hashes[f"final_annotations/FRESH_ANNOTATION_{r}_FINAL.xlsx"] == hashes[f"correction_drafts/FRESH_ANNOTATION_{r}_CORRECTION_DRAFT.xlsx"] for r in REV}
    for s in STAGES:
        for r in REV:
            df, b = D[s][r], blank[r]
            rec = dict(n_rows=len(df), unique_ids=bool(df.comment_id.is_unique), ids_equal_blank=set(df.comment_id) == set(b.comment_id),
                       locked_columns_identical_incl_order=bool(df[LOCKED].astype(str).equals(b[LOCKED].astype(str))), held_ids_present=sorted(HELD & set(df.comment_id)),
                       reviewer_id_values=sorted(set(df.reviewer_id)), expected_script_counts=df.expected_script.value_counts().to_dict(), **df.attrs["meta"])
            bad = {}
            for c, ok in VALID.items():
                vals = [v for v in df[c] if v is not None and v == v]
                inv = [v for v in vals if v not in ok]
                if inv:
                    bad[c] = len(inv)
            rec["invalid_value_counts"] = bad
            rec["missing_counts"] = {c: int(df[c].isna().sum()) for c in ["script_check", "binary_label"] + LABELS}
            nb = df.skip_comment.eq("yes")
            cat1 = df[LABELS].eq(1).any(axis=1)
            rec["conflict_category1_but_binary0"] = int((cat1 & df.binary_label.eq(0)).sum())
            rec["toxic_but_all_categories_0"] = int((df.binary_label.eq(1) & df[LABELS].eq(0).all(axis=1)).sum())
            rec["uncertainty_reason_without_uncertain_yes"] = int((df.uncertainty_reason.notna() & df.uncertain.ne("yes")).sum())
            rec["uncertain_yes_without_reason"] = int((df.uncertain.eq("yes") & df.uncertainty_reason.isna()).sum())
            rec["script_check_counts"] = df.script_check.value_counts(dropna=False).to_dict()
            rec["skipped"] = int(nb.sum())
            rec["rows_with_any_missing_core_field"] = int(df[["script_check", "binary_label"] + LABELS].isna().any(axis=1).sum())
            audit["files"][f"{s}:{r}"] = rec
    pool = blank["R1"].expected_script.value_counts().to_dict()
    audit["expected_pool"] = dict(per_script=pool, total=int(sum(pool.values())), held_ids_excluded=sorted(HELD), held_ids_absent_everywhere=all(not v["held_ids_present"] for v in audit["files"].values()))
    audit["common_comment_set_across_reviewers_and_stages"] = len({frozenset(D[s][r].comment_id) for s in D for r in REV}) == 1
    audit["row_order_identical_across_stages_per_reviewer"] = {r: all(D[s][r].comment_id.tolist() == blank[r].comment_id.tolist() for s in D) for r in REV}
    audit["reviewer_orders_differ"] = len({tuple(blank[r].comment_id) for r in REV}) == 3
    audit["sheet_protection_note"] = "returned/corrected workbooks: Annotation sheet protection " + json.dumps({f"{s}:{r}": D[s][r].attrs['meta']['annotation_protected'] for s in D for r in REV})

    # ---------------------------------------------------------------------------------------------- 2. change history + origin ledger
    hist, origin = [], []

    def diff_cols(a, b):
        al = a.set_index("comment_id")
        bl = b.set_index("comment_id")
        out = {}
        for c in RESP:
            x, y = al[c], bl.loc[al.index, c]
            ch = ~((x == y) | (x.isna() & y.isna()))
            out[c] = ch
        return pd.DataFrame(out)

    def consist(df):
        return int((df[LABELS].eq(1).any(axis=1) & df.binary_label.eq(0)).sum() + (df.binary_label.eq(1) & df[LABELS].eq(0).all(axis=1)).sum())
    comps = {"A_ai_to_human_reviewed": ("ai", "hr"), "B_human_reviewed_to_correction": ("hr", "cd"), "C_correction_to_final": ("cd", "final"), "D_ai_to_final": ("ai", "final")}
    for r in REV:
        for cn, (s1, s2) in comps.items():
            a, b = D[s1][r], D[s2][r]
            ch = diff_cols(a, b)
            al, bl = a.set_index("comment_id"), b.set_index("comment_id").loc[a.set_index("comment_id").index]
            n = len(a)

            def add(metric, val):
                hist.append(dict(reviewer=r, comparison=cn, metric=metric, value=val))
            add("n_comments", n)
            add("rows_any_meaningful_change", int(ch[MEANING].any(axis=1).sum()))
            add("pct_rows_any_meaningful_change", round(100 * ch[MEANING].any(axis=1).mean(), 1))
            add("rows_any_meaningful_change_excluding_script_check", int(ch[[m for m in MEANING if m != "script_check"]].any(axis=1).sum()))
            add("rows_auxiliary_only_change(reason/notes)", int((ch[AUX].any(axis=1) & ~ch[MEANING].any(axis=1)).sum()))
            add("rows_any_change_incl_auxiliary", int(ch.any(axis=1).sum()))
            add("binary_changes_total", int(ch["binary_label"].sum()))
            add("binary_nontoxic_to_toxic", int(((al.binary_label == 0) & (bl.binary_label == 1)).sum()))
            add("binary_toxic_to_nontoxic", int(((al.binary_label == 1) & (bl.binary_label == 0)).sum()))
            add("binary_to_or_from_missing", int((ch["binary_label"] & (al.binary_label.isna() | bl.binary_label.isna())).sum()))
            for c in LABELS:
                add(f"cat_changes:{c}", int(ch[c].sum()))
                add(f"cat_0_to_1:{c}", int(((al[c] == 0) & (bl[c] == 1)).sum()))
                add(f"cat_1_to_0:{c}", int(((al[c] == 1) & (bl[c] == 0)).sum()))
            add("script_check_changes", int(ch["script_check"].sum()))
            for t in sorted(set(zip(al.script_check[ch["script_check"]].fillna("blank"), bl.script_check[ch["script_check"]].fillna("blank")))):
                add(f"script_check_{t[0]}_to_{t[1]}", int(((al.script_check.fillna("blank") == t[0]) & (bl.script_check.fillna("blank") == t[1]) & ch["script_check"]).sum()))
            add("uncertain_changes", int(ch["uncertain"].sum()))
            add("context_needed_changes", int(ch["context_needed"].sum()))
            add("skip_comment_changes", int(ch["skip_comment"].sum()))
            add("uncertainty_reason_changes(auxiliary)", int(ch["uncertainty_reason"].sum()))
            add("reviewer_notes_changes(auxiliary)", int(ch["reviewer_notes"].sum()))
            add("missing_core_cells_before", int(a[["script_check", "binary_label"] + LABELS].isna().sum().sum()))
            add("missing_core_cells_after", int(b[["script_check", "binary_label"] + LABELS].isna().sum().sum()))
            add("binary_category_conflict_rows_before", consist(a))
            add("binary_category_conflict_rows_after", consist(b))
            add("reason_without_uncertain_rows_before", int((a.uncertainty_reason.notna() & a.uncertain.ne("yes")).sum()))
            add("reason_without_uncertain_rows_after", int((b.uncertainty_reason.notna() & b.uncertain.ne("yes")).sum()))
    hist = pd.DataFrame(hist)

    # origin ledger: every (reviewer, comment, field) whose value differs between any two stages
    verify_log = {}
    for r in REV:
        v = {s: D[s][r].set_index("comment_id") for s in STAGES}
        lg = logs[r]
        lgk = {(x.comment_id, x.field): x for x in lg.itertuples()}
        diffs_bc = diff_cols(D["hr"][r], D["cd"][r])
        diff_set = {(cid, c) for c in RESP for cid in diffs_bc.index[diffs_bc[c]]}
        verify_log[r] = dict(log_rows=len(lg), diff_rows_B_to_C=len(diff_set), log_entries_without_matching_diff=sorted(set(lgk) - diff_set)[:5],
                             diffs_without_log_entry=sorted(diff_set - set(lgk))[:5], log_status_counts=lg.status.value_counts().to_dict(),
                             log_original_matches_returned_value=all(str(norm(x.field, x.original)) == str(norm(x.field, v["hr"].loc[x.comment_id, x.field])) for x in lg.itertuples()),
                             log_proposed_matches_final_value=all(str(norm(x.field, x.proposed)) == str(norm(x.field, v["final"].loc[x.comment_id, x.field])) for x in lg.itertuples()))
        for cid in v["ai"].index:
            for c in RESP:
                vals = {s: v[s].loc[cid, c] for s in STAGES}
                vals = {s: norm(c, x) for s, x in vals.items()}
                def same(x, y):
                    return (x is None and y is None) or x == y
                if all(same(vals["ai"], vals[s]) for s in ("hr", "cd", "final")):
                    continue
                lgrow = lgk.get((cid, c))
                if not same(vals["hr"], vals["cd"]):
                    if same(vals["cd"], vals["ai"]):
                        o = "AI-assisted correction restored the original AI-draft value"
                    else:
                        o = "AI-assisted correction introduced a new value"
                    conf = "ADMINISTRATIVE cleanup" if (lgrow is not None and str(lgrow.status).lower().startswith("administrative")) else "UNCONFIRMED: owner-accepted AI-assisted correction (log status: PENDING REVIEWER CONFIRMATION; no confirmation record supplied)"
                    if lgrow is None:
                        conf = "UNLOGGED difference (no Correction_Log entry)"
                else:
                    o = "changed in returned human-reviewed file (AI-assisted human review as reported by owner); retained unchanged afterwards"
                    conf = "extent of human review cannot be established from file changes; no attestation supplied"
                origin.append(dict(reviewer=r, comment_id=cid, field=c, field_class="meaningful" if c in MEANING else "auxiliary", ai_draft=vals["ai"], human_reviewed=vals["hr"],
                                   correction_draft=vals["cd"], final=vals["final"], origin_of_final_value=o, confirmation_status=conf,
                                   correction_log_status=None if lgrow is None else lgrow.status, correction_log_reason=None if lgrow is None else lgrow.reason))
    origin = pd.DataFrame(origin)
    audit["correction_log_vs_actual_differences"] = verify_log
    audit["spot_issues"] = {}
    hrs = D["hr"]
    audit["spot_issues"]["R1_returned_script_check_counts"] = hrs["R1"].script_check.value_counts(dropna=False).to_dict()
    audit["spot_issues"]["R1_returned_reason_without_uncertain_rows"] = int((hrs["R1"].uncertainty_reason.notna() & hrs["R1"].uncertain.ne("yes")).sum())
    for r in ("R2", "R3"):
        audit["spot_issues"][f"{r}_returned_binary_category_conflict_rows"] = consist(hrs[r])
    audit["spot_issues"]["final_conflict_rows"] = {r: consist(D["final"][r]) for r in REV}
    audit["spot_issues"]["ai_draft_script_check_counts"] = {r: D["ai"][r].script_check.value_counts(dropna=False).to_dict() for r in REV}

    # ---------------------------------------------------------------------------------------------- 3. agreement by stage
    def valid_view(df, exclude_invalid: bool):
        d = df.copy().set_index("comment_id")
        core = ["script_check", "binary_label"] + LABELS
        sk = d.skip_comment.eq("yes")
        d.loc[sk, core] = None
        if exclude_invalid:
            conf = (d[LABELS].eq(1).any(axis=1) & d.binary_label.eq(0)) | (d.binary_label.eq(1) & d[LABELS].eq(0).all(axis=1))
            d.loc[conf, ["binary_label"] + LABELS] = None
            if (d.script_check.eq("no").mean() >= 0.9):
                d["script_check"] = None
        return d

    agr, dist = [], []
    variants = [("ai_draft", "ai", False), ("returned_human_reviewed_raw", "hr", False), ("returned_human_reviewed_excl_structurally_invalid", "hr", True),
                ("owner_accepted_final", "final", False)]
    scripts_of = blank["R1"].set_index("comment_id").expected_script
    for name, s, ex in variants:
        V = {r: valid_view(D[s][r], ex) for r in REV}
        label = "Agreement among AI-assisted, owner-accepted annotation sets (NOT independent human inter-annotator reliability)" if s == "final" else \
            ("Agreement among preliminary AI drafts (not human)" if s == "ai" else "Agreement among returned AI-assisted human-reviewed files (reviewers not independent of AI drafts)")
        def row(field, sub, res, extra=None):
            agr.append(dict(stage=name, statement=label, field=field, subset=sub, **{k: (None if v is None else (round(v, 4) if isinstance(v, float) else v)) for k, v in res.items()}, note=extra or ""))
        for sub, ids in [("all", scripts_of.index)] + [(sc, scripts_of.index[scripts_of == sc]) for sc in sorted(scripts_of.unique())]:
            vals = {r: V[r].loc[ids, "binary_label"] for r in REV}
            row("binary_label", sub, agree(vals, [0, 1]))
            vals = {r: V[r].loc[ids, "script_check"] for r in REV}
            row("script_check", sub, agree(vals, ["yes", "no", "unsure"]))
        for c in LABELS:
            vals = {r: V[r][c] for r in REV}
            comp = pd.DataFrame(vals).dropna()
            res = agree(vals, [0, 1])
            pos_any = int((comp == 1).any(axis=1).sum()) if len(comp) else 0
            note = ""
            if pos_any < 5:
                res["fleiss_kappa"] = None
                note = f"rare category: only {pos_any} complete-case comments with a positive vote; raw agreement only (protocol rule)"
            elif res["fleiss_kappa"] is None:
                note = "kappa undefined (no variance)"
            res["comments_with_any_positive_vote"] = pos_any
            row(c, "all", res, note)
        # missing / uncertainty / distributions
        for r in REV:
            d = V[r]
            dist.append(dict(stage=name, reviewer=r, n=len(d), valid_binary_votes=int(d.binary_label.notna().sum()), toxic=int(d.binary_label.eq(1).sum()), nontoxic=int(d.binary_label.eq(0).sum()),
                             missing_binary=int(d.binary_label.isna().sum()), skipped=int(D[s][r].skip_comment.eq("yes").sum()), uncertain_yes=int(D[s][r].uncertain.eq("yes").sum()),
                             context_needed_yes=int(D[s][r].context_needed.eq("yes").sum()), script_yes=int(d.script_check.eq("yes").sum()), script_no=int(d.script_check.eq("no").sum()),
                             script_unsure=int(d.script_check.eq("unsure").sum()), script_missing=int(d.script_check.isna().sum()),
                             **{f"toxic_rate_{sc}": (round(float(d.loc[scripts_of.index[scripts_of == sc], 'binary_label'].dropna().eq(1).mean()), 3)) for sc in sorted(scripts_of.unique())}))
    agr = pd.DataFrame(agr)
    dist = pd.DataFrame(dist)

    # ---------------------------------------------------------------------------------------------- 4. consensus (final) + variants
    corrected_votes = set()      # (reviewer, comment, field) values that came from the UNCONFIRMED AI-assisted correction step (non-administrative)
    restored_script = set()
    for x in origin.itertuples():
        if x.confirmation_status.startswith("UNCONFIRMED"):
            corrected_votes.add((x.reviewer, x.comment_id, x.field))
            if x.field == "script_check":
                restored_script.add((x.reviewer, x.comment_id))

    def majority(votes):
        v = [(int(x) if isinstance(x, (float, np.floating)) and float(x).is_integer() else x) for x in votes if x is not None and x == x]
        if len(v) < 2:
            return None, len(v)
        vals, cnt = np.unique(np.array(v, dtype=object).astype(str), return_counts=True)
        order = np.argsort(-cnt)
        if len(cnt) > 1 and cnt[order[0]] == cnt[order[1]]:
            return None, len(v)
        return vals[order[0]], len(v)

    def consensus(stage, exclude_corrected=False):
        V = {r: valid_view(D[stage][r], False) for r in REV}
        if exclude_corrected:
            for (r, cid, f) in corrected_votes:
                if f in ["script_check", "binary_label"] + LABELS and cid in V[r].index:
                    V[r].loc[cid, f] = None
        rows = []
        for cid in scripts_of.index:
            rec = dict(comment_id=cid, script=scripts_of[cid])
            sv, sn = majority([V[r].loc[cid, "script_check"] for r in REV])
            yes_votes = sum(V[r].loc[cid, "script_check"] == "yes" for r in REV)
            isn = lambda x: x is None or x != x
            valid_n = sum(not isn(V[r].loc[cid, "script_check"]) for r in REV)
            if valid_n >= 2 and yes_votes * 2 > valid_n:
                rec["script_status"] = "eligible"
            elif valid_n >= 2 and (sum(V[r].loc[cid, "script_check"] == "no" for r in REV)) * 2 > valid_n:
                rec["script_status"] = "ineligible"
            else:
                rec["script_status"] = "unresolved"
            rec["script_valid_votes"], rec["script_yes_votes"] = valid_n, int(yes_votes)
            b, bn = majority([V[r].loc[cid, "binary_label"] for r in REV])
            rec["binary_valid_votes"] = bn
            rec["binary"] = int(b) if b is not None else "unresolved"
            cat = {}
            for c in LABELS:
                m, n = majority([V[r].loc[cid, c] for r in REV])
                cat[c] = int(m) if m is not None else "unresolved"
            status = "ok"
            if rec["binary"] == 1 and not any(v == 1 for v in cat.values()):
                cat = {c: "unresolved" for c in LABELS}
                status = "category_vector_unresolved_no_positive_category"
            if rec["binary"] == 0 and any(v == 1 for v in cat.values()):
                rec["binary"] = "unresolved"
                status = "needs_adjudication_binary_nontoxic_but_category_positive"
            if rec["binary"] == "unresolved" and status == "ok":
                status = "binary_unresolved"
            rec["consistency_status"] = status
            for c in LABELS:
                rec[f"cat:{c}"] = cat[c]
            rec["n_uncertain_votes"] = sum(D[stage][r].set_index("comment_id").loc[cid, "uncertain"] == "yes" for r in REV)
            rec["n_context_needed_votes"] = sum(D[stage][r].set_index("comment_id").loc[cid, "context_needed"] == "yes" for r in REV)
            rec["n_skip_votes"] = sum(D[stage][r].set_index("comment_id").loc[cid, "skip_comment"] == "yes" for r in REV)
            rec["n_label_votes_from_unconfirmed_corrections"] = sum((r, cid, f) in corrected_votes for r in REV for f in ["binary_label"] + LABELS)
            rec["n_restored_ai_script_votes"] = sum((r, cid) in restored_script for r in REV)
            rec["n_semantic_flag_changes_unconfirmed"] = sum((r, cid, f) in corrected_votes for r in REV for f in ["uncertain", "context_needed", "skip_comment"])
            rec["unanimous_binary"] = bool(len({V[r].loc[cid, "binary_label"] for r in REV} - {None}) == 1 and bn == 3)
            rows.append(rec)
        return pd.DataFrame(rows).set_index("comment_id")

    cons = {"final": consensus("final"), "final_excl_unconfirmed_corrections": consensus("final", True), "human_reviewed_as_returned": consensus("hr")}
    pool_meta = master.loc[scripts_of.index, ["topic", "video_id", "source_class"]]

    def adequacy(c, variant):
        rows, cats = [], []
        for sc in ["Banglish", "Native Bangla", "Mixed-script"]:
            g = c[c.script == sc]
            e = g[g.script_status == "eligible"]
            tx = int((e.binary == 1).sum())
            nt = int((e.binary == 0).sum())
            ub = int((e.binary == "unresolved").sum())
            k = min(tx, nt, 20)
            rows.append(dict(variant=variant, script=sc, available_candidates=len(g), privacy_held_excluded_before_pool=3 if sc == "Mixed-script" else 0, contamination_exclusions=0,
                             script_eligible=len(e), script_ineligible=int((g.script_status == "ineligible").sum()), script_unresolved=int((g.script_status == "unresolved").sum()),
                             toxic_consensus=tx, nontoxic_consensus=nt, unresolved_binary=ub, balanced_k=k,
                             meets_full_target_20_20=bool(tx >= 20 and nt >= 20), meets_reduced_contingency_12_12_and_24=bool(tx >= 12 and nt >= 12 and (tx + nt) >= 24),
                             proposed_balanced_sample_per_class=k if (tx >= 12 and nt >= 12 and 2 * k >= 24) else 0,
                             rows_with_unconfirmed_label_corrections=int((g.n_label_votes_from_unconfirmed_corrections > 0).sum()),
                             rows_with_restored_ai_script_votes=int((g.n_restored_ai_script_votes > 0).sum()),
                             rows_with_unconfirmed_semantic_flag_changes=int((g.n_semantic_flag_changes_unconfirmed > 0).sum()),
                             rows_with_any_uncertain_vote=int((g.n_uncertain_votes > 0).sum()), rows_unanimous_binary=int(g.unanimous_binary.sum())))
            eb = e[e.binary != "unresolved"]
            for cat in LABELS:
                col = e[f"cat:{cat}"]
                cats.append(dict(variant=variant, script=sc, category=cat, resolved_positive=int((col == 1).sum()), resolved_negative=int((col == 0).sum()), unresolved=int((col == "unresolved").sum()),
                                 evaluable_ge5_pos_and_5_neg=bool((col == 1).sum() >= 5 and (col == 0).sum() >= 5)))
        return rows, cats
    adq, catsup = [], []
    for k, c in cons.items():
        a, b = adequacy(c, k)
        adq += a
        catsup += b
    adq, catsup = pd.DataFrame(adq), pd.DataFrame(catsup)
    macro = catsup.groupby(["variant", "script"]).evaluable_ge5_pos_and_5_neg.sum().rename("n_evaluable_categories").reset_index()
    macro["category_macro_f1_reportable(>=3)"] = macro.n_evaluable_categories >= 3
    catsup = catsup.merge(macro, on=["variant", "script"])

    # script eligibility summary
    se = []
    for k, c in cons.items():
        for sc in ["Banglish", "Native Bangla", "Mixed-script"]:
            g = c[c.script == sc]
            se.append(dict(variant=k, script=sc, n=len(g), eligible=int((g.script_status == "eligible").sum()), ineligible=int((g.script_status == "ineligible").sum()),
                           unresolved=int((g.script_status == "unresolved").sum()), unanimous_yes=int((g.script_yes_votes == 3).sum()),
                           rows_with_restored_ai_script_votes=int((g.n_restored_ai_script_votes > 0).sum()),
                           note="AI-assisted script consensus; NOT independently human-confirmed script eligibility"))
    se = pd.DataFrame(se)

    # ---------------------------------------------------------------------------------------------- 5. proposed deterministic selection
    final = cons["final"]
    sel_rows, excl, reserve, sel_summary = [], [], [], {}
    qual = adq[(adq.variant == "final")].set_index("script")
    for sc in ["Banglish", "Native Bangla", "Mixed-script"]:
        g = final[final.script == sc]
        k = int(qual.loc[sc, "proposed_balanced_sample_per_class"])
        sel_summary[sc] = dict(per_class=k, qualifies=k > 0)
        for cid, r in g.iterrows():
            if r.script_status != "eligible":
                excl.append(dict(comment_id=cid, script=sc, reason_code="ineligible_script" if r.script_status == "ineligible" else "unresolved_script")); continue
            if r.binary == "unresolved":
                excl.append(dict(comment_id=cid, script=sc, reason_code="unresolved_binary_after_consensus")); continue
        if k == 0:
            for cid, r in g.iterrows():
                if r.script_status == "eligible" and r.binary != "unresolved":
                    excl.append(dict(comment_id=cid, script=sc, reason_code="script_below_minimum_sample_support"))
            continue
        for cls, name in ((1, "toxic"), (0, "non_toxic")):
            pool = g[(g.script_status == "eligible") & (g.binary == cls)]
            strata = {}
            for cid in pool.index:
                m = pool_meta.loc[cid]
                src = m.video_id if m.video_id else "UNKNOWN_SOURCE"
                strata.setdefault(f"{src}|{m.topic}", []).append(cid)
            H = lambda s: hashlib.sha256(f"{SEED}|{sc}|{name}|{s}".encode()).hexdigest()
            skeys = sorted(strata, key=H)
            queues = {s: sorted(strata[s], key=H) for s in skeys}
            order = []
            while any(queues.values()):
                for s in skeys:
                    if queues[s]:
                        order.append((s, queues[s].pop(0)))
            for i, (s, cid) in enumerate(order):
                rec = dict(comment_id=cid, script=sc, consensus_class=name, stratum_hash_key=hashlib.sha256(s.encode()).hexdigest()[:12], rank_in_class=i + 1)
                if i < k:
                    sel_rows.append(rec)
                else:
                    reserve.append(dict(rec, reserve_position=i - k + 1))
                    excl.append(dict(comment_id=cid, script=sc, reason_code="reserve_surplus"))
    sel = pd.DataFrame(sel_rows)
    flagcols = ["n_uncertain_votes", "n_context_needed_votes", "n_label_votes_from_unconfirmed_corrections", "n_restored_ai_script_votes", "n_semantic_flag_changes_unconfirmed", "unanimous_binary"]
    if len(sel):
        sel = sel.merge(final[["binary", *[f"cat:{c}" for c in LABELS], "consistency_status", "script_status"] + flagcols].reset_index(), on="comment_id")
    reserve = pd.DataFrame(reserve)
    excl = pd.DataFrame(excl)

    # ---------------------------------------------------------------------------------------------- write outputs
    final_out = final.reset_index().rename(columns={"binary": "reference_binary"})
    final_out.insert(1, "label_status", "PROPOSED reference label: AI-assisted, owner-accepted consensus; NOT independently human-verified ground truth")
    final_out.to_csv(OUT / "consensus_reference_labels.csv", index=False)
    hist.to_csv(OUT / "annotation_change_history.csv", index=False)
    origin.to_csv(OUT / "annotation_origin_ledger.csv", index=False, encoding="utf-8-sig")
    agr.to_csv(OUT / "annotation_agreement_summary.csv", index=False)
    dist.to_csv(OUT / "annotation_stage_distributions.csv", index=False)
    se.to_csv(OUT / "script_eligibility_summary.csv", index=False)
    adq.to_csv(OUT / "fresh_sample_adequacy.csv", index=False)
    catsup.to_csv(OUT / "fresh_category_support.csv", index=False)
    for nm, df in (("selected_ids_PROPOSED.csv", sel), ("reserve_order_PROPOSED.csv", reserve), ("exclusion_ledger_PROPOSED.csv", excl)):
        df.to_csv(SEL / nm, index=False)
    if len(sel):
        cc = [f"cat:{c}" for c in LABELS]
        rows_ = []
        for sc, g in sel.groupby("script"):
            for c, col in zip(LABELS, cc):
                rows_.append(dict(script=sc, category=c, n_selected=len(g), resolved_positive=int((g[col].astype(str) == "1").sum()), resolved_negative=int((g[col].astype(str) == "0").sum()),
                                  unresolved=int((g[col].astype(str) == "unresolved").sum())))
        ss = pd.DataFrame(rows_)
        ss["evaluable_ge5_pos_and_5_neg"] = (ss.resolved_positive >= 5) & (ss.resolved_negative >= 5)
        ss["n_evaluable_categories_in_script"] = ss.groupby("script").evaluable_ge5_pos_and_5_neg.transform("sum")
        ss["category_macro_f1_reportable(>=3)"] = ss.n_evaluable_categories_in_script >= 3
        ss.to_csv(OUT / "selected_sample_category_support.csv", index=False)
        sens = cons["final_excl_unconfirmed_corrections"]
        audit["selection_sensitivity"] = {sc: dict(selected_in_final=int((sel.script == sc).sum()),
                                                 selected_ids_still_script_eligible_and_same_binary_when_unconfirmed_corrected_votes_excluded=int(sum(
                                                     (sens.loc[r.comment_id, "script_status"] == "eligible") and (str(sens.loc[r.comment_id, "binary"]) == str(r.binary)) for r in sel[sel.script == sc].itertuples())))
                                         for sc in sel.script.unique()}
        audit["selected_flag_counts"] = dict(rows_with_any_uncertain_vote=int((sel.n_uncertain_votes > 0).sum()), rows_with_unconfirmed_label_correction=int((sel.n_label_votes_from_unconfirmed_corrections > 0).sum()),
                                             rows_with_restored_ai_script_vote=int((sel.n_restored_ai_script_votes > 0).sum()), rows_unanimous_binary=int(sel.unanimous_binary.sum()))
    audit["selection_summary"] = sel_summary
    audit["consensus_unconfirmed_vote_counts"] = dict(unconfirmed_label_votes=len([x for x in corrected_votes if x[2] in ["binary_label"] + LABELS]), restored_ai_script_votes=len(restored_script))
    audit["boundary"] = dict(model_inference=False, network=False, selection_inputs="script votes, binary/category consensus, source/topic strata only (no predictions)")
    (OUT / "annotation_audit.json").write_text(json.dumps(audit, indent=1, default=str), encoding="utf-8")
    print(json.dumps(dict(files_ok={k: (v["n_rows"], v["unique_ids"], v["locked_columns_identical_incl_order"]) for k, v in audit["files"].items()}), default=str)[:1500])
    print(adq[["variant", "script", "available_candidates", "script_eligible", "script_ineligible", "script_unresolved", "toxic_consensus", "nontoxic_consensus", "unresolved_binary", "meets_full_target_20_20", "meets_reduced_contingency_12_12_and_24", "proposed_balanced_sample_per_class"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
