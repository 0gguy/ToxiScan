"""Prompt 3A section 7: human spelling-variation review materials (blinded reviewer workbooks + assignment schedule).

REUSES the frozen review items created in earlier phases; nothing is regenerated and no new perturbation is created.
Provenance of every reused item is verified against TRAIN/VALIDATION text only (via the project loader that never constructs test rows)
or against the split manifest (partition column only). No judgement field is populated. AI judgements are never entered as human votes.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import prep_common as P  # noqa: E402

PREP, ADMIN, ROOT = P.PREP, P.PREP / "ADMIN_PRIVATE", P.ROOT
REV = ["R1", "R2", "R3"]
PAIR_TYPES = [("R1", "R2", "R3"), ("R1", "R3", "R2"), ("R2", "R3", "R1")]   # (reviewer_a, reviewer_b, adjudicator if they disagree)
SEED_ASSIGN, SEED_ID = P.SEED_ROOT + 7, P.SEED_ROOT + 8
SEED_ROW = {r: P.SEED_ROOT + 5000 + 1000 * k for k, r in enumerate(REV, 1)}
INPUTS = ["original_intelligible", "variant_intelligible", "meaning_preserved", "naturalness_1to5", "plausible_real_spelling",
          "toxicity_preserved", "uncertain", "reviewer_notes"]


def rd(rel, **kw):
    return pd.read_csv(ROOT / rel, encoding="utf-8-sig", dtype=str, keep_default_na=False, **kw)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_items():
    A = rd("artifacts/phase3/review/perturbation_review_sheet.csv")
    B = rd("artifacts/model_b/phase2/review/perturbation_review_sheet.csv")
    r1 = rd("artifacts/model_c/phase2/review/reviewer_R1_sheet.csv")
    r2 = rd("artifacts/model_c/phase2/review/reviewer_R2_sheet.csv")
    key = rd("artifacts/model_c/phase2/review/mixed_review_KEY_do_not_share_with_reviewers.csv")
    reuse = rd("artifacts/model_c/phase2/review/banglish_bangla_reuse_index.csv")
    # Model C: R1 and R2 sheets list the SAME 40 items in different random orders
    same_set = sorted(r1.review_item) == sorted(r2.review_item)
    cj = r1.merge(r2[["review_item", "original", "modified"]], on="review_item", suffixes=("", "_r2"))
    same_text = bool((cj.original == cj.original_r2).all() and (cj.modified == cj.modified_r2).all())
    C = r1.merge(key[["review_item", "item_id", "rule", "item_kind", "edits", "source_pair_id"]], on="review_item")
    items = []
    for _, r in A.iterrows():
        items.append(dict(source="model_a_banglish", source_file="artifacts/phase3/review/perturbation_review_sheet.csv", source_id=r.review_id, script="Banglish",
                          original=r.original, variant=r.perturbed, stratum=f"A|{r.group}|{r.severity}", group=r.group, severity=r.severity,
                          families=r.families_applied, edits=r.edits, rule="", kind="", transformation="p3-perturb-1.0", partition_expected="validation"))
    for _, r in B.iterrows():
        items.append(dict(source="model_b_bangla", source_file="artifacts/model_b/phase2/review/perturbation_review_sheet.csv", source_id=r.review_id, script="Bangla",
                          original=r.original, variant=r.perturbed, stratum=f"B|{r.group}|{r.severity}", group=r.group, severity=r.severity,
                          families=r.families_applied, edits=r.edits, rule="", kind="", transformation="mb2-perturb-1.0", partition_expected="train (DEV_SEL)"))
    for _, r in C.iterrows():
        items.append(dict(source="model_c_mixed", source_file="artifacts/model_c/phase2/review/reviewer_R1_sheet.csv (+R2; key file for rule)", source_id=r.review_item,
                          script="Mixed (constructed)", original=r.original, variant=r.modified, stratum=f"C|{r.rule}", group="", severity="",
                          families="", edits=r.edits, rule=r.rule, kind=r.item_kind, transformation="model_c mixed construction", partition_expected="validation",
                          source_pair_id=r.source_pair_id))
    return pd.DataFrame(items), dict(A_rows=len(A), B_rows=len(B), C_rows_R1=len(r1), C_rows_R2=len(r2), C_same_item_set=same_set, C_same_text=same_text,
                                     reuse_rows=len(reuse), reuse_banglish_valid=int(reuse[reuse.script == "banglish"].reused_review_id.isin(A.review_id).sum()),
                                     reuse_bangla_valid=int(reuse[reuse.script == "bangla"].reused_review_id.isin(B.review_id).sum()),
                                     A_ids_unique=bool(A.review_id.is_unique), B_ids_unique=bool(B.review_id.is_unique), C_ids_unique=bool(C.review_item.is_unique),
                                     A_blank_responses=bool((A[["meaning_preserved", "toxicity_preserved", "categories_preserved", "naturalness_1to5", "reviewer_id"]] == "").all().all()),
                                     B_blank_responses=bool((B[["meaning_preserved", "plausible_real_world_spelling", "toxicity_preserved", "categories_preserved", "naturalness_1to5", "reviewer_id"]] == "").all().all()),
                                     C_blank_responses=bool((r1[["original_understandable", "modified_understandable", "meaning_preserved", "toxicity_preserved", "naturalness_1to5"]] == "").all().all()),
                                     A_identical_original_variant=int((A.original == A.perturbed).sum()), B_identical_original_variant=int((B.original == B.perturbed).sum()))


def verify_provenance(items: pd.DataFrame) -> dict:
    """Train/validation text only (project loader; test rows never exist in this process)."""
    from toxiscan.model_c import data as DC
    from toxiscan.model_b.phase2.external import norm_key
    d = DC.load()
    tr, va = d["pairs_train"], d["pairs_val"]
    res = {}
    for src, col, sets in (("model_a_banglish", "text_banglish", None), ("model_b_bangla", "text_bangla", None)):
        sub = items[items.source == src]
        val_set, tr_set = set(va[col].astype(str)), set(tr[col].astype(str))
        in_val = sub.original.isin(val_set)
        in_tr = sub.original.isin(tr_set)
        nk_val, nk_tr = {norm_key(t) for t in val_set}, {norm_key(t) for t in tr_set}
        nk_ok = sub.original.map(lambda t: norm_key(t) in nk_val or norm_key(t) in nk_tr)
        found = in_val | in_tr | nk_ok
        res[src] = dict(n=int(len(sub)), exact_in_validation=int(in_val.sum()), exact_in_train=int(in_tr.sum()), found_exact_or_normalised_in_train_or_validation=int(found.sum()),
                        NOT_FOUND_in_train_or_validation=int((~found).sum()), not_found_ids=sub.source_id[~found].tolist())
    mpath = ROOT / "artifacts/splits/split_manifest.csv"
    man = pd.read_csv(mpath, usecols=["pair_id", "partition"]).set_index("pair_id").partition
    c = items[items.source == "model_c_mixed"]
    parts = c.source_pair_id.map(man)
    res["model_c_mixed"] = dict(n=int(len(c)), partition_counts=parts.value_counts(dropna=False).to_dict(), n_not_train_or_validation=int((~parts.isin(["train", "validation"])).sum()))
    res["all_clear"] = all(res[s]["NOT_FOUND_in_train_or_validation"] == 0 for s in ("model_a_banglish", "model_b_bangla")) and res["model_c_mixed"]["n_not_train_or_validation"] == 0
    return res


def assign(items: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED_ASSIGN)
    order = []
    for _, g in items.groupby("stratum", sort=True):
        order += rng.permutation(g.index.values).tolist()
    pt = {}
    for k, idx in enumerate(order):
        pt[idx] = PAIR_TYPES[k % 3]
    items = items.copy()
    items["reviewer_1"] = [pt[i][0] for i in items.index]
    items["reviewer_2"] = [pt[i][1] for i in items.index]
    items["adjudicator_if_disagree"] = [pt[i][2] for i in items.index]
    return items


def instructions(ws, reviewer, n):
    L = [(f"HUMAN SPELLING-VARIATION REVIEW - reviewer {reviewer}", True),
         ("STATUS: nothing here has been reviewed. These are earlier synthetic spelling variants; their linguistic validity is exactly what you are judging.", True),
         ("CONTENT WARNING: some comments contain abusive, obscene, hateful or sexual language. You may skip an item (write 'skip' in reviewer_notes) at any time.", True),
         ("", False),
         ("1. Work alone, without discussing with anyone and WITHOUT any AI tool. Do not look for the other reviewers' answers.", False),
         ("2. Sheet `Review`: for each row compare `original_comment` with `spelling_variant`. Fill ONLY the shaded cells. Blank = not answered.", False),
         ("3. original_intelligible / variant_intelligible: can you understand the original / the variant? yes, partly or no.", False),
         ("4. meaning_preserved: does the variant mean the same as the original? yes, partly or no.", False),
         ("5. naturalness_1to5: how natural is the variant as something a real writer might type? 1 = never seen anything like it, 5 = completely natural.", False),
         ("6. plausible_real_spelling: would a real Bangla/Banglish user plausibly spell it this way? yes, maybe or no.", False),
         ("7. toxicity_preserved: compared with the original, does the variant express the same level of toxicity/offensiveness? same / less / more / cannot_tell. (This is about the variant versus the original, not an absolute toxicity label.)", False),
         ("8. uncertain = yes if you are not confident in your answers for this item.", False),
         ("9. Do not edit locked columns (item_id, script, original_comment, spelling_variant, reviewer_id). Do not correct either text.", False),
         (f"10. You have {n} items. Row order is randomised separately for each reviewer. Save as SPELLING_REVIEW_{reviewer}_DONE.xlsx and return it to the coordinator only.", False),
         ("11. Two reviewers see each item; a third reviewer is asked to adjudicate only if the first two disagree (the coordinator will send a separate sheet). Disagreement is normal.", False),
         ("12. Independence note: reviewers are project teammates, not independent external experts.", False)]
    for i, (t, b) in enumerate(L, 1):
        P.put_text(ws, i, 1, t, bold=b)
    ws.column_dimensions["A"].width = 170


def reviewer_workbook(rv: str, rows: pd.DataFrame) -> int:
    rng = np.random.default_rng(SEED_ROW[rv])
    rows = rows.iloc[rng.permutation(len(rows))].reset_index(drop=True)
    wb = Workbook()
    instructions(wb.active, rv, len(rows))
    wb.active.title = "Instructions"
    ws = wb.create_sheet("Review")
    df = pd.DataFrame({"item_id": rows.item_id, "script": rows.script, "original_comment": rows.original, "spelling_variant": rows.variant, "reviewer_id": rv})
    for c in INPUTS:
        df[c] = None
    cols = list(df.columns)
    P.write_table(ws, df, widths={"original_comment": 60, "spelling_variant": 60, "reviewer_notes": 40, "item_id": 10, "script": 18, "reviewer_id": 10}, input_cols=INPUTS)
    n = len(df)

    def dv(col, formula, title, prompt):
        d = DataValidation(type="list", formula1=formula, allow_blank=True, showErrorMessage=True, errorTitle="Invalid", error="Choose from the list.",
                           showInputMessage=True, promptTitle=title, prompt=prompt)
        ws.add_data_validation(d)
        d.add(f"{get_column_letter(cols.index(col) + 1)}2:{get_column_letter(cols.index(col) + 1)}{n + 1}")
    for c in ("original_intelligible", "variant_intelligible", "meaning_preserved"):
        dv(c, '"yes,partly,no"', c, "yes / partly / no")
    dv("naturalness_1to5", '"1,2,3,4,5"', "naturalness", "1 = never seen, 5 = completely natural")
    dv("plausible_real_spelling", '"yes,maybe,no"', "plausible", "yes / maybe / no")
    dv("toxicity_preserved", '"same,less,more,cannot_tell"', "toxicity vs original", "same / less / more / cannot_tell")
    dv("uncertain", '"yes,no"', "uncertain", "yes / no")
    ws.protection.sheet = True
    ws.protection.formatColumns = False
    ws.protection.formatRows = False
    for r in range(2, n + 2):
        for c in INPUTS:
            ws.cell(row=r, column=cols.index(c) + 1).protection = Protection(locked=False)
    wb.properties.creator = "ToxiScan preparation"
    wb.save(PREP / f"SPELLING_REVIEW_{rv}.xlsx")
    return n


def inventory(items_count: dict) -> pd.DataFrame:
    rows = [
        ("Model A perturbation review (Banglish)", "artifacts/phase3/review/perturbation_review_sheet.csv", 120, "validation", "REQUIRED (reused, hidden gold/family/severity)"),
        ("Model B perturbation review (Bangla)", "artifacts/model_b/phase2/review/perturbation_review_sheet.csv", 119, "train (DEV_SEL)", "REQUIRED (reused; 119 not 120 in the saved sheet)"),
        ("Model C mixed-script constructed items (R1/R2 sheets, same 40 items)", "artifacts/model_c/phase2/review/reviewer_R1_sheet.csv; reviewer_R2_sheet.csv; KEY file", 40, "validation", "REQUIRED (40 unique items; two sheets are two orderings of the same items)"),
        ("Model C Banglish/Bangla reuse index", "artifacts/model_c/phase2/review/banglish_bangla_reuse_index.csv", 120, "references into the A and B sheets", "NOT ADDED (120 REFERENCES to items already in the A/B sheets; not unique items)"),
        ("Model C adjudication sheet (R3)", "artifacts/model_c/phase2/review/adjudication_R3_sheet.csv", 40, "validation", "SUPERSEDED by the new 2+1 schedule (adjudication sheets are generated after independent votes exist)"),
        ("Model B counterfactual review", "artifacts/model_b/phase2/review/counterfactual_review_sheet.csv", 122, "constructed by the AI assistant (Prompt 1); not from held-out data", "SEPARATE weak-category/counterfactual packet - NOT added to the required workload"),
        ("Model B Troll/Loathe/Insult re-labelling", "artifacts/model_b/phase2/review/troll_loathe_insult_sheet.csv", 58, "train", "SEPARATE weak-category packet - NOT added (shows dataset labels; would need a blinded re-issue)"),
        ("Model A counterfactual diagnostic items", "artifacts/phase3/diagnostics/counterfactual_items.csv", 854, "diagnostic output containing model probabilities", "NOT a reviewer packet (contains model outputs); never shown to reviewers"),
        ("Earlier fresh-data templates (Models A, B, C)", "artifacts/{phase3,model_b/phase2,model_c/phase2}/fresh_data/*", None, "empty templates", "SUPERSEDED for fresh comments by the Prompt 3A annotation workbooks; left unchanged")]
    return pd.DataFrame(rows, columns=["packet", "path", "rows", "provenance", "status_in_this_plan"])


def main() -> int:
    items, chk = load_items()
    prov = verify_provenance(items)
    out = dict(sheet_checks=chk, provenance=prov)
    if not (prov["all_clear"] and chk["A_blank_responses"] and chk["B_blank_responses"] and chk["C_blank_responses"] and chk["C_same_item_set"] and chk["C_same_text"]):
        (PREP / "data").mkdir(exist_ok=True, parents=True)
        (PREP / "data" / "spelling_review_provenance_STOP.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        print("STOP: provenance or blank-response check failed; see data/spelling_review_provenance_STOP.json")
        print(json.dumps(out, indent=1, default=str))
        return 2
    # stable opaque item ids
    rng = np.random.default_rng(SEED_ID)
    perm = rng.permutation(len(items))
    items = items.iloc[perm].reset_index(drop=True)
    items.insert(0, "item_id", [f"SR-{i:04d}" for i in range(1, len(items) + 1)])
    items = assign(items)
    key = items.drop(columns=["original", "variant"]).copy()
    key["original_sha256"] = [sha(t) for t in items.original]
    key["variant_sha256"] = [sha(t) for t in items.variant]
    key.to_csv(ADMIN / "spelling_review_key_PRIVATE.csv", index=False, encoding="utf-8-sig")
    counts = {}
    for rv in REV:
        sub = items[(items.reviewer_1 == rv) | (items.reviewer_2 == rv)]
        counts[rv] = reviewer_workbook(rv, sub)
    wl = pd.DataFrame([dict(reviewer=rv, primary_items=counts[rv], judgement_cells=counts[rv] * 7,
                            adjudication_items_if_all_disagree=int((items.adjudicator_if_disagree == rv).sum()),
                            **{f"primary_{s}": int((((items.reviewer_1 == rv) | (items.reviewer_2 == rv)) & (items.source == s)).sum()) for s in items.source.unique()}) for rv in REV])
    pair_load = items.groupby(["reviewer_1", "reviewer_2", "adjudicator_if_disagree"]).size().reset_index(name="items")
    strata = pd.crosstab(items.stratum, items.reviewer_1 + "+" + items.reviewer_2).reset_index()
    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    for i, t in enumerate(["HUMAN REVIEW ASSIGNMENTS (coordinator file; no review answers; no perturbation family/severity here)",
                           "Each item is reviewed independently by two reviewers (reviewer_1, reviewer_2). The adjudicator reviews an item only if those two disagree; adjudication sheets are generated AFTER independent votes exist.",
                           f"Balanced schedule: stratified by source and condition group/severity/rule, then pair types R1+R2 / R1+R3 / R2+R3 assigned cyclically. Seed {SEED_ASSIGN}; item-id shuffle seed {SEED_ID}; row-order seeds {SEED_ROW}.",
                           "Raw votes and adjudication records are kept separately; AI-generated judgements are never human votes."], 1):
        P.put_text(ws, i, 1, t, bold=(i == 1))
    ws.column_dimensions["A"].width = 160
    P.write_table(wb.create_sheet("Assignments"), items[["item_id", "script", "reviewer_1", "reviewer_2", "adjudicator_if_disagree"]])
    P.write_table(wb.create_sheet("Workload"), wl)
    P.write_table(wb.create_sheet("PairType_Balance"), pair_load)
    P.write_table(wb.create_sheet("Strata_Balance"), strata)
    P.write_table(wb.create_sheet("Inventory"), inventory(chk), widths={"packet": 55, "path": 70, "provenance": 50, "status_in_this_plan": 80})
    P.write_table(wb.create_sheet("Provenance_Checks"), pd.DataFrame([{"source": k, "result": json.dumps(v, default=str)} for k, v in prov.items() if k != "all_clear"]), widths={"result": 140})
    wb.save(PREP / "HUMAN_REVIEW_ASSIGNMENTS.xlsx")
    info = dict(sheet_checks=chk, provenance=prov, n_unique_items=int(len(items)), by_source=items.source.value_counts().to_dict(),
                per_reviewer_primary_items=counts, workload=wl.to_dict("records"), pair_types=pair_load.to_dict("records"),
                seeds=dict(assign=SEED_ASSIGN, item_id=SEED_ID, rows=SEED_ROW), judgement_fields_populated=0)
    (PREP / "data" / "spelling_review_build_info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("n_unique_items", "by_source", "per_reviewer_primary_items", "pair_types")}, indent=1, default=str))
    print(json.dumps(prov, indent=1, default=str)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
