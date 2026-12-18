"""Prompt 3A section 9: focused validation of the preparation outputs + read-only integrity checks.

Does NOT run the pre-evaluation test suite, any evaluator, any model, or any network call. Writes only preparation/data/validation_results.json.
Usage: .venv/Scripts/python.exe scripts/finalisation_prep/validate_preparation.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
import unicodedata
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import codebook_content as CB  # noqa: E402
import prep_common as P  # noqa: E402

PREP, ADMIN, ROOT = P.PREP, P.PREP / "ADMIN_PRIVATE", P.ROOT
CF = ROOT / "artifacts/finalisation/coordinated_final"
AUD = ROOT / "artifacts/finalisation/pretest/audit"
R = {}


def check(name):
    def deco(fn):
        try:
            res = fn()
            R[name] = dict(passed=bool(res[0]), detail=res[1])
        except Exception as e:  # a crashing check is a FAILED check, never silently skipped
            R[name] = dict(passed=False, detail=f"EXCEPTION {type(e).__name__}: {e}")
        return fn
    return deco


def sha(p):
    return P.sha256_file(Path(p))


def cells(path, sheets=None):
    wb = load_workbook(path)
    for ws in wb:
        if sheets and ws.title not in sheets:
            continue
        for row in ws.iter_rows():
            for c in row:
                yield ws.title, c


def sheet_df(path, title):
    ws = load_workbook(path)[title]
    rows = list(ws.iter_rows(values_only=True))
    return pd.DataFrame(rows[1:], columns=list(rows[0]))


master = pd.read_csv(ADMIN / "fresh_pool_master_PRIVATE.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
included = master[master.include_in_reviewer_workbooks_by_default.str.lower() == "true"]
held = master[master.privacy_hold_from_reviewers.str.lower() == "true"]
LABELS = P.load_labels_authoritative()
ANN_FILES = {r: PREP / f"FRESH_ANNOTATION_{r}.xlsx" for r in ("R1", "R2", "R3")}
SPL_FILES = {r: PREP / f"SPELLING_REVIEW_{r}.xlsx" for r in ("R1", "R2", "R3")}
NEW_XLSX = [PREP / n for n in ("FRESH_COLLECTION_AUDIT.xlsx", "FRESH_SOURCE_VERIFICATION.xlsx", "HUMAN_REVIEW_ASSIGNMENTS.xlsx")] + list(ANN_FILES.values()) + list(SPL_FILES.values())


@check("01_input_workbooks_byte_identical_to_opening_snapshot")
def _():
    snap = pd.read_csv(AUD / "protected_hashes_p3a_open.csv").set_index("path")
    out = {}
    for n in ("fresh_bangla_cleaned.xlsx", "fresh_banglish_cleaned.xlsx", "fresh_mixed_script_cleaned.xlsx"):
        out[n] = (sha(ROOT / n) == snap.loc[n, "sha256"])
    return all(out.values()), out


@check("02_comment_text_preserved_exactly_in_reviewer_workbooks")
def _():
    orig = {}
    for name in P.POOLS:
        c, *_ = P.load_pool(name)
        orig.update(dict(zip(c.comment_id, c.comment_text.astype(str))))
    bad, n = [], 0
    for r, f in ANN_FILES.items():
        d = sheet_df(f, "Annotation")
        for cid, t in zip(d.comment_id, d.comment_text):
            n += 1
            if orig[cid] != t:
                bad.append((r, cid))
    red = pd.read_csv(ADMIN / "redaction_log.csv")
    return not bad and len(red) == 0, dict(rows_compared=n, mismatches=bad[:5], redactions_recorded=len(red))


@check("03_stable_ids_row_mapping_and_common_candidate_items")
def _():
    sets, orders = {}, {}
    mp = pd.read_csv(ADMIN / "annotation_row_mapping_PRIVATE.csv")
    ok_map = True
    for r, f in ANN_FILES.items():
        d = sheet_df(f, "Annotation")
        sets[r] = set(d.comment_id)
        orders[r] = d.comment_id.tolist()
        m = mp[mp.reviewer == r].sort_values("item_no")
        ok_map &= (m.comment_id.tolist() == d.comment_id.tolist()) and (m.item_no.tolist() == d.item_no.tolist())
    common = sets["R1"] == sets["R2"] == sets["R3"] == set(included.comment_id)
    diff_orders = orders["R1"] != orders["R2"] and orders["R1"] != orders["R3"] and orders["R2"] != orders["R3"]
    return common and ok_map and diff_orders and not (sets["R1"] & set(held.comment_id)), \
        dict(n_items=len(sets["R1"]), common_set=common, mapping_matches_workbooks=ok_map, orders_differ=diff_orders, privacy_held_absent=not (sets["R1"] & set(held.comment_id)))


@check("04_annotation_and_review_fields_blank")
def _():
    filled = 0
    for f, sheet, cols in [(ANN_FILES[r], "Annotation", ["script_check", "binary_label"] + LABELS + ["uncertain", "uncertainty_reason", "context_needed", "skip_comment", "reviewer_notes"]) for r in ANN_FILES] + \
                           [(SPL_FILES[r], "Review", ["original_intelligible", "variant_intelligible", "meaning_preserved", "naturalness_1to5", "plausible_real_spelling", "toxicity_preserved", "uncertain", "reviewer_notes"]) for r in SPL_FILES]:
        d = sheet_df(f, sheet)
        for c in cols:
            filled += int(d[c].notna().sum())
    return filled == 0, dict(filled_input_cells=filled)


FORBIDDEN_HEADERS = re.compile(r"(pred|prob|score|label_prov|provisional|gold|family|families|severity|edits|rule|kind|model|source|topic|platform|collector|url|link|condition|group|audit|status)", re.I)


@check("05_reviewer_workbooks_leak_no_labels_predictions_or_metadata")
def _():
    issues = []
    exp_ann = ["item_no", "comment_id", "expected_script", "comment_text", "reviewer_id", "script_check", "binary_label"] + LABELS + ["uncertain", "uncertainty_reason", "context_needed", "skip_comment", "reviewer_notes"]
    exp_spl = ["item_id", "script", "original_comment", "spelling_variant", "reviewer_id", "original_intelligible", "variant_intelligible", "meaning_preserved",
               "naturalness_1to5", "plausible_real_spelling", "toxicity_preserved", "uncertain", "reviewer_notes"]
    for r, f in ANN_FILES.items():
        hdr = list(sheet_df(f, "Annotation").columns)
        if hdr != exp_ann:
            issues.append((f.name, "header"))
    for r, f in SPL_FILES.items():
        hdr = list(sheet_df(f, "Review").columns)
        if hdr != exp_spl:
            issues.append((f.name, "header"))
    for f in list(ANN_FILES.values()) + list(SPL_FILES.values()):
        wb = load_workbook(f)
        if any(ws.sheet_state != "visible" for ws in wb) or wb.defined_names:
            issues.append((f.name, "hidden sheet or defined name"))
        for sh, c in cells(f):
            if c.hyperlink is not None or c.comment is not None:
                issues.append((f.name, sh, c.coordinate, "hyperlink/comment"))
            if sh in ("Instructions", "Categories") and isinstance(c.value, str) and re.search(r"https?://|B4cal|R9c|C3aug|B2b|F5c|XLM|probabilit|provisional label|youtube|facebook|instagram", c.value, re.I):
                issues.append((f.name, sh, c.coordinate, "forbidden term"))
        # metadata in sheet cells of the data sheet: only expected header words
    sp = pd.read_csv(ADMIN / "spelling_review_key_PRIVATE.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    fam = set(sp.families[sp.families != ""]) | set(sp.rule[sp.rule != ""])
    leak = []
    for r, f in SPL_FILES.items():
        d = sheet_df(f, "Review")
        for col in ("script",):
            if not set(d[col]) <= {"Banglish", "Bangla", "Mixed (constructed)"}:
                leak.append((r, col))
    return not issues and not leak, dict(issues=issues[:5], leak=leak, header_ok=not any(i[1] == "header" for i in issues))


@check("06_spelling_review_assignments_complete_and_balanced")
def _():
    key = pd.read_csv(ADMIN / "spelling_review_key_PRIVATE.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    a = sheet_df(PREP / "HUMAN_REVIEW_ASSIGNMENTS.xlsx", "Assignments")
    sets = {r: set(sheet_df(f, "Review").item_id) for r, f in SPL_FILES.items()}
    ok_two = all(sum(i in sets[r] for r in sets) == 2 for i in a.item_id)
    distinct = all(len({x.reviewer_1, x.reviewer_2, x.adjudicator_if_disagree}) == 3 for x in a.itertuples())
    expect = {r: {x.item_id for x in a.itertuples() if r in (x.reviewer_1, x.reviewer_2)} for r in sets}
    match = all(expect[r] == sets[r] for r in sets)
    cnt = {r: len(sets[r]) for r in sets}
    pairs = a.groupby(["reviewer_1", "reviewer_2"]).size().to_dict()
    src = key.source.value_counts().to_dict()
    return (ok_two and distinct and match and set(cnt.values()) == {186} and set(pairs.values()) == {93} and len(a) == 279 and src == {"model_a_banglish": 120, "model_b_bangla": 119, "model_c_mixed": 40}), \
        dict(each_item_in_exactly_two_workbooks=ok_two, adjudicator_distinct=distinct, workbook_matches_schedule=match, items_per_reviewer=cnt, pair_type_counts={str(k): v for k, v in pairs.items()}, by_source=src)


@check("07_spelling_items_have_verified_train_or_validation_provenance")
def _():
    info = json.loads((PREP / "data/spelling_review_build_info.json").read_text(encoding="utf-8"))
    p = info["provenance"]
    return p["all_clear"] and info["judgement_fields_populated"] == 0, dict(model_a=p["model_a_banglish"]["found_exact_or_normalised_in_train_or_validation"], model_b=p["model_b_bangla"]["found_exact_or_normalised_in_train_or_validation"], model_c_partitions=p["model_c_mixed"]["partition_counts"])


@check("08_codebook_categories_match_authoritative_label_definitions")
def _():
    out = {}
    for f in ("ANNOTATION_CODEBOOK_ENGLISH.md", "ANNOTATION_CODEBOOK_BANGLA.md"):
        t = (PREP / f).read_text(encoding="utf-8")
        heads = [re.match(r"### ([A-Za-z-]+)", ln).group(1) for ln in t.splitlines() if re.match(r"### [A-Za-z-]+", ln)]
        out[f] = heads == LABELS
    wb_cols = all(list(sheet_df(f, "Annotation").columns)[7:16] == LABELS for f in ANN_FILES.values())
    out["workbook_category_columns"] = wb_cols
    out["codebook_keys_match"] = list(CB.CATS) == LABELS
    return all(out.values()), out


@check("09_codebook_examples_are_invented_and_not_in_any_pool_or_corpus")
def _():
    from toxiscan.model_b.phase2.external import norm_key
    ex = [t for c in CB.CATS.values() for t, *_ in c["examples"]]
    pool = {norm_key(t) for t in master.text}
    corpus = set()
    for f in ("Banglish.xlsx", "Bangla.xlsx"):
        corpus |= {norm_key(t) for t in pd.read_excel(ROOT / f, usecols=["Text"])["Text"].astype(str)}
    hits = [t for t in ex if norm_key(t) in pool or norm_key(t) in corpus]
    return not hits, dict(n_examples=len(ex), collisions=len(hits))


@check("10_protocol_blocks_prediction_guided_selection_and_defines_scope")
def _():
    t = (PREP / "FRESH_EVALUATION_PROTOCOL.md").read_text(encoding="utf-8")
    req = ["Forbidden inputs", "not** an eligibility requirement", "script_check", "never converted to 0", "explicitly `unresolved`", "class-stratified resampling", "at least 3 categories are evaluable", "Claude-assisted browsing", "not independently re-verified", "model predictions, probabilities, confidence scores, model disagreement", "4662026", "Round-robin", "before any prediction",
           "Replacement rule", "only before predictions are generated", "reserve pool", "exclusion ledger", "24", "at least 12", "explicit written owner approval",
           "Banglish only", "unsupported inputs", "does **not** provide an A+B specialist", "No perturbation", "NOT YET APPROVED"]
    found = {k: (k.lower() in t.lower() or k.replace("**", "").lower() in t.lower().replace("**", "")) for k in req}
    return all(found.values()), {k: v for k, v in found.items() if not v} or "all required clauses present"


@check("11_all_new_workbooks_are_text_safe_and_openable")
def _():
    issues, n_cells = [], 0
    for f in NEW_XLSX:
        wb = load_workbook(f)
        for sh, c in cells(f):
            if c.value is None:
                continue
            n_cells += 1
            if c.data_type == "f":
                issues.append((f.name, sh, c.coordinate, "formula"))
            if isinstance(c.value, str) and len(c.value) > 32000:
                issues.append((f.name, sh, c.coordinate, "too long"))
    # round-trip a hostile string through the writer
    wb = Workbook(); ws = wb.active
    for i, s in enumerate(["=1+1", "+SUM(A1)", "-2+3", "@cmd", "\tx", "=HYPERLINK(\"http://x\")"], 1):
        P.put_text(ws, i, 1, s)
    with tempfile.TemporaryDirectory() as d:
        wb.save(Path(d) / "t.xlsx")
        w2 = load_workbook(Path(d) / "t.xlsx")
        rt = all(w2.active.cell(row=i, column=1).data_type == "s" and w2.active.cell(row=i, column=1).value == s for i, s in enumerate(["=1+1", "+SUM(A1)", "-2+3", "@cmd", "\tx", "=HYPERLINK(\"http://x\")"], 1))
    dv_ok = all(len(load_workbook(f)["Annotation"].data_validations.dataValidation) >= 13 for f in ANN_FILES.values()) and \
        all(load_workbook(f)["Review"].data_validations.dataValidation for f in SPL_FILES.values())
    prot = all(load_workbook(f)["Annotation"].protection.sheet for f in ANN_FILES.values()) and all(load_workbook(f)["Review"].protection.sheet for f in SPL_FILES.values())
    return not issues and rt and dv_ok and prot, dict(files=len(NEW_XLSX), nonempty_cells=n_cells, formula_cells=len([i for i in issues if i[3] == "formula"]), hostile_string_roundtrip=rt, dropdowns_present=dv_ok, protected=prot)


@check("12_no_raw_comment_text_in_audit_workbook_or_documents")
def _():
    texts = [t for t in master.text if len(t) >= 15]
    hits = []
    blobs = {"FRESH_COLLECTION_AUDIT.xlsx": "\n".join(str(c.value) for _, c in cells(PREP / "FRESH_COLLECTION_AUDIT.xlsx") if c.value is not None)}
    for f in PREP.glob("*.md"):
        blobs[f.name] = f.read_text(encoding="utf-8")
    for f in (ROOT / "reports").glob("FINALISATION_PROMPT_3A*.md"):
        blobs[f.name] = f.read_text(encoding="utf-8")
    blobs["HUMAN_REVIEW_ASSIGNMENTS.xlsx"] = "\n".join(str(c.value) for _, c in cells(PREP / "HUMAN_REVIEW_ASSIGNMENTS.xlsx") if c.value is not None)
    for name, b in blobs.items():
        for t in texts:
            if t in b:
                hits.append(name)
                break
    return not hits, dict(blobs_checked=list(blobs), files_with_raw_comment_text=hits)


@check("13_privacy_held_comments_absent_from_reviewer_files")
def _():
    ids = set(held.comment_id)
    present = [f.name for f in ANN_FILES.values() if ids & set(sheet_df(f, "Annotation").comment_id)]
    return not present, dict(held_ids=sorted(ids), present_in=present)


@check("14_sealed_coordinated_outputs_byte_identical")
def _():
    out = json.loads((CF / "output_checksums.json").read_text(encoding="utf-8"))
    inner = json.loads((CF / "internal_output_checksums.json").read_text(encoding="utf-8"))
    files = out.get("files", out)
    bad = [k for k, v in {**files, **inner.get("files", inner)}.items() if isinstance(v, str) and (not (CF / k).exists() or sha(CF / k) != v)]
    ref = json.loads((ROOT / "artifacts/finalisation/coordinated_reporting/post_run_verification.json").read_text(encoding="utf-8"))
    known = {"AUTHORISATION.json": "fd10db1c8d7c0c9a7aa778a03bad831d1b47f6a5db5a8c625b3b891d53145036", "coordinated_test_ledger.jsonl": ref["ledger"]["sha256"]}
    kb = {k: sha(CF / k) == v for k, v in known.items()}
    return not bad and all(kb.values()), dict(manifest_files_checked=len(files) + len(inner.get("files", inner)), mismatches=bad, known_hashes=kb, lock=(CF / "coordinated_evaluation.lock").read_text(encoding="utf-8")[:60])


@check("15_ledger_chain_one_start_one_success")
def _():
    from toxiscan.finalisation.evaluator.ledger import Ledger
    led = Ledger(CF / "coordinated_test_ledger.jsonl")
    ev = [e["event"] for e in led.events()]
    return led.verify_chain() and led.state() == "completed" and len(ev) == 14 and ev.count("evaluation_started") == 1 and ev.count("evaluation_completed") == 1 and \
        not any(e in ev for e in ("evaluation_failed", "evaluation_completed_external_incomplete")), dict(n_events=len(ev), state=led.state(), events=ev)


@check("16_evaluator_manifest_rev2_174_entries_unchanged")
def _():
    m = json.loads((ROOT / "artifacts/finalisation/pretest/configs/evaluator_manifest_rev2.json").read_text(encoding="utf-8"))
    files = m.get("files", m)
    bad = [k for k, v in files.items() if isinstance(v, str) and (not (ROOT / k).exists() or sha(ROOT / k) != v)]
    return len(files) == 174 and not bad, dict(entries=len(files), mismatches=bad[:3])


@check("17_report_numbers_match_saved_comparison_tables")
def _():
    t = (ROOT / "reports/COORDINATED_FINAL_EVALUATION_REPORT.md").read_text(encoding="utf-8").replace("−", "-")
    miss = []
    for f, idc in (("comparisons_primary.csv", "id"), ("comparisons_secondary.csv", "id")):
        d = pd.read_csv(CF / f)
        for r in d.itertuples():
            est = f"{r.estimate:+.4f}".replace("+", "") if r.estimate < 0 else f"{r.estimate:.4f}"
            holm = f"{r.p_holm:.3f}"
            if est not in t and f"{r.estimate:+.4f}" not in t:
                miss.append((r.id, "estimate", est))
            if holm not in t and f"{r.p_holm:.2f}" not in t and r.p_holm != 1.0:
                miss.append((r.id, "p_holm", holm))
    ledger_ok = "**14 events**" in t and "| 14 | `evaluation_completed`" in t
    boc_ok = all(s in t for s in ("44,001", "390 unique", "43,611"))
    return not miss and ledger_ok and boc_ok, dict(missing=miss, ledger_14_events_stated=ledger_ok, boc_arithmetic_stated=boc_ok)


@check("18_prep_scripts_use_no_network_and_no_model_inference")
def _():
    bad = []
    for f in (ROOT / "scripts/finalisation_prep").glob("*.py"):
        if f.name == "validate_preparation.py":
            continue
        s = f.read_text(encoding="utf-8")
        for pat in (r"^\s*(import|from)\s+(requests|urllib|socket|http\.client|httpx|aiohttp|torch|transformers|joblib|onnx|tensorflow|anthropic|openai)\b",):
            if re.search(pat, s, re.M):
                bad.append(f.name)
    return not bad, dict(offending=bad)


@check("19_closing_protected_file_audit_clean")
def _():
    close = AUD / "protected_hashes_p3as_close.csv"
    if not close.exists():
        return False, "closing audit (stage p3as_close) not yet run"
    a = pd.read_csv(AUD / "protected_hashes_p3a_close.csv").set_index("path")
    b = pd.read_csv(close).set_index("path")
    changed = [p for p in a.index if p in b.index and a.loc[p, "sha256"] != b.loc[p, "sha256"]]
    missing = [p for p in a.index if p not in b.index]
    added = sorted(set(b.index) - set(a.index))
    aj = json.loads(re.search(r"\{.*\}", (PREP / "logs/audit_p3as_close.out").read_text(encoding="utf-8"), re.S).group(0))
    # 3A-v1 scripts/tests that the simplified revision intentionally edits are listed explicitly (old copies preserved in history_3A_v1/)
    intended = {"scripts/finalisation_prep/build_annotation_workbooks.py", "scripts/finalisation_prep/validate_preparation.py", "scripts/finalisation_prep/codebook_content.py"}
    unexpected = [p for p in changed if p not in intended]
    return not unexpected and not missing and aj["environment"]["identical_to_model_c_lock"], dict(intended_script_edits=[p for p in changed if p in intended], unexpected_changes=unexpected, missing=missing, added=added,
        model_a_export_ok=aj["model_a_export"]["ok"], model_a_test_ledger_ok=aj["model_a_test_ledger_and_outputs"]["ok"], no_bc_test_outputs_ok=aj["no_model_bc_test_outputs"]["ok"],
        model_b_exports_pinned=aj["model_b_prompt2"]["export_manifest_pins_ok"], model_c_exports_pinned=aj["model_c_prompt2"]["export_manifest_pins_ok"])


@check("20_owner_review_sheet_covers_flagged_comments_and_is_blank")
def _():
    o = sheet_df(PREP / "OWNER_SCRIPT_PRIVACY_REVIEW.xlsx", "Review")
    exp = set(master.comment_id[(master.script_status == "NEEDS_HUMAN_SCRIPT_CHECK") | (master.privacy_hold_from_reviewers.str.lower() == "true") | (master.possible_name_tokens.astype(int) > 0)])
    blank = all(o[c].notna().sum() == 0 for c in ("script_decision", "privacy_decision", "redacted_text", "owner_notes"))
    held_present = {"C028", "C039", "C040"} <= set(o.comment_id)
    return set(o.comment_id) == exp and blank and held_present and o.comment_id.is_unique, dict(rows=len(o), expected=len(exp), blank_decisions=blank)


@check("21_previous_preparation_versions_preserved")
def _():
    h = PREP / "history_3A_v1"
    bad = []
    for ln in (h / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        d, n = ln.split(None, 1)
        n = n.strip().lstrip("*")
        if sha(h / n) != d:
            bad.append(n)
    return not bad and (h / "FRESH_ANNOTATION_R1.xlsx").exists(), dict(mismatches=bad)


@check("22_spelling_and_source_verification_artifacts_preserved_unchanged")
def _():
    m = json.loads((PREP / "history_3A_v1/PREPARATION_MANIFEST.json").read_text(encoding="utf-8"))["files"]
    keep = [k for k in m if k.startswith("SPELLING_REVIEW_") or k in ("HUMAN_REVIEW_ASSIGNMENTS.xlsx", "FRESH_SOURCE_VERIFICATION.xlsx", "FRESH_COLLECTION_AUDIT.xlsx") or k.startswith("ADMIN_PRIVATE/spelling")]
    bad = [k for k in keep if sha(PREP / k) != m[k]["sha256"]]
    return len(keep) >= 6 and not bad, dict(checked=len(keep), changed=bad)


@check("23_instructions_codebooks_protocol_consistent")
def _():
    t = {f: (PREP / f).read_text(encoding="utf-8") for f in ("ANNOTATION_CODEBOOK_ENGLISH.md", "ANNOTATION_CODEBOOK_BANGLA.md", "TEAMMATE_INSTRUCTIONS_BANGLA.md", "ANNOTATION_RETURN_INSTRUCTIONS.md", "FRESH_EVALUATION_PROTOCOL.md")}
    ok = {f: "script_check" in v for f, v in t.items()}
    ok["blank_not_zero_en"] = "never counted as 0" in t["ANNOTATION_CODEBOOK_ENGLISH.md"]
    ok["no_mandatory_source_verification_in_teammate_docs"] = "বাধ্যতামূলক নয়" in t["TEAMMATE_INSTRUCTIONS_BANGLA.md"] and "not required" in t["ANNOTATION_RETURN_INSTRUCTIONS.md"]
    return all(ok.values()), ok


def main() -> int:
    (PREP / "data").mkdir(exist_ok=True, parents=True)
    (PREP / "data/validation_results.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
    n_pass = sum(v["passed"] for v in R.values())
    for k, v in R.items():
        print(("PASS " if v["passed"] else "FAIL "), k, "" if v["passed"] else v["detail"])
    print(f"{n_pass}/{len(R)} checks passed")
    return 0 if n_pass == len(R) else 1


if __name__ == "__main__":
    raise SystemExit(main())
