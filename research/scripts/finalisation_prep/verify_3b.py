"""Prompt 3B: targeted closing checks + output checksum manifest. Read-only except analysis/OUTPUT_CHECKSUMS.json and analysis/closing_checks.json."""
import hashlib, json, re, subprocess, sys
from pathlib import Path
import pandas as pd
from openpyxl import load_workbook
ROOT = Path(__file__).resolve().parents[2]; HV = ROOT / "artifacts/finalisation/human_validation"; A = HV / "analysis"; CF = ROOT / "artifacts/finalisation/coordinated_final"
AUD = ROOT / "artifacts/finalisation/pretest/audit"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
R = {}
def chk(n, ok, d): R[n] = dict(passed=bool(ok), detail=d)
audit = json.loads((A / "annotation_audit.json").read_text(encoding="utf-8"))
# 1 supplied workbooks unchanged since the analysis recorded their hashes
cur = {k: sha(HV / k) for k in audit["sha256"]}
chk("01_all_supplied_annotation_workbooks_unchanged_since_analysis", cur == audit["sha256"], dict(n=len(cur)))
# 2 blank originals equal the 3A manifest / history
man = json.loads((HV / "preparation/PREPARATION_MANIFEST.json").read_text(encoding="utf-8"))["files"]
bw = audit["blank_workbook_findings"]
chk("02_blank_workbooks_R2_R3_intact_R1_overwrite_recorded_and_locked_columns_match_reference", bw["R2"]["has_any_filled_response_cell"] is False and bw["R3"]["has_any_filled_response_cell"] is False
    and sha(HV / "preparation/FRESH_ANNOTATION_R2.xlsx") == man["FRESH_ANNOTATION_R2.xlsx"]["sha256"] and sha(HV / "preparation/FRESH_ANNOTATION_R3.xlsx") == man["FRESH_ANNOTATION_R3.xlsx"]["sha256"]
    and bw["R1"]["identical_bytes_to_human_reviewed_file"] and all(v["locked_columns_equal_reference"] for v in bw.values()), bw)
chk("03_final_files_byte_identical_to_correction_drafts", all(audit["final_identical_to_correction_draft_bytes"].values()), audit["final_identical_to_correction_draft_bytes"])
# 4 no raw comment text in analysis outputs
master = pd.read_csv(HV / "preparation/ADMIN_PRIVATE/fresh_pool_master_PRIVATE.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
texts = [t for t in master.text if len(t) >= 15]
hits = []
for f in list(A.rglob("*.csv")) + list(A.rglob("*.json")) + list(A.rglob("*.md")) + list((ROOT / "reports").glob("FINALISATION_PROMPT_3B*.md")):
    if f.name == "OUTPUT_CHECKSUMS.json": continue
    b = f.read_text(encoding="utf-8-sig", errors="ignore")
    if any(t in b for t in texts): hits.append(f.name)
chk("04_no_raw_comment_text_in_analysis_outputs_or_report", not hits, hits)
# 5 labels blank-origin: privacy-held absent from consensus
cons = pd.read_csv(A / "consensus_reference_labels.csv")
chk("05_consensus_has_135_comments_and_no_privacy_held_ids", len(cons) == 135 and not ({"C028", "C039", "C040"} & set(cons.comment_id)), len(cons))
# 6 selection files hold no predictions, only ids/labels/flags; determinism via rerun
before = {f.name: sha(f) for f in list((A / "selection_proposed").glob("*.csv")) + [A / "consensus_reference_labels.csv", A / "fresh_sample_adequacy.csv", A / "annotation_agreement_summary.csv", A / "annotation_origin_ledger.csv"]}
subprocess.run([sys.executable, str(ROOT / "scripts/finalisation_prep/annotation_analysis.py")], check=True, capture_output=True)
after = {k: sha(next(A.rglob(k))) for k in before}
chk("06_analysis_deterministic_on_rerun_(selection_labels_adequacy_agreement_ledger)", before == after, "identical hashes")
sel = pd.read_csv(A / "selection_proposed/selected_ids_PROPOSED.csv")
chk("07_selection_is_banglish_only_12_12_prediction_blind", len(sel) == 24 and sel.script.eq("Banglish").all() and sel.consensus_class.value_counts().to_dict() == {"toxic": 12, "non_toxic": 12}
    and not any("pred" in c.lower() or "prob" in c.lower() for c in sel.columns), sel.consensus_class.value_counts().to_dict())
chk("08_no_fresh_evaluation_executed", not (HV / "fresh_evaluation").exists(), "no fresh_evaluation directory")
# sealed evaluation unchanged
out = json.loads((CF / "output_checksums.json").read_text(encoding="utf-8")); inner = json.loads((CF / "internal_output_checksums.json").read_text(encoding="utf-8"))
files = {**out.get("files", out), **inner.get("files", inner)}
bad = [k for k, v in files.items() if isinstance(v, str) and sha(CF / k) != v]
sys.path.insert(0, str(ROOT / "src"))
from toxiscan.finalisation.evaluator.ledger import Ledger
led = Ledger(CF / "coordinated_test_ledger.jsonl"); ev = [e["event"] for e in led.events()]
chk("09_coordinated_outputs_checksums_ledger_one_start_one_success", not bad and led.verify_chain() and led.state() == "completed" and len(ev) == 14 and ev.count("evaluation_started") == 1 and ev.count("evaluation_completed") == 1,
    dict(checked=len(files), mismatches=bad, events=len(ev)))
auth_ok = sha(CF / "AUTHORISATION.json") == "fd10db1c8d7c0c9a7aa778a03bad831d1b47f6a5db5a8c625b3b891d53145036"
m = json.loads((ROOT / "artifacts/finalisation/pretest/configs/evaluator_manifest_rev2.json").read_text(encoding="utf-8")); mf = m.get("files", m)
mb = [k for k, v in mf.items() if isinstance(v, str) and sha(ROOT / k) != v]
chk("10_authorisation_and_evaluator_manifest_rev2_unchanged", auth_ok and len(mf) == 174 and not mb, dict(entries=len(mf), mismatches=mb[:3]))
# closing protected audit vs opening
cl = AUD / "protected_hashes_p3b_close.csv"
if cl.exists():
    a = pd.read_csv(AUD / "protected_hashes_p3b_open.csv").set_index("path"); b = pd.read_csv(cl).set_index("path")
    ch = [p for p in a.index if p in b.index and a.loc[p, "sha256"] != b.loc[p, "sha256"]]
    ms = [p for p in a.index if p not in b.index]
    aj = json.loads(re.search(r"\{.*\}", (A / "logs/audit_p3b_close.out").read_text(encoding="utf-8"), re.S).group(0))
    chk("11_closing_protected_file_audit", not ch and not ms and aj["environment"]["identical_to_model_c_lock"] and aj["model_a_export"]["ok"] and aj["no_model_bc_test_outputs"]["ok"]
        and all(aj["model_b_prompt2"]["export_manifest_pins_ok"].values()) and all(aj["model_c_prompt2"]["export_manifest_pins_ok"].values()),
        dict(changed=ch, missing=ms, added=sorted(set(b.index) - set(a.index))))
else:
    chk("11_closing_protected_file_audit", False, "closing audit not yet run")
files_ = {p.relative_to(A).as_posix(): sha(p) for p in sorted(A.rglob("*")) if p.is_file() and p.name not in ("OUTPUT_CHECKSUMS.json", "closing_checks.json")}
(A / "OUTPUT_CHECKSUMS.json").write_text(json.dumps(files_, indent=1), encoding="utf-8")
(A / "closing_checks.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
for k, v in R.items(): print("PASS" if v["passed"] else "FAIL", k, "" if v["passed"] else v["detail"])
print(sum(v["passed"] for v in R.values()), "/", len(R))
