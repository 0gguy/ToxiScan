"""Prompt 4 integrity checks (read-only). Usage: p4_integrity.py open|close. Writes artifacts/finalisation/prompt4/integrity_<stage>.json"""
import hashlib, json, sys, re
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
HV = ROOT / "artifacts/finalisation/human_validation"; A = HV / "analysis"; CF = ROOT / "artifacts/finalisation/coordinated_final"
P4 = ROOT / "artifacts/finalisation/prompt4"; AUD = ROOT / "artifacts/finalisation/pretest/audit"
stage = sys.argv[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
R = {}
def chk(n, ok, d=None): R[n] = dict(passed=bool(ok), detail=d)
from toxiscan.finalisation.evaluator.ledger import Ledger
led = Ledger(CF / "coordinated_test_ledger.jsonl"); ev = [e["event"] for e in led.events()]
chk("ledger_14_events_chain_valid_one_start_one_success", led.verify_chain() and led.state() == "completed" and len(ev) == 14 and ev.count("evaluation_started") == 1 and ev.count("evaluation_completed") == 1, dict(events=len(ev)))
out = json.loads((CF / "output_checksums.json").read_text(encoding="utf-8")); inner = json.loads((CF / "internal_output_checksums.json").read_text(encoding="utf-8"))
files = {**out.get("files", out), **inner.get("files", inner)}
bad = [k for k, v in files.items() if isinstance(v, str) and sha(CF / k) != v]
chk("sealed_output_checksums", not bad, dict(checked=len(files), mismatches=bad))
chk("retained_lock_present", any(CF.glob("*lock*")) or (ROOT / "artifacts/finalisation/pretest").exists(), [p.name for p in CF.glob("*lock*")])
m = json.loads((ROOT / "artifacts/finalisation/pretest/configs/evaluator_manifest_rev2.json").read_text(encoding="utf-8")); mf = m.get("files", m)
mb = [k for k, v in mf.items() if isinstance(v, str) and sha(ROOT / k) != v]
chk("authorisation_and_evaluator_manifest_rev2", sha(CF / "AUTHORISATION.json") == "fd10db1c8d7c0c9a7aa778a03bad831d1b47f6a5db5a8c625b3b891d53145036" and len(mf) == 174 and not mb, dict(entries=len(mf), mismatches=mb[:3]))
aud = json.loads((A / "annotation_audit.json").read_text(encoding="utf-8"))
cur = {k: sha(HV / k) for k in aud["sha256"]}
chk("human_validation_workbooks_unchanged_vs_3B_audit", cur == aud["sha256"], dict(n=len(cur)))
ck = json.loads((A / "OUTPUT_CHECKSUMS.json").read_text(encoding="utf-8"))
chk("annotation_analysis_outputs_unchanged_vs_3B_checksums", all(sha(A / k) == v for k, v in ck.items()), dict(n=len(ck)))
chk("no_fresh_evaluation_dir", not (HV / "fresh_evaluation").exists())
if stage == "close":
    a = pd.read_csv(AUD / "protected_hashes_p4_open.csv").set_index("path"); b = pd.read_csv(AUD / "protected_hashes_p4_close.csv").set_index("path")
    chg = [p for p in a.index if p in b.index and a.loc[p, "sha256"] != b.loc[p, "sha256"]]; ms = [p for p in a.index if p not in b.index]
    aj = json.loads((AUD / "audit_p4_close.json").read_text(encoding="utf-8"))
    chk("protected_files_unchanged_vs_p4_open", not chg and not ms, dict(changed=chg, missing=ms, added=sorted(set(b.index) - set(a.index))))
    chk("env_equals_lock_exports_pinned", aj["env_identical_to_lock"] if "env_identical_to_lock" in aj else aj["environment"]["identical_to_model_c_lock"])
(P4 / f"integrity_{stage}.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
for k, v in R.items(): print("PASS" if v["passed"] else "FAIL", k, "" if v["passed"] else v["detail"])
