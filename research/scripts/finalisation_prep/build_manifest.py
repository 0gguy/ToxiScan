"""Prompt 3A section 8: machine-readable preparation manifest (hashes, roles, seeds, counts). Reads only preparation outputs."""
import hashlib, json, platform, sys
from pathlib import Path
import openpyxl, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; PREP = ROOT / "artifacts/finalisation/human_validation/preparation"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ROLE = {"FRESH_ANNOTATION_R": "reviewer-facing (one per reviewer; blinded; blank)", "SPELLING_REVIEW_R": "reviewer-facing (one per reviewer; blinded; blank)",
        "FRESH_SOURCE_VERIFICATION": "collector-facing (contains raw comments + source refs)", "FRESH_COLLECTION_AUDIT": "coordinator-only (no comment text)",
        "HUMAN_REVIEW_ASSIGNMENTS": "coordinator-only", "ADMIN_PRIVATE": "PRIVATE administrative mapping (never share with reviewers)",
        "ANNOTATION_CODEBOOK": "shareable guidance (PROPOSED)", "TEAMMATE_INSTRUCTIONS_BANGLA": "shareable guidance", "ANNOTATION_RETURN_INSTRUCTIONS": "shareable guidance",
        "FRESH_EVALUATION_PROTOCOL": "owner review (PROPOSED, not frozen)", "FRESH_COLLECTION_REMAINING_TASKS": "coordinator/collectors",
        "REPORTING_CORRECTIONS_LOG": "owner review", "report_history": "preserved v1 reports", "data": "supporting evidence", "logs": "execution logs"}
def role(rel):
    for k, v in ROLE.items():
        if k in rel: return v
    return "supporting"
files = {}
for p in sorted(PREP.rglob("*")):
    if p.is_file() and p.name != "PREPARATION_MANIFEST.json":
        rel = p.relative_to(PREP).as_posix(); files[rel] = dict(sha256=sha(p), bytes=p.stat().st_size, role=role(rel))
scripts = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted((ROOT / "scripts/finalisation_prep").glob("*.py"))}
ann = json.loads((PREP / "data/annotation_build_info.json").read_text(encoding="utf-8"))
spl = json.loads((PREP / "data/spelling_review_build_info.json").read_text(encoding="utf-8"))
aud = json.loads((PREP / "data/fresh_audit_summary.json").read_text(encoding="utf-8"))
man = dict(task="Finalisation Prompt 3A", created="2026-12-15", completion_status="PREPARATION_COMPLETE (simplified revision 1.1) - HUMAN ANNOTATION AND FRESH-DATA VALIDATION PENDING",
           revision="simplified 1.1: source re-verification, reserve collection and spelling review removed from completion requirements (artifacts preserved)", collection_methods_owner_reported="COLLECTION_METHODS_OWNER_REPORTED.md",
           blockers=["sample sufficiency unknown until genuine annotation (40/script target; 24 with >=12 per class contingency needs owner approval)", "provenance not independently re-verified (limitation)", "owner script/privacy review sheet pending (47 rows)",
                     "3 mixed-script comments held for an owner privacy decision", "protocol and codebook are PROPOSED, awaiting owner approval"],
           input_workbooks={n: sha(ROOT / n) for n in ("fresh_bangla_cleaned.xlsx", "fresh_banglish_cleaned.xlsx", "fresh_mixed_script_cleaned.xlsx")},
           counts=dict(candidates=aud["total_candidates"], per_pool={a["pool"]: a["original_candidate_count"] for a in aud["adequacy"]}, screen_status=aud["screen_status"],
                       confirmed_eligible=0, in_reviewer_workbooks=ann["n_in_reviewer_workbooks"], held_for_privacy=ann["held_ids"],
                       spelling_unique_items=spl["n_unique_items"], spelling_per_reviewer=spl["per_reviewer_primary_items"]),
           seeds=dict(annotation_row_order=ann["seeds"], spelling=spl["seeds"], fresh_selection_seed_proposed=4662026, master=20261215),
           protocol_sha256=sha(PREP / "FRESH_EVALUATION_PROTOCOL.md"), codebook_sha256={n: sha(PREP / n) for n in ("ANNOTATION_CODEBOOK_ENGLISH.md", "ANNOTATION_CODEBOOK_BANGLA.md")},
           judgement_fields_populated=0, model_inference_run=False, network_used=False, git_operations=False,
           environment=dict(python=platform.python_version(), pandas=pd.__version__, openpyxl=openpyxl.__version__, platform=platform.platform()),
           scripts=scripts, files=files)
(PREP / "PREPARATION_MANIFEST.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
print(len(files), "files hashed;", len(scripts), "scripts")
