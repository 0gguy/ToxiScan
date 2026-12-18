"""§14 / §18-19 Evaluator manifest, readiness checkpoint, inert authorisation template and guide.

The evaluator manifest pins (a) every Python source file under src/toxiscan (the coordinated evaluator AND every Model A/B/C
module it imports - the frozen bundles do not hash their source code, see the standalone audit) plus the entry script, and
(b) the four frozen configuration files. The readiness checkpoint pins the manifest; the template carries the real hashes but is
INERT (template=true, non-approval statement, invalid run id and dates, placeholder owner) and sits outside the only path the
evaluator recognises. No real authorisation file is created here or anywhere in Finalisation Prompt 1.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from . import audit as AU
from . import cfg as F
from .evaluator.context import AUTH_SCHEMA, COORDINATED_PROTOCOL_ID, READY, RUN_ID_PATTERN, SCOPE

BLOCKED = "BLOCKED"


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


COMPAT_FILES = ("artifacts/finalisation/pretest/compat/model_c_external_predictions_compat.npz",
                "artifacts/finalisation/pretest/compat/model_b_boc_predictions_compat.npz")


def manifest_files() -> list[Path]:
    """Every src/toxiscan source + the entry script + (rev1) the eight per-system Model A threshold files + (rev2) the two
    pickle-free external compat artifacts."""
    from .evaluator.data import MODEL_A_THRESHOLD_FILES
    src = sorted(p for p in (F.ROOT / "src" / "toxiscan").rglob("*.py") if "__pycache__" not in p.parts)
    thr = [F.ROOT / rel for rel in MODEL_A_THRESHOLD_FILES.values()]
    return src + [F.ROOT / "scripts" / "coordinated_final_evaluate.py"] + thr + [F.ROOT / rel for rel in COMPAT_FILES]


def config_paths() -> dict:
    c = F.CONFIGS
    return {"protocol": c / "coordinated_evaluation_protocol.json", "candidate_inventory": c / "candidate_inventory.json",
            "comparison_plan": c / "comparison_plan.json", "external_overlap_plan": c / "external_overlap_plan.json",
            "failure_policy": c / F.FAILURE_POLICY_NAME, "external_compat": c / F.EXTERNAL_COMPAT_NAME}


def build_template(hashes: dict) -> dict:
    """INERT template: real hashes, but every approval field is deliberately invalid."""
    return {"template": True,
            "_instructions": f"INERT TEMPLATE ({F.REVISION}) - see {F.GUIDE_PATH.name}. Copy to artifacts/finalisation/coordinated_final/"
                             "AUTHORISATION.json ONLY as the owner, DELETE this '_instructions' key and the 'template' key completely "
                             "(the guard refuses either key, even template=false), replace every placeholder, use a new run id, "
                             "and re-check every hash against the files on disk at that moment.",
            "schema": AUTH_SCHEMA,
            "owner_approval": "NOT_APPROVED_TEMPLATE_PLACEHOLDER",
            "owner_name": "PLACEHOLDER_OWNER_NAME",
            "approval_date": "YYYY-MM-DD",
            "owner_approval_date": "YYYY-MM-DD",
            "scope": SCOPE,
            "run_id": "COORD-YYYYMMDD-NN",
            "coordinated_protocol": COORDINATED_PROTOCOL_ID,
            **hashes}


def _evidence(name):
    p = F.EVIDENCE / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _auth_stale(new_manifest_sha: str) -> tuple[bool, str]:
    """The owner's existing authorisation (if any) must NOT be able to authorise this revision."""
    if not F.AUTH_PATH.exists():
        return True, "absent"
    try:
        a = json.loads(F.AUTH_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return True, "present but not valid JSON"
    if a.get("evaluator_manifest_sha256") != new_manifest_sha:
        return True, f"present and stale (pins evaluator manifest {str(a.get('evaluator_manifest_sha256'))[:8]}..., active is {new_manifest_sha[:8]}...)"
    return False, "present and pins the NEW manifest - refusing to build a checkpoint over an authorisation that predates it"


def _gates(new_manifest_sha: str, files: dict) -> dict:
    from .evaluator.data import MODEL_A_THRESHOLD_FILES
    g = {}
    a = F.AUDIT / f"audit_{F.REVISION}_start.json"
    if a.exists():
        s = AU.short(json.loads(a.read_text(encoding="utf-8")))
        g["integrity_audit_start"] = bool(s["originals_ok"] and s["split_manifest"]["sha_matches_expected"]
                                          and s["split_manifest"]["counts_match_expected"] and s["model_a_test"]["ok"]
                                          and s["model_a_export_ok"] and s["model_b_p1_ok"] and s["model_b_p2_ok"]
                                          and s["model_c_p1_ok"] and s["model_c_p2_ok"]
                                          and (s["no_bc_test"].get("ok") if isinstance(s["no_bc_test"], dict) else s["no_bc_test"])
                                          and s["env_identical_to_lock"])
    else:
        g["integrity_audit_start"] = False
    e2e, dev = _evidence(f"synthetic_e2e_{F.REVISION}.json"), _evidence("dev_preflight_adapters.json")
    g["synthetic_end_to_end"] = bool(e2e and e2e.get("ok"))
    g["dev_adapter_preflight"] = bool(dev and dev.get("ok"))
    g["block_diagnostic_corrected"] = (F.DIAG / "block_vs_random_C3aug_corrected.json").exists()
    g["rules_audit"] = (F.EVIDENCE / "experiment_E_and_calibration_audit.json").exists()
    g["protocol_and_plans"] = all(p.exists() for p in config_paths().values())
    g["existing_authorisation_absent_or_stale"], g["_authorisation_state"] = _auth_stale(new_manifest_sha)
    g["model_a_threshold_files_pinned"] = all(rel in files for rel in MODEL_A_THRESHOLD_FILES.values())
    cb = _evidence("external_compat_build_rev2.json")
    g["external_compat_built_and_verified"] = bool(cb and cb.get("ok") and cb.get("evaluation_time_loaders_ok")
                                                   and cb.get("n_object_members_converted") == 8)
    g["external_compat_artifacts_pinned"] = all(rel in files for rel in COMPAT_FILES)
    g["failure_policy_present"] = (F.CONFIGS / F.FAILURE_POLICY_NAME).exists()
    g["rd2_regression_old_fails_new_passes"] = bool(e2e and e2e.get("old_vs_new_external_loading", {}).get("ok"))
    g["failure_policy_scenarios_all_as_expected"] = bool(e2e and e2e.get("all_scenarios_ok"))
    g["coordinated_dir_only_owner_authorisation"] = not (F.FINAL.exists() and any(
        p.is_file() and p != F.AUTH_PATH for p in F.FINAL.rglob("*")))
    g["no_coordinated_ledger_or_lock"] = not F.LEDGER_PATH.exists() and not F.LOCK_PATH.exists()
    g["no_model_bc_final_test_files"] = not any(p.is_file() for d in (F.B_FINAL_DIR, F.C_FINAL_DIR) if d.exists() for p in d.rglob("*"))
    t = F.LOGS / f"pytest_full_{F.REVISION}.out"
    if t.exists():
        txt = t.read_text(encoding="utf-8", errors="replace")
        m = re.findall(r"(\d+) (passed|failed|error|errors|skipped|deselected)", txt.splitlines()[-1] if txt.strip() else "")
        counts = {k: int(v) for v, k in m}
        g["test_suite"] = bool(counts.get("passed") and not counts.get("failed") and not counts.get("error") and not counts.get("errors"))
        g["_test_counts"] = counts
    else:
        g["test_suite"] = False
    return g


GUIDE = """# Coordinated held-out evaluation - owner authorisation guide (REVISION 2)

Status at freeze: **{status}** (readiness checkpoint `{rdy_sha}`, file `configs/{rdy_name}`).
This revision supersedes revision 1 (`AUTHORISATION_GUIDE_rev1.md`, `AUTHORISATION_TEMPLATE_rev1.json`) and v0; both are kept,
unchanged, as history. Reasons (`reports/FINAL_EVALUATION_READINESS_REVISION_2.md`):
- **RD-2**: Model C's saved external predictions store their ids as pickled object arrays, which the evaluator (correctly) refuses
  to unpickle - the rev1 run would have failed at the external stage after all held-out scoring. Revision 2 reads pinned,
  pickle-free compatibility copies (`artifacts/finalisation/pretest/compat/`); the originals are unchanged.
- **Failure-policy amendment** (`configs/failure_policy_rev2.json`, readable copy `configs/FAILURE_POLICY_rev2.md`): after a verified
  internal completion, a specifically identified recoverable external data-contract failure is recorded as `external_failed` and the
  run ends `evaluation_completed_external_incomplete` - which is NOT a successful or complete evaluation. Integrity, security,
  internal and unexpected failures stay fatal. You approve this policy explicitly through `failure_policy_sha256`.

## Your existing AUTHORISATION.json is STALE
`artifacts/finalisation/coordinated_final/AUTHORISATION.json` (run COORD-20261213-02) pins the revision-1 evaluator manifest and
readiness checkpoint and has no `failure_policy_sha256`; the revised evaluator refuses it. Replace it IN PLACE (same path, same name):
1. Optionally keep a copy of the old file OUTSIDE `coordinated_final/` (for example `artifacts/finalisation/owner_authorisation_history/`).
   Do not leave any copy, backup or other file inside `coordinated_final/` - the guard refuses any file there except AUTHORISATION.json.
2. Overwrite `coordinated_final/AUTHORISATION.json` with the content described below (do not rename it or create a second file).
3. Use a NEW run id (for example `COORD-20261213-03`) so the record distinguishes the revised authorisation.

The coordinated evaluation is a ONE-SHOT run: Model A's saved held-out outputs are reused (never rescored); Model B (R9c, B2b_aug,
F5c) and Model C (C3aug, C4, R9) are scored on the held-out partition for the first time, on shared perturbations.
It supersedes `scripts/model_b_final_evaluate.py` and `scripts/model_c_final_evaluate.py`; neither must ever be run
(their own guards look for `artifacts/model_b/phase2/final_test/AUTHORISATION.json` / Model C equivalents - do NOT create them).

## Before authorising
1. Read `reports/FINAL_EVALUATION_READINESS_REVISION_2.md` (and revision 1, the readiness report and the pretest corrections).
2. Read `configs/FAILURE_POLICY_rev2.md` - you are approving these terminal states and their meanings.
3. Read `artifacts/finalisation/pretest/configs/COORDINATED_EVALUATION_PROTOCOL.md` (frozen estimands, Holm family, bootstrap).
4. Decide whether human review / fresh data should be collected first (it is independent of the held-out run).

## Creating the authorisation (owner only)
1. Copy `artifacts/finalisation/pretest/{tmpl_name}` to
   `artifacts/finalisation/coordinated_final/AUTHORISATION.json` - this is the ONLY path the evaluator recognises.
2. **Remove the `template` key and the `_instructions` key completely** (delete both lines; do NOT set `"template": false` - the
   revision-2 guard refuses an authorisation that still contains either key).
3. Set `owner_approval` to exactly `I_APPROVE_COORDINATED_HELD_OUT_EVALUATION`.
4. Set `owner_name`, and `approval_date` = `owner_approval_date` = the ISO date (YYYY-MM-DD) of approval.
5. Set `run_id` to a new id (pattern `{run_pat}`), e.g. `COORD-20261213-03`.
6. Leave `schema` (`toxiscan-coordinated-authorisation-v2`), every `*_sha256` value (including `failure_policy_sha256`) and
   `split_fingerprint` exactly as in the template; they must equal the files on disk.
   If any frozen file changed after this checkpoint, the evaluator refuses: a new readiness review is then required.
7. Run the preflight and confirm it prints `Preflight passed`.

## Running (owner-authorised operator only)
```
.venv\\Scripts\\python.exe scripts\\coordinated_final_evaluate.py --preflight-only
.venv\\Scripts\\python.exe scripts\\coordinated_final_evaluate.py --operator "<name>"
```
`--preflight-only` performs metadata / hash checks only. The full run appends `evaluation_started` to
`coordinated_test_ledger.jsonl` BEFORE reading any held-out content. CPU time is NOT measured on held-out data; an estimate from
validation throughput (R9 scored 3,064 clean validation texts in 37 s on CPU, i.e. ~80 texts/s) is roughly 30-60 minutes in total,
dominated by the three neural candidates (R9, R9c, F5c); the external stage adds the exploratory Mendeley scoring (3 x ~4,500 texts).

## Outcomes (exit code -> meaning)
- `0` - `evaluation_completed`: internal AND external evaluation complete (the only complete success).
- `3` - `evaluation_completed_external_incomplete`: internal evaluation complete and verified (`internal_completed`,
  `internal_output_checksums.json`); external evaluation INCOMPLETE (`external_failed`, `external_failures.json`). Not a success;
  failed external comparisons are reported as failed, never omitted or substituted.
- `1` - `evaluation_failed` (traceback printed): `phase` = internal or external (integrity / security / unexpected). Partial outputs
  are kept.
- `2` - refused by preflight (nothing accessed).
There is NO automatic restart in ANY outcome: the ledger state and the lock file both refuse a relaunch. An external-only
recovery, if ever needed, requires a separate owner-reviewed decision and can never re-run the held-out evaluation.

## Hashes pinned by this checkpoint
```
{hashes}
```
"""


def stage_checkpoint() -> dict:
    F.ensure_dirs()
    cps = config_paths()
    files = {p.relative_to(F.ROOT).as_posix(): _sha(p) for p in manifest_files()}
    man = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "purpose": "frozen coordinated evaluator: any change refuses the run",
           "files": files, "configs": {k: _sha(p) for k, p in cps.items()},
           "entry_point": "scripts/coordinated_final_evaluate.py", "n_files": len(files)}
    from .evaluator.data import MODEL_A_THRESHOLD_FILES
    man["revision"] = F.REVISION
    man["model_a_threshold_files"] = MODEL_A_THRESHOLD_FILES
    man["model_a_decision_rule"] = "decision = saved calibrated probability >= that system's own frozen threshold (Model A rule)"
    man["external_compat_files"] = list(COMPAT_FILES)
    man["failure_policy_id"] = "toxiscan-coordinated-failure-policy-rev2"
    mp = F.CONFIGS / F.MANIFEST_NAME
    mp.write_text(json.dumps(man, indent=1), encoding="utf-8")
    gates = _gates(_sha(mp), files)
    ok = all(v for k, v in gates.items() if not k.startswith("_"))
    status = READY if ok else BLOCKED
    rdy = {"status": status, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "evaluator_manifest_sha256": _sha(mp),
           "split_fingerprint": F.SPLIT_FINGERPRINT, "split_manifest_sha256": _sha(F.SPLIT_MANIFEST),
           "gates": gates, "selected_unchanged": {"model_a": "B4cal", "model_b": "R9c", "model_c": "C3aug"},
           "held_out_scoring_performed": False, "real_authorisation_created": False,
           "evidence_sha256": {p.name: _sha(p) for p in sorted(F.EVIDENCE.glob("*.json"))},
           "revision": F.REVISION,
           "supersedes": {rev: {k: {"path": p.relative_to(F.ROOT).as_posix(), "sha256": _sha(p)} for k, p in paths.items() if p.exists()}
                          for rev, paths in (("v0", F.V0), ("rev1", F.REV1))},
           "revision_reason": "RD-2: Model C external predictions store pickled object id arrays (refused by allow_pickle=False); "
                              "pinned pickle-free compat artifacts + owner-approved external-stage failure isolation "
                              "(failure_policy_rev2.json). rev1 reason (kept): per-system Model A thresholds.",
           "failure_policy_sha256": _sha(cps["failure_policy"]), "external_compat_sha256": _sha(cps["external_compat"]),
           "stale_owner_authorisation": gates.get("_authorisation_state")}
    rp = F.CONFIGS / F.READINESS_NAME
    rp.write_text(json.dumps(rdy, indent=1), encoding="utf-8")
    hashes = {"protocol_sha256": _sha(cps["protocol"]), "comparison_plan_sha256": _sha(cps["comparison_plan"]),
              "external_overlap_plan_sha256": _sha(cps["external_overlap_plan"]),
              "candidate_inventory_sha256": _sha(cps["candidate_inventory"]), "evaluator_manifest_sha256": _sha(mp),
              "readiness_checkpoint_sha256": _sha(rp), "model_b_frozen_candidates_sha256": _sha(F.B_FROZEN),
              "model_c_frozen_config_sha256": _sha(F.C_FROZEN), "split_manifest_sha256": _sha(F.SPLIT_MANIFEST),
              "split_fingerprint": F.SPLIT_FINGERPRINT, "failure_policy_sha256": _sha(cps["failure_policy"])}
    F.TEMPLATE_PATH.write_text(json.dumps(build_template(hashes), indent=1), encoding="utf-8")
    F.GUIDE_PATH.write_text(GUIDE.format(status=status, rdy_sha=hashes["readiness_checkpoint_sha256"], run_pat=RUN_ID_PATTERN,
                                         rdy_name=F.READINESS_NAME, tmpl_name=F.TEMPLATE_PATH.name,
                                         hashes=json.dumps(hashes, indent=1)), encoding="utf-8")
    # the real evaluator's own authorisation guard must refuse right now (metadata only, no content access)
    from .evaluator import guards as G
    from .evaluator.context import real_context
    ctx = real_context()
    auth_errs, _ = G.check_authorisation(ctx)
    tctx = real_context()
    tctx.auth = F.TEMPLATE_PATH
    templ_errs, _ = G.check_authorisation(tctx)
    out = {"status": status, "gates": gates, "evaluator_manifest_sha256": hashes["evaluator_manifest_sha256"],
           "readiness_checkpoint_sha256": hashes["readiness_checkpoint_sha256"], "n_manifest_files": len(files),
           "revision": F.REVISION, "existing_authorisation_refused_by_real_guard": bool(auth_errs),
           "real_guard_refuses_now": auth_errs, "template_refused_by_guard": templ_errs[:6], "template_refused": bool(templ_errs)}
    (F.EVIDENCE / f"checkpoint_guard_check_{F.REVISION}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
