"""Versioned failure-policy amendment for the coordinated held-out evaluation (readiness revision 2; owner-approved scope).

Written once to artifacts/finalisation/pretest/configs/failure_policy_rev2.json (+ a readable .md copy) and pinned by the evaluator
manifest and by the owner authorisation (failure_policy_sha256). The previous policy - protocol text "any exception after the
start record -> evaluation_failed; no automatic restart" (COORDINATED_EVALUATION_PROTOCOL.md, AUTHORISATION_GUIDE[_rev1].md) - is
preserved unchanged as historical evidence; this amendment supersedes it ONLY for the external stage after a verified internal
completion. Estimands, comparison families, candidates, thresholds, calibration and external eligibility rules are unchanged.
"""
from __future__ import annotations

import hashlib
import json

from .evaluator.context import FAILURE_POLICY_ID

POLICY = {
    "policy_id": FAILURE_POLICY_ID,
    "revision": "rev2",
    "amends": "coordinated evaluation failure handling (protocol toxiscan-coordinated-AC-BC-v1; rev0 / rev1 guides)",
    "previous_policy": "any exception after the 'evaluation_started' record -> 'evaluation_failed'; partial outputs kept; no automatic "
                       "restart (ledger state + lock refuse a relaunch); recovery requires separate owner review and a new authorisation",
    "previous_policy_preserved_in": ["artifacts/finalisation/pretest/configs/COORDINATED_EVALUATION_PROTOCOL.md",
                                     "artifacts/finalisation/pretest/AUTHORISATION_GUIDE.md",
                                     "artifacts/finalisation/pretest/AUTHORISATION_GUIDE_rev1.md"],
    "unchanged": ["statistical estimands", "primary / secondary / descriptive comparison families", "candidate selection",
                  "thresholds", "calibration", "external eligibility and exclusion rules", "one-shot lock and no-restart guarantees"],
    "internal_completion_boundary": {
        "event": "internal_completed",
        "preconditions": ["every Model A / B / C prediction file, the pair-aligned label file, threshold record, perturbation provenance "
                          "and coverage, clean / robustness / consistency / long-input metrics, the three comparison tables and "
                          "internal_run.json exist",
                          "every output file is fsynced; every npz member is re-read with allow_pickle=False",
                          "internal_output_checksums.json is written, fsynced, re-read and every checksum re-verified"],
        "ledger_fields": ["n_files", "required_outputs", "internal_outputs_sha256", "internal_output_checksums_sha256"],
    },
    "recoverable_external_failures": {
        "exception_class": "toxiscan.finalisation.evaluator.extcompat.ExternalDataContractError",
        "raised_only_by": "explicit validators in evaluator/external.py and evaluator/extcompat.py (never by wrapping other exceptions)",
        "conditions": ["external table / artifact lacks a documented column, key or member",
                       "array dtypes, shapes or alignment violate the documented contract",
                       "missing or duplicate external ids; labels or decisions not binary",
                       "an empty eligible cohort",
                       "Model A aggregate reference row absent or not unique"],
        "isolation": "per sub-stage: prerequisites (model_a_external_tables, model_c_external_predictions, model_b_boc_predictions) "
                     "and datasets (tb_olid, mendeley_58sff5bdxd, boc); a failed prerequisite marks its dependants "
                     "'not_run_prerequisite_failed'; other datasets still run",
        "recording": "'external_failed' ledger event: recoverable=true, failures [stage, affected_datasets, exception], dataset statuses, "
                     "prerequisite statuses, rows available, available external output files; external_failures.json; partial "
                     "external outputs kept (external/<dataset>_results.csv, external_results.csv, external_summary.json)",
    },
    "fatal_failures": ["any exception before the internal-completion boundary (phase=internal)",
                       "ExternalIntegrityError: checksum / provenance mismatch of an external input or compat artifact",
                       "ExternalSecurityError: a pickle-requiring member in a pinned compat artifact, or a refused pickle global / opcode",
                       "InternalOutputError: an internal output changed or vanished after the boundary",
                       "any other (unexpected) exception in the external stage - never suppressed"],
    "terminal_states": {
        "completed": {"event": "evaluation_completed", "meaning": "internal AND every external sub-stage complete - the ONLY success"},
        "completed_external_incomplete": {"event": "evaluation_completed_external_incomplete",
                                          "meaning": "internal evaluation complete and verified; external evaluation incomplete "
                                                     "(recoverable external_failed, or external not run). Must never be described as "
                                                     "a complete or successful evaluation; failed comparisons are reported as failed"},
        "failed": {"event": "evaluation_failed", "meaning": "fatal failure; field phase = internal | external; with phase=external the "
                                                            "internal outputs were sealed (internal_outputs_sha256 recorded) but the run "
                                                            "is NOT complete"},
    },
    "non_terminal_states": {
        "started": "evaluation_started without internal_completed or a terminal event: running, or interrupted before the boundary",
        "internal_completed": "boundary recorded, no terminal event: running the external stage, or interrupted after the boundary",
        "inconsistent": "more than one terminal event, or boundary / terminal without a start record",
    },
    "restart_rule": "every state except not_started refuses a new launch (ledger guard), the lock is never removed automatically, and "
                    "the output directory must be empty; no failure-isolation path can start a second held-out evaluation",
    "external_only_recovery": "only by a separate, owner-reviewed decision documented as a protocol deviation; it may re-aggregate "
                              "external data only, must never re-read or re-score the held-out partition, and needs new readiness "
                              "engineering and authorisation",
    "consumers_reviewed": ["evaluator/ledger.py (state derivation)", "evaluator/guards.py (refuses any state != not_started)",
                           "evaluator/data.py (held-out access only in state 'started')", "evaluator/run.py (terminal event, "
                           "coordinated_run.json completion_status, output_checksums.json)", "scripts/coordinated_final_evaluate.py "
                           "(distinct message and exit code per outcome)", "finalisation/checkpoint.py (no ledger / lock gate)",
                           "finalisation/audit.py (lock / ledger presence)", "reporting (Finalisation Prompt 2): must read "
                           "coordinated_run.json completion_status and the terminal ledger event"],
    "cli_exit_codes": {"0": "completed (complete success)", "2": "refused by preflight (nothing accessed)",
                       "3": "completed_external_incomplete (internal complete; external incomplete - NOT success)",
                       "1": "failed (exception re-raised after 'evaluation_failed' was recorded)"},
}

MD = """# Coordinated evaluation failure policy - amendment rev2 (`{pid}`)

SHA-256 of the pinned JSON (`failure_policy_rev2.json`): `{sha}`. The JSON is authoritative; this file is a readable copy.

Previous policy (preserved unchanged in the protocol and the v0 / rev1 guides): {prev}

## Internal-completion boundary
Ledger event `internal_completed`, written only after: {pre}

## Recoverable external failures (only `ExternalDataContractError`, raised only by explicit validators)
{rec}

Isolation: {iso}

Recording: {rcd}

## Fatal failures
{fat}

## Ledger states
| state | terminal event | meaning |
|---|---|---|
{states}

## Restart and recovery
- {restart}
- External-only recovery: {recovery}

## CLI exit codes
{codes}
"""


def stage_failure_policy() -> dict:
    from . import cfg as F
    F.ensure_dirs()
    p = F.CONFIGS / F.FAILURE_POLICY_NAME
    p.write_text(json.dumps(POLICY, indent=1), encoding="utf-8")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    ts, nt = POLICY["terminal_states"], POLICY["non_terminal_states"]
    rows = [f"| `{k}` | `{v['event']}` | {v['meaning']} |" for k, v in ts.items()] + [f"| `{k}` | (none) | {v} |" for k, v in nt.items()]
    md = MD.format(pid=POLICY["policy_id"], sha=sha, prev=POLICY["previous_policy"],
                   pre="; ".join(POLICY["internal_completion_boundary"]["preconditions"]),
                   rec="\n".join(f"- {c}" for c in POLICY["recoverable_external_failures"]["conditions"]),
                   iso=POLICY["recoverable_external_failures"]["isolation"], rcd=POLICY["recoverable_external_failures"]["recording"],
                   fat="\n".join(f"- {c}" for c in POLICY["fatal_failures"]), states="\n".join(rows),
                   restart=POLICY["restart_rule"], recovery=POLICY["external_only_recovery"],
                   codes="\n".join(f"- `{k}`: {v}" for k, v in POLICY["cli_exit_codes"].items()))
    (F.CONFIGS / "FAILURE_POLICY_rev2.md").write_text(md, encoding="utf-8")
    return {"path": p.relative_to(F.ROOT).as_posix(), "sha256": sha, "policy_id": POLICY["policy_id"]}
