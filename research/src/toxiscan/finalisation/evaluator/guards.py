"""Pre-flight guards for the coordinated held-out evaluation. Every check uses file BYTES (SHA-256) or small JSON metadata files;
no held-out text, label, perturbation or Model A prediction is opened or deserialised here.

Order (all reasons are collected; ANY reason refuses):
  1. owner authorisation file: exact path, schema, approval value, not a template, scope, run id, dates, every hash;
  2. readiness checkpoint: status READY_FOR_OWNER_AUTHORISATION and hash matches the authorisation;
  3. evaluator manifest: every listed evaluator source / config file still has its frozen SHA-256;
  4. candidate inventory: every candidate bundle file, Model A saved output and threshold file still has its frozen SHA-256;
     Model B / Model C frozen configuration hashes unchanged;
  5. split manifest SHA-256 (+ fingerprint via an injected check for the real project);
  6. Model A's original test ledger: hash chain intact, exactly one started + one completed event, ledger hash unchanged;
  7. no Model B / Model C held-out scoring record (their final_test directories hold no files; no coordinated ledger state);
  8. no existing evaluation lock.
Revision 2 adds: the authorisation must not contain 'template' or '_instructions' keys at all and must pin the failure-policy
amendment (failure_policy_sha256); the failure policy and the external compat provenance record must be pinned by the evaluator
manifest; both compat artifacts and their originals must have their pinned SHA-256 (hash only, nothing deserialised); the context
bootstrap settings must equal the frozen comparison plan.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

from .context import APPROVAL_VALUE, AUTH_SCHEMA, COORDINATED_PROTOCOL_ID, FAILURE_POLICY_ID, READY, RUN_ID_PATTERN, SCOPE, Ctx
from .ledger import Ledger

AUTH_FIELDS = ("schema", "owner_approval", "owner_name", "approval_date", "scope", "run_id", "coordinated_protocol",
               "owner_approval_date", "protocol_sha256", "comparison_plan_sha256", "external_overlap_plan_sha256",
               "candidate_inventory_sha256", "evaluator_manifest_sha256", "readiness_checkpoint_sha256",
               "model_b_frozen_candidates_sha256", "model_c_frozen_config_sha256", "split_manifest_sha256", "split_fingerprint",
               "failure_policy_sha256")


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _date_ok(s) -> bool:
    try:
        dt.date.fromisoformat(str(s))
        return True
    except ValueError:
        return False


def check_authorisation(ctx: Ctx) -> tuple[list[str], dict | None]:
    errs, missing = [], []
    if not ctx.auth.exists():
        return [f"missing owner authorisation file {ctx.auth} (created by the owner only)"], None
    try:
        a = _json(ctx.auth)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        return [f"authorisation is not valid JSON: {e}"], None
    if not isinstance(a, dict):
        return ["authorisation must be a JSON object"], None
    if a.get("template") not in (None, False):
        errs.append("authorisation is marked as a TEMPLATE")
    for k in ("template", "_instructions"):
        if k in a:
            errs.append(f"authorisation still contains the template key '{k}' (remove it completely)")
    for k in AUTH_FIELDS:
        if k not in a or a[k] in (None, ""):
            missing.append(f"authorisation lacks '{k}'")
    if missing:
        return errs + missing, a
    if a["schema"] != AUTH_SCHEMA:
        errs.append(f"schema must be '{AUTH_SCHEMA}'")
    if a["owner_approval"] != APPROVAL_VALUE:
        errs.append("owner_approval is not the exact approval statement")
    if a["scope"] != SCOPE:
        errs.append(f"scope must be '{SCOPE}'")
    if a["coordinated_protocol"] != COORDINATED_PROTOCOL_ID:
        errs.append(f"coordinated_protocol must be '{COORDINATED_PROTOCOL_ID}'")
    if not re.match(RUN_ID_PATTERN, str(a["run_id"])):
        errs.append("run_id must match COORD-YYYYMMDD-NN")
    if not _date_ok(a["approval_date"]) or a["approval_date"] != a["owner_approval_date"]:
        errs.append("approval_date / owner_approval_date must be the same ISO date")
    if "TEMPLATE" in json.dumps(a).upper() or "PLACEHOLDER" in json.dumps(a).upper():
        errs.append("authorisation still contains template / placeholder text")
    expect = {"protocol_sha256": ctx.protocol, "comparison_plan_sha256": ctx.comparison_plan,
              "external_overlap_plan_sha256": ctx.external_plan, "candidate_inventory_sha256": ctx.inventory,
              "evaluator_manifest_sha256": ctx.manifest, "readiness_checkpoint_sha256": ctx.readiness,
              "model_b_frozen_candidates_sha256": ctx.model_b_frozen, "model_c_frozen_config_sha256": ctx.model_c_frozen,
              "split_manifest_sha256": ctx.split_manifest, "failure_policy_sha256": ctx.failure_policy}
    for k, p in expect.items():
        if p is not None and not Path(p).exists():
            errs.append(f"{k}: referenced file missing ({p})")
        elif p is None:
            errs.append(f"{k}: the evaluation context does not define this file")
        elif a[k] != sha(p):
            errs.append(f"{k} does not match the file on disk")
    return errs, a


def check_readiness_and_manifest(ctx: Ctx, auth: dict | None) -> list[str]:
    errs = []
    if not ctx.readiness.exists() or not ctx.manifest.exists():
        return ["readiness checkpoint or evaluator manifest missing"]
    r = _json(ctx.readiness)
    if r.get("status") != READY:
        errs.append(f"readiness checkpoint status is '{r.get('status')}', not {READY}")
    if r.get("evaluator_manifest_sha256") != sha(ctx.manifest):
        errs.append("readiness checkpoint does not pin the current evaluator manifest")
    m = _json(ctx.manifest)
    for rel, h in m.get("files", {}).items():
        p = ctx.root / rel
        if not p.exists() or sha(p) != h:
            errs.append(f"evaluator/config file changed after freeze: {rel}")
    for key, p in (("protocol", ctx.protocol), ("candidate_inventory", ctx.inventory), ("comparison_plan", ctx.comparison_plan),
                   ("external_overlap_plan", ctx.external_plan), ("failure_policy", ctx.failure_policy),
                   ("external_compat", ctx.external_compat)):
        if p is None:
            errs.append(f"evaluation context lacks the {key} file (required since readiness revision 2)")
            continue
        if m.get("configs", {}).get(key) != (sha(p) if Path(p).exists() else None):
            errs.append(f"evaluator manifest does not pin the current {key}")
    if auth and r.get("split_fingerprint") and auth.get("split_fingerprint") != r.get("split_fingerprint"):
        errs.append("split fingerprint in authorisation differs from the readiness checkpoint")
    return errs


def check_inventory(ctx: Ctx) -> list[str]:
    errs = []
    if not ctx.inventory.exists():
        return ["candidate inventory missing"]
    inv = _json(ctx.inventory)
    if inv.get("model_b_frozen_candidates_sha256") != (sha(ctx.model_b_frozen) if ctx.model_b_frozen.exists() else None):
        errs.append("Model B frozen candidate configuration changed")
    if inv.get("model_c_frozen_config_sha256") != (sha(ctx.model_c_frozen) if ctx.model_c_frozen.exists() else None):
        errs.append("Model C frozen candidate configuration changed")
    for rel, h in inv.get("pinned_files", {}).items():
        p = ctx.root / rel
        if not p.exists() or sha(p) != h:
            errs.append(f"pinned candidate / Model A file changed or missing: {rel}")
    if inv.get("split_manifest_sha256") != (sha(ctx.split_manifest) if ctx.split_manifest.exists() else None):
        errs.append("split manifest changed")
    return errs


def check_model_a_ledger(ctx: Ctx) -> list[str]:
    errs = []
    if not ctx.model_a_ledger.exists():
        return ["Model A test ledger missing"]
    L = Ledger(ctx.model_a_ledger)
    if not L.verify_chain():
        errs.append("Model A test ledger hash chain broken")
    ev = [e.get("event") for e in L.events()]
    if ev.count("test_access_started") != 1 or ev.count("test_access_completed") != 1:
        errs.append(f"Model A test ledger is not exactly one started + one completed access: {ev}")
    inv = _json(ctx.inventory) if ctx.inventory.exists() else {}
    if inv.get("model_a_test_ledger_sha256") and inv["model_a_test_ledger_sha256"] != sha(ctx.model_a_ledger):
        errs.append("Model A test ledger bytes changed since the readiness freeze")
    return errs


def check_no_previous_scoring(ctx: Ctx) -> list[str]:
    errs = []
    for name, d in (("Model B", ctx.model_b_final_dir), ("Model C", ctx.model_c_final_dir)):
        if d.exists() and any(p.is_file() for p in d.rglob("*")):
            errs.append(f"{name} final_test directory contains files: previous held-out scoring may have occurred")
    st = Ledger(ctx.ledger).state()
    if st != "not_started":
        errs.append(f"coordinated evaluation ledger state is '{st}': repeated or resumed scoring is refused")
    if ctx.lock.exists():
        errs.append(f"evaluation lock exists ({ctx.lock}): another or an earlier launch holds it")
    if ctx.final_dir.exists() and any(p.is_file() and p not in (ctx.auth,) for p in ctx.final_dir.rglob("*")):
        errs.append("coordinated output directory already contains files other than the authorisation")
    return errs


def check_failure_policy(ctx: Ctx) -> list[str]:
    if ctx.failure_policy is None or not Path(ctx.failure_policy).exists():
        return ["failure-policy amendment missing"]
    try:
        pol = _json(ctx.failure_policy)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        return [f"failure policy is not valid JSON: {e}"]
    return [] if pol.get("policy_id") == FAILURE_POLICY_ID else [f"failure policy id is not '{FAILURE_POLICY_ID}'"]


def check_external_compat(ctx: Ctx) -> list[str]:
    """Original + compat external prediction files still have their pinned SHA-256 (bytes hashed; nothing is deserialised)."""
    if ctx.external_compat is None or not Path(ctx.external_compat).exists():
        return ["external compat provenance record missing"]
    errs = []
    rec = _json(ctx.external_compat)
    plan = _json(ctx.external_plan) if Path(ctx.external_plan).exists() else {}
    for key in ("model_c_external_predictions", "model_b_boc_predictions"):
        r = rec.get(key)
        if not isinstance(r, dict):
            errs.append(f"external compat record lacks {key}")
            continue
        if plan.get(key) not in (None, r.get("source")):
            errs.append(f"external compat {key}: source differs from the external plan")
        for part in ("source", "compat"):
            p = ctx.root / str(r.get(part))
            if not p.is_file() or sha(p) != r.get(f"{part}_sha256"):
                errs.append(f"external compat {key}: {part} file missing or changed ({r.get(part)})")
    return errs


def check_bootstrap_settings(ctx: Ctx) -> list[str]:
    if not Path(ctx.comparison_plan).exists():
        return []
    plan = _json(ctx.comparison_plan)
    errs = []
    for k, v in (("n_boot", ctx.n_boot), ("seed", ctx.seed)):
        if k in plan and plan[k] != v:
            errs.append(f"evaluation context {k}={v} differs from the frozen comparison plan ({plan[k]})")
    return errs


def preflight(ctx: Ctx) -> tuple[list[str], dict | None]:
    """All refusal reasons. Pure metadata / hash checks."""
    ctx.access_log.append(("preflight", "metadata-only"))
    errs, auth = check_authorisation(ctx)
    errs += check_readiness_and_manifest(ctx, auth)
    errs += check_inventory(ctx)
    errs += check_model_a_ledger(ctx)
    errs += check_no_previous_scoring(ctx)
    errs += check_failure_policy(ctx)
    errs += check_external_compat(ctx)
    errs += check_bootstrap_settings(ctx)
    for fn in ctx.extra_preflight:
        errs += fn()
    return errs, auth
