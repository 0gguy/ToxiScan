"""Evaluation context: every path, factory and check the coordinated evaluator uses. ``real_context()`` points at the project;
synthetic tests build an equivalent context over a temporary directory. Building a context NEVER reads held-out content."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

AUTH_SCHEMA = "toxiscan-coordinated-authorisation-v2"     # rev2: adds failure_policy_sha256 (owner approves the amended policy)
FAILURE_POLICY_ID = "toxiscan-coordinated-failure-policy-rev2"
APPROVAL_VALUE = "I_APPROVE_COORDINATED_HELD_OUT_EVALUATION"
SCOPE = "coordinated_held_out_evaluation_v1"
COORDINATED_PROTOCOL_ID = "toxiscan-coordinated-AC-BC-v1"
RUN_ID_PATTERN = r"^COORD-\d{8}-\d{2}$"
READY = "READY_FOR_OWNER_AUTHORISATION"


@dataclass
class Ctx:
    root: Path                                   # project root (or synthetic root)
    final_dir: Path                              # outputs of the authorised run
    auth: Path
    ledger: Path
    lock: Path
    protocol: Path
    inventory: Path
    comparison_plan: Path
    external_plan: Path
    manifest: Path                               # evaluator manifest (hashes of evaluator code + configs)
    readiness: Path
    split_manifest: Path
    model_a_ledger: Path
    model_b_frozen: Path
    model_c_frozen: Path
    model_b_final_dir: Path
    model_c_final_dir: Path
    scorer_factories: dict = field(default_factory=dict)     # name -> () -> object with .predict(texts)
    normalisers: dict = field(default_factory=dict)          # name -> (texts) -> texts  (built lazily after guards)
    data: object = None                                      # DataAccess (loads held-out content ONLY when called)
    extra_preflight: list[Callable[[], list[str]]] = field(default_factory=list)
    n_boot: int = 2000
    seed: int = 42
    run_external: bool = True
    external: object = None                                  # ExternalAccess (None -> external step recorded as skipped)
    access_log: list = field(default_factory=list)           # (event, detail) in order, for verification
    failure_policy: Path | None = None                       # rev2: versioned failure-policy amendment (pinned; required)
    external_compat: Path | None = None                      # rev2: external compat provenance record (pinned; required)


def real_context() -> Ctx:
    from .. import cfg as F
    from . import data as DA
    from . import scoring as SC
    c = F.CONFIGS
    ctx = Ctx(root=F.ROOT, final_dir=F.FINAL, auth=F.AUTH_PATH, ledger=F.LEDGER_PATH, lock=F.LOCK_PATH,
              protocol=c / "coordinated_evaluation_protocol.json", inventory=c / "candidate_inventory.json",
              comparison_plan=c / "comparison_plan.json", external_plan=c / "external_overlap_plan.json",
              manifest=c / F.MANIFEST_NAME, readiness=c / F.READINESS_NAME,          # active revision (cfg.REVISION)
              split_manifest=F.SPLIT_MANIFEST, model_a_ledger=F.A_LEDGER, model_b_frozen=F.B_FROZEN, model_c_frozen=F.C_FROZEN,
              model_b_final_dir=F.B_FINAL_DIR, model_c_final_dir=F.C_FINAL_DIR,
              failure_policy=c / F.FAILURE_POLICY_NAME, external_compat=c / F.EXTERNAL_COMPAT_NAME)
    ctx.scorer_factories = SC.real_factories()
    ctx.normalisers = SC.real_normalisers
    ctx.data = DA.ProjectData(ctx)
    ctx.extra_preflight = [SC.real_split_check, SC.real_bundle_checks]
    from . import external as EX
    ctx.external = EX.ProjectExternal(ctx)
    return ctx
