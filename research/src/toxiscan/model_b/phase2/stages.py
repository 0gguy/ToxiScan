"""Prompt 2 stages (called by scripts/model_b_phase2.py)."""
from __future__ import annotations

from . import cfg as C


def stage_audit(stage="start"):
    from . import audit
    return audit.short(audit.run(stage))


from .declog import _jl, decision, deviation  # noqa: E402,F401


def stage_freeze_protocol():
    import time
    from ..integrity import sha
    p = C.LOGS / "protocol_freeze.jsonl"
    if p.exists():
        raise SystemExit("protocol already frozen")
    n_models = len([m for m in C.MODELS.glob("*") if m.is_dir()]) if C.MODELS.exists() else 0
    rec = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "event": "protocol_frozen",
           "DEV_PROTOCOL.md": sha(C.CONFIGS / "DEV_PROTOCOL.md"), "dev_protocol.json": sha(C.CONFIGS / "dev_protocol.json"),
           "official_norm.py": sha(C.ROOT / "src/toxiscan/model_b/phase2/official_norm.py"),
           "new_models_fitted_before_freeze": n_models}
    _jl(p, rec)
    return rec


def stage_review():
    import json
    from .. import data as D
    from . import review as R
    d = D.load_all()
    out = C.AUDIT / "review"
    out.mkdir(parents=True, exist_ok=True)
    n = R.npz_check(d); n.to_csv(out / "npz_verification.csv", index=False, encoding="utf-8-sig")
    e = R.binary_error_breakdown(); (out / "binary_error_breakdown_B4cal_A_vs_B.json").write_text(json.dumps(e, indent=1, default=float), encoding="utf-8")
    u = R.nfc_rate(d); (out / "nfc_rate.json").write_text(json.dumps(u, indent=1), encoding="utf-8")
    c = R.curves(); c.to_csv(out / "prompt1_training_curves_summary.csv", index=False, encoding="utf-8-sig")
    return {"npz": n[["file", "array", "id_dtype", "ids_match_expected_order", "all_finite", "abs_diff"]].to_dict("records"),
            "errors": e, "nfc": u, "curves": c[["run", "best_epoch", "max_epochs", "gain_last_2_epochs", "dev_sel_loss_min_epoch", "epochs_run"]].to_dict("records")}
from .devstages import *  # noqa: E402,F401,F403  (development stages, appended)
from .valstages import stage_b2b_aug_final, stage_validation_freeze, stage_validation_batch  # noqa: E402,F401
from .selection import stage_select, stage_external_score  # noqa: E402,F401
from .exporter import stage_export, stage_verify_export  # noqa: E402,F401
from .diag import stage_diagnostics, stage_ab_compare  # noqa: E402,F401
from .freeze import stage_freeze_final  # noqa: E402,F401
from .figs import stage_figures  # noqa: E402,F401
