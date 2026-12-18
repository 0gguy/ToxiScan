"""Provisional Model C selection by the rule frozen in dev_protocol.json['selection'] (before the validation batch).

Inputs: validation_clean_metrics.csv, validation_R_bal.csv (validation batch), latency_preselection.json, licences.
Output (frozen before any external scoring): configs/provisional_model_selection.json + metrics/selection_table.csv.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..valstage import bundle_hashes
from . import cfg as C
from . import declog as L
from .io import csv, load_json, read_csv, save_json, sha
from .val import FREEZE

SIMPLICITY = {"C3": 1, "C4": 2, "C3aug": 3, "C3norm": 4, "R2": 5, "R9": 5}
LICENCE = {"C3": "project code (scikit-learn BSD-3-Clause); trained on CC BY 4.0 data", "C4": "project code (scikit-learn BSD-3-Clause)",
           "C3aug": "project code (scikit-learn BSD-3-Clause)", "R2": "XLM-R base: MIT", "R9": "XLM-R base: MIT"}
PERMISSIVE = {"C3": True, "C4": True, "C3aug": True, "R2": True, "R9": True}


def table() -> pd.DataFrame:
    fr = load_json(FREEZE)
    cm = read_csv(C.METRICS / "validation_clean_metrics.csv").set_index("model")
    rb = read_csv(C.METRICS / "validation_R_bal.csv").set_index("model")
    lat = {r["candidate"]: r for r in load_json(C.METRICS / "latency_preselection.json")}
    neural = fr["neural_candidate"]
    rows = []
    for k in fr["candidates"]:
        if k in ("R2", "R9") and k != neural:
            role = "research reference (not the frozen neural candidate)"
        else:
            role = "candidate"
        x = cm.loc[k]
        rows.append({"candidate": k, "role": role, "bundle": fr["models"][k]["bundle"], "arch": fr["models"][k]["arch"],
                     "clean_balanced_ml_f1": float(x["balanced__ml_macro_f1"]), "ml_f1_banglish": float(x["banglish__ml_macro_f1"]),
                     "ml_f1_bangla": float(x["bangla__ml_macro_f1"]), "worst_script_ml_f1": float(x["worst__ml_macro_f1"]),
                     "bin_f1_banglish": float(x["banglish__binary_macro_f1"]), "bin_f1_bangla": float(x["bangla__binary_macro_f1"]),
                     "ece_banglish": float(x["banglish__cal_binary_ece"]), "ece_bangla": float(x["bangla__cal_binary_ece"]),
                     "fpr_banglish": float(x["banglish__binary_fpr"]), "fpr_bangla": float(x["bangla__binary_fpr"]),
                     "fnr_banglish": float(x["banglish__binary_fnr"]), "fnr_bangla": float(x["bangla__binary_fnr"]),
                     "R_bal": float(rb.loc[k, "R_bal"]), "D_bal": float(rb.loc[k, "D_bal"]),
                     "cpu_single_median_ms": float(lat[k]["complete_single_median_ms"]) if k in lat and "error" not in lat[k] else np.nan,
                     "bundle_mib": float(lat[k]["bundle_mib_incl_weights"]) if k in lat else np.nan,
                     "peak_working_set_mib": lat.get(k, {}).get("peak_working_set_mib"),
                     "licence": LICENCE[k], "permissive": PERMISSIVE[k], "simplicity_rank": SIMPLICITY[k]})
    return pd.DataFrame(rows)


def select(t: pd.DataFrame, ece_limit=0.03) -> dict:
    c = t[t.role == "candidate"].copy()
    best_bl, best_bn = c.bin_f1_banglish.max(), c.bin_f1_bangla.max()
    best_worst = c.worst_script_ml_f1.max()
    c["ok_bin_f1"] = (c.bin_f1_banglish >= best_bl - 0.010) & (c.bin_f1_bangla >= best_bn - 0.010)
    c["ok_ece"] = (c.ece_banglish <= ece_limit) & (c.ece_bangla <= ece_limit)
    c["ok_latency"] = c.cpu_single_median_ms <= 50
    c["ok_licence"] = c.permissive
    c["ok_worst"] = c.worst_script_ml_f1 >= best_worst - 0.020
    c["eligible"] = c[["ok_bin_f1", "ok_ece", "ok_latency", "ok_licence", "ok_worst"]].all(1)
    el = c[c.eligible]
    trace = []
    if el.empty:
        return {"eligible": [], "table": c, "trace": ["no eligible candidate"]}
    lead = el.sort_values(["clean_balanced_ml_f1", "simplicity_rank"], ascending=[False, True]).iloc[0]
    trace.append(f"leader by clean balanced ML F1: {lead.candidate} ({lead.clean_balanced_ml_f1:.4f})")
    over = el[(el.R_bal >= lead.R_bal + 0.010) & (el.clean_balanced_ml_f1 >= lead.clean_balanced_ml_f1 - 0.010)
              & (el.worst_script_ml_f1 >= lead.worst_script_ml_f1 - 0.010)]
    if not over.empty:
        lead = over.sort_values("R_bal", ascending=False).iloc[0]
        trace.append(f"robustness override -> {lead.candidate} (R_bal {lead.R_bal:.4f})")
    else:
        trace.append("no robustness override (no eligible candidate with R_bal >= leader + 0.010 within clean/worst margins)")
    near = el[(el.clean_balanced_ml_f1 >= lead.clean_balanced_ml_f1 - 0.005) & (el.R_bal >= lead.R_bal - 0.005)]
    simp = near.sort_values(["simplicity_rank", "clean_balanced_ml_f1"], ascending=[True, False]).iloc[0]
    if simp.candidate != lead.candidate:
        trace.append(f"simplicity preference within 0.005 clean and 0.005 R_bal -> {simp.candidate}")
    else:
        trace.append(f"simplicity check: {lead.candidate} is already the simplest within margins")
    return {"eligible": el.candidate.tolist(), "recommended": simp.candidate, "trace": trace, "table": c}


def stage_select():
    out_p = C.CONFIGS / "provisional_model_selection.json"
    if out_p.exists():
        raise SystemExit("REFUSED: provisional selection already frozen")
    t = table()
    res = select(t)
    fallback = None
    if not res["eligible"]:
        res = select(t, ece_limit=0.05)
        fallback = "ECE limit relaxed to 0.05 (frozen fallback step 1)"
        if not res["eligible"]:
            c = res["table"].sort_values("clean_balanced_ml_f1", ascending=False)
            res = {"eligible": [], "recommended": c.iloc[0].candidate, "trace": ["fallback step 2: highest clean balanced"], "table": c}
            fallback = "no eligible candidate even with ECE <= 0.05; highest clean balanced chosen (fallback step 2)"
    c = res["table"]
    csv(c, C.METRICS / "selection_table.csv")
    rec = res["recommended"]
    cand = c[c.role == "candidate"]
    classical = cand[cand.arch == "classical"]
    neural = cand[cand.arch == "transformer"]
    roles = {"best_clean_unified": cand.sort_values("clean_balanced_ml_f1", ascending=False).iloc[0].candidate,
             "best_robustness": cand.sort_values("R_bal", ascending=False).iloc[0].candidate,
             "best_calibrated": cand.assign(e=cand[["ece_banglish", "ece_bangla"]].max(1)).sort_values("e").iloc[0].candidate,
             "most_efficient": cand.sort_values("cpu_single_median_ms").iloc[0].candidate,
             "recommended_unified_deployment_candidate": rec,
             "classical_alternative": classical[classical.candidate != rec].sort_values("clean_balanced_ml_f1", ascending=False).iloc[0].candidate
             if len(classical[classical.candidate != rec]) else None,
             "neural_alternative": neural.iloc[0].candidate if len(neural) else None}
    fr = load_json(FREEZE)
    ext_models = {}
    neural_post = load_json(C.METRICS / "neural_postproc_prompt2.json") if (C.METRICS / "neural_postproc_prompt2.json").exists() else {}
    for k in cand.candidate:
        m = fr["models"][k]
        allowed = fr["precision_policy"]["dev_cal_checks"].get(k, {}).get("allowed", False)
        ext_models[k] = {"bundle": m["bundle"], "arch": m["arch"], "files_sha256": bundle_hashes(C.ROOT / m["bundle"]),
                         "gpu_fp32_allowed": bool(allowed)}
    sel = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": "dev_protocol.json['selection'] (frozen before validation batch)",
           "validation_batch_freeze_sha256": sha(FREEZE), "eligible": res["eligible"], "trace": res["trace"], "fallback": fallback,
           "roles": roles, "recommended": rec, "recommended_bundle": fr["models"][rec]["bundle"],
           "non_selectable": ["R8", "R10"], "excluded": {"BanglaBERT": "never in Model C bundles"},
           "status": "PROVISIONAL - pending human linguistic review and fresh mixed-script data; validation is reused development data",
           "external_models": ext_models, "table": c.to_dict("records")}
    save_json(sel, out_p)
    L.decision("MC2-DEC-SELECT", f"provisional recommendation {rec} by the frozen rule", roles=roles, trace=res["trace"], sha256=sha(out_p))
    return {"eligible": res["eligible"], "trace": res["trace"], "roles": roles, "fallback": fallback,
            "table": c[["candidate", "role", "clean_balanced_ml_f1", "worst_script_ml_f1", "bin_f1_banglish", "bin_f1_bangla", "ece_banglish",
                        "ece_bangla", "R_bal", "cpu_single_median_ms", "eligible"]].round(4).to_dict("records")}
