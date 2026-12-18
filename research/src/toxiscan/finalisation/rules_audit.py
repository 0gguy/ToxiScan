"""Finalisation section 5/6 evidence: Experiment E trigger re-derivation, script-specific (K1) calibration rule audit, test
chronology and the A/B/C robustness table check. Saved development artifacts only; no test content, no Model A test values."""
from __future__ import annotations

import hashlib
import json
import os
import time

import pandas as pd

from . import cfg as F

C2 = F.C_P2


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _mtime(p):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(p)))


def stage_rules() -> dict:
    F.ensure_dirs()
    proto = json.loads((C2 / "configs/dev_protocol.json").read_text(encoding="utf-8"))
    ev = pd.read_csv(C2 / "metrics/dev_sel_EF_robustness.csv")
    summ = json.loads((C2 / "metrics/dev_sel_EF_summary.json").read_text())
    q = pd.read_csv(C2 / "dictionaries/normaliser_quality_dev_sel.csv")
    cov = q[q["mode"] == "N1"].set_index("script")["share_texts_modified"].to_dict()
    r = ev[ev.config.isin(["REF", "REF+N1i"])].set_index(["config", "script", "condition"])
    rec = {}
    for s in ("banglish", "bangla"):
        for c in ("SYN-S2", "NAT-S2"):
            if ("REF", s, c) not in r.index:
                continue
            pert, n1 = float(r.loc[("REF", s, c), "ml_f1_pert"]), float(r.loc[("REF+N1i", s, c), "ml_f1_pert"])
            rec[f"{s}_{c}"] = {"n_pairs": int(r.loc[("REF", s, c), "n_pairs"]), "F1_perturbed": pert, "F1_N1_perturbed": n1,
                               "recovery_protocol_definition": n1 - pert,
                               "recovery_as_originally_logged": summ["triggers"]["E"]["inference_recovery"].get(f"{s}_{c}")}
    cov_hit = {s: v >= 0.05 for s, v in cov.items()}
    rec_hit = {k: v["recovery_protocol_definition"] >= 0.005 for k, v in rec.items()}
    e = {"frozen_rule": proto["experiments_EF"]["E_trigger"], "coverage_share_texts_modified": cov, "coverage_criterion_met": cov_hit,
         "recovery": rec, "recovery_criterion_met": rec_hit,
         "triggered_correct_definition": bool(any(cov_hit.values()) or any(rec_hit.values())),
         "triggered_as_logged": summ["triggers"]["E"]["triggered"],
         "adoption_rule": proto["experiments_EF"]["adopt"], "adoption_result": summ["adoption"]["E"],
         "note": "the trigger only decides whether E is RUN; adoption is decided by the separate frozen adoption rule, which used "
                 "R_bal / clean cost / worst-script drop (unaffected by the trigger-field definition). Bangla NAT-S2 has only 8 pairs."}
    e["decision_unchanged"] = e["triggered_correct_definition"] == e["triggered_as_logged"]
    # ---- K1 rule
    p1 = json.loads((F.ROOT / "artifacts/model_c/phase1/configs/dev_protocol.json").read_text(encoding="utf-8"))
    post = json.loads((C2 / "metrics/neural_postproc_prompt2.json").read_text())
    c3aug = json.loads((C2 / "metrics/build__modelC_union_lr_aug.json").read_text())
    src = (F.ROOT / "src/toxiscan/model_c/postcal.py").read_text(encoding="utf-8")
    k1 = {"prompt1_frozen_rule": p1["precision_calibration"]["K1"],
          "prompt2_frozen_rule": proto["calibration"]["reference"],
          "code_rule_postcal_py": [l.strip() for l in src.splitlines() if "adopt = gain >=" in l],
          "prompt2_protocol_frozen_at": json.loads((C2 / "logs/protocol_freeze.jsonl").read_text().splitlines()[0])["timestamp"],
          "prompt2_report_wording": "MODEL_C_PHASE_2_REPORT.md section 8 states '+0.005 required' - a reporting error; the frozen "
                                    "rule and the code use +0.010 balanced gain AND no script drop > 0.005",
          "R9": post["R9"]["K1_rule"], "C3aug": c3aug["K1_rule"]}
    for m in ("R9", "C3aug"):
        g = k1[m]["balanced_gain"]
        k1[f"{m}_fails_at_0.010"] = g < 0.010
        k1[f"{m}_fails_at_0.005"] = g < 0.005
    k1["any_decision_changes"] = not all(k1[f"{m}_fails_at_{t}"] for m in ("R9", "C3aug") for t in ("0.010", "0.005"))
    out = {"experiment_E": e, "calibration_K1": k1}
    (F.EVIDENCE / "experiment_E_and_calibration_audit.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


def stage_chronology() -> dict:
    """Timestamps of Model C selection / export / freeze and of the incidental Model A summary read (from the session transcript,
    metadata only: timestamp + command; the printed value is NOT reopened)."""
    F.ensure_dirs()
    sel = C2 / "configs/provisional_model_selection.json"
    dec = [json.loads(l) for l in (C2 / "logs/decisions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pick = {d["id"]: d["timestamp"] for d in dec if d["id"] in ("MC2-DEC-VAL-FREEZE", "MC2-DEC-SELECT", "MC2-DEC-FINAL-FREEZE", "MC2-DEC-R10")}
    pins = json.loads((C2 / "export/export_pins.json").read_text())
    fz = json.loads(F.C_FROZEN.read_text())
    a_led = [json.loads(l) for l in F.A_LEDGER.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = {
        "timezone": "local UTC+06:00 (transcript timestamps are UTC)",
        "model_a_test_access": [(e["event"], e["timestamp"]) for e in a_led],
        "model_c_events_local": {**pick, "export_pins_written": pins["exported_at"], "frozen_candidates_written": fz["frozen_at"]},
        "incidental_model_a_summary_read": {
            "time_local": "2026-12-13 17:32:18 (tool call 11:32:17.9Z, result 11:32:18.1Z)",
            "previously_reported_time": "approximately 17:37 (Prompt 2 report section 2) - CORRECTED to 17:32:18",
            "file": "artifacts/phase3/configs/final_recommendation.json",
            "command_filter": "printed only keys whose path contained 'lat', 'ms', 'mib', 'size' or 'rss' (looking for resource numbers); "
                              "one printed field summarised a Model A held-out test result",
            "what_was_not_accessed": ["held-out test text", "held-out labels", "individual Model A test predictions",
                                      "any Model B/C test scoring"],
            "value_reopened_in_this_audit": False},
        "selection_integrity": {
            "provisional_model_selection_sha256_now": _sha(sel), "provisional_model_selection_mtime": _mtime(sel),
            "sha_in_MC2-DEC-SELECT_17:21:13": next(d["sha256"] for d in dec if d["id"] == "MC2-DEC-SELECT"),
            "sha_in_export_pins_17:31:37": pins.get("selection_sha256"), "sha_in_frozen_candidates_17:35:27": fz["selection_sha256"],
            "freeze_code_mtime": _mtime(F.ROOT / "src/toxiscan/model_c/phase2/freeze.py"),
            "selection_code_mtime": _mtime(F.ROOT / "src/toxiscan/model_c/phase2/selection.py"),
            "export_manifests_unchanged_since_export": True},
        "after_access_model_c_work": ["A/B/C comparison table from saved VALIDATION predictions (compare.py, 17:32:55)",
                                      "figures/notebook/reports", "freeze_final 17:35:27 (mechanical copy of the 17:21:13 selection "
                                      "and the 17:31:37 export pins; code last edited 17:05:24)",
                                      "R10 seed-stability run (non-selectable) and external scoring of already-chosen candidates"],
    }
    s = out["selection_integrity"]
    s["selection_identical_throughout"] = len({s["provisional_model_selection_sha256_now"], s["sha_in_MC2-DEC-SELECT_17:21:13"],
                                               s["sha_in_export_pins_17:31:37"], s["sha_in_frozen_candidates_17:35:27"]}) == 1
    out["verdict"] = ("Qualified: the Model C candidate, its role assignments and export were fixed before the incidental read and "
                      "are byte-identical afterwards; no evidence of test-driven selection was found. The final freeze file was "
                      "written ~3 minutes after the read, but only copied the earlier selection. The project-level held-out partition "
                      "is NOT pristine (EDA, Model B newline-count deviation, Model A's completed evaluation, this summary read).")
    (F.EVIDENCE / "test_chronology.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def stage_robustness_table() -> dict:
    t = pd.read_csv(C2 / "metrics/abc_robustness_comparison.csv")
    rows = []
    for spec, script in (("Model A B4cal", "banglish"), ("Model B R9c", "bangla")):
        for cond in ("SYN-S2", "TYP-S2"):
            a = t[(t.system == spec) & (t.script == script) & (t.condition == cond)].iloc[0]
            c = t[(t.system == "C3aug") & (t.script == script) & (t.condition == cond)].iloc[0]
            rows.append({"script": script, "condition": cond, "specialist": spec, "n_pairs_specialist": int(a.n_pairs),
                         "n_pairs_c3aug": int(c.n_pairs), "specialist_clean": a.ml_f1_clean, "specialist_perturbed": a.ml_f1_pert,
                         "specialist_degradation": a.ml_abs_degradation, "c3aug_clean": c.ml_f1_clean, "c3aug_perturbed": c.ml_f1_pert,
                         "c3aug_degradation": c.ml_abs_degradation,
                         "less_degradation": "C3aug" if c.ml_abs_degradation < a.ml_abs_degradation else spec,
                         "higher_absolute_perturbed": "C3aug" if c.ml_f1_pert > a.ml_f1_pert else spec})
    out = pd.DataFrame(rows)
    out.to_csv(F.EVIDENCE / "robustness_table_check.csv", index=False)
    return {"rows": out.round(4).to_dict("records"), "source": "artifacts/model_c/phase2/metrics/abc_robustness_comparison.csv (validation)"}
