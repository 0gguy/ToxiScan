"""Prompt 2 PREPARATION only (nothing here runs a Prompt 2 experiment): the frozen shortlist rule applied to the one
official-validation comparison, the bounded Prompt 2 plan and the coordinated B/C final-evaluation compatibility notes
(read from Model B's frozen plan and guarded evaluator without modifying them)."""
from __future__ import annotations

import json

import pandas as pd

from . import cfg as C
from . import declog as L

SIMPLICITY = {"classical": 0, "charcnn": 2, "transformer": 3}


def stage_prompt2_plan():
    v = pd.read_csv(C.METRICS / "validation_metrics_by_script.csv")
    fr = json.loads((C.CONFIGS / "finalists_frozen.json").read_text(encoding="utf-8"))["finalists"]
    uni = v[v.condition.isin(["T3"]) & ~v.model.str.contains("_s17")].copy()     # unified, selectable (seed repeat excluded)
    uni["svm"] = uni.model.str.contains("svm")
    uni["rank_simplicity"] = uni.apply(lambda r: 1 if r.svm else SIMPLICITY.get("charcnn" if "charcnn" in r.model else r.arch, 3), axis=1)
    best_bal, best_worst = uni["balanced__ml_macro_f1"].max(), uni["worst__ml_macro_f1"].max()
    uni["within_0.010_balanced"] = uni["balanced__ml_macro_f1"] >= best_bal - C.MARGIN_MEANINGFUL
    uni["within_0.010_worst"] = uni["worst__ml_macro_f1"] >= best_worst - C.MARGIN_MEANINGFUL
    short = uni[uni["within_0.010_balanced"] & uni["within_0.010_worst"]].model.tolist()
    perm_neural = uni[uni.arch == "transformer"].sort_values("balanced__ml_macro_f1", ascending=False).model.iloc[0]
    best_cls = uni[uni.arch == "classical"].sort_values("balanced__ml_macro_f1", ascending=False).model.iloc[0]
    for m in (perm_neural, best_cls):
        if m not in short:
            short.append(m)
    lead = uni[uni.model.isin(short)].sort_values("balanced__ml_macro_f1", ascending=False)
    comparable = lead[lead["balanced__ml_macro_f1"] >= lead["balanced__ml_macro_f1"].iloc[0] - C.MARGIN_SMALL]
    simplest = comparable.sort_values(["rank_simplicity", "balanced__ml_macro_f1"], ascending=[True, False]).model.iloc[0]
    plan = {
        "status": "PREPARATION ONLY - no Prompt 2 experiment is authorised or executed",
        "shortlist": {m: {"role": fr[m]["role"], "arch": fr[m]["arch"],
                          "validation_balanced_ml_f1": float(uni.set_index("model").loc[m, "balanced__ml_macro_f1"]),
                          "validation_worst_script_ml_f1": float(uni.set_index("model").loc[m, "worst__ml_macro_f1"])} for m in short},
        "rule": "within 0.010 of the best validation balanced-script ML macro-F1 AND of the best worst-script ML macro-F1, plus the best "
                "permissively licensed neural model and the best classical model (frozen in dev_protocol.json)",
        "simplest_practically_comparable_leader": simplest,
        "matched_controls_kept_for_prompt2_reference": [m for m in fr if fr[m]["condition"] in ("T1", "T2", "T4")],
        "plan": {
            "banglish_spelling_robustness": "reuse Model A's frozen Banglish generators (SYN/TYP S1-S3, NAT) on DEV/validation only; matched cohorts",
            "bangla_spelling_robustness": "reuse Model B's mb2-perturb-1.0 generator (SYN/TYP/U/FMT); different eligibility and severity "
                                          "distributions from Model A - never pooled as if equivalent",
            "unicode_and_formatting": "Model B U-variants (NFC/NFD, nukta, ZWJ/ZWNJ insertion) applied to Bangla; casing/whitespace for Banglish",
            "mixed_script_robustness": "perturb the constructed M1-M5 items; report separately from genuine data",
            "consistency_under_noise": "paired agreement when only one representation is perturbed vs both",
            "normalisation": "conservative script-aware normaliser: Model A N1/N2 (Banglish) and Model B N1 (Bangla, advisory), routed by "
                             "the deterministic script detector; generator-matched recovery reported as such",
            "dictionaries": "training-only (FIT folds) dictionaries per script; frozen acceptance rules from Models A/B",
            "augmentation": "bounded spelling augmentation of training instances only, matched-exposure control, generator-matched caveat",
            "external_evaluation": "independently collected Bangla (BOC) and Banglish sources after a full overlap audit against all 10,234 pairs",
            "fresh_data": "fresh natively mixed-script comments with human review (templates); no claims before collection",
            "selection": "development-based final selection with the frozen simplicity rule; CPU-fp32 offline export; final config freeze",
        },
        "coordinated_final_evaluation_compatibility": {
            "model_b_guard": "scripts/model_b_final_evaluate.py requires artifacts/model_b/phase2/final_test/AUTHORISATION.json naming the "
                             "coordinated protocol, owner approval date and the frozen MODEL C configuration SHA-256 (to be produced by "
                             "Model C Prompt 2); Model B files are not modified here",
            "same_pairs": "1,534 test pairs scored once per model; Banglish and Bangla instances scored separately; pair-cluster statistics",
            "model_a": "saved Model A test predictions reused (never re-scored); not opened in Model C Prompt 1",
            "ledger": "a single coordinated access ledger; repeat scoring refused; selection independent of test outcomes",
            "external_overlap": "complete external-overlap audit before any external claim",
        },
    }
    (C.CONFIGS / "prompt2_shortlist_and_plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    L.decision("MC-DEC-SHORTLIST", f"Prompt 2 shortlist by the frozen rule: {short}; simplest practically comparable leader: {simplest}",
               evidence="configs/prompt2_shortlist_and_plan.json")
    return {"shortlist": plan["shortlist"], "simplest_leader": simplest}
