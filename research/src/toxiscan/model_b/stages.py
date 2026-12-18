"""Model B stages after EDA: classical models, neural post-processing, finalists, diagnostics."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..phase2 import postproc as pp
from ..utils import save_json, sha256_file
from . import data as D
from . import mb_config as C
from .pipeline import csv, log


def decision(entry: dict):
    entry = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}
    with open(C.LOGS / "decisions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")
    log(f"DECISION {entry.get('id')}: {entry.get('decision')}")


def deviation(entry: dict):
    entry = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}
    with open(C.LOGS / "deviations.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")
    log(f"DEVIATION {entry.get('id')}: {entry.get('change')}")


def chosen_prep() -> tuple[str, str]:
    p = C.CONFIGS / "preprocessing_decision.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    return d["prep"], d["emoji"]


# =============================================================================================
# Classical
# =============================================================================================
def stage_classical(d: dict) -> dict:
    from . import classical as K
    train = d["train"]
    D.assert_no_test(train)
    t_start = time.time()
    out = {}
    # ---- 1. preprocessing / emoji comparison (B3, fixed config) + H1 and grapheme diagnostics ---------
    fixed = {"B3": [(4.0, "balanced")], "B1": [(4.0, "balanced")], "B1def": [(4.0, "balanced")],
             "B2g": [(4.0, "balanced")], "B2a": [(4.0, "balanced")]}
    parts = [K.run_cv(train, ["B3"], "P0", "E0", fixed, log=log, tag="prep"),
             K.run_cv(train, ["B3", "B1", "B1def", "B2g", "B2a"], "P1", "E0", fixed, log=log, tag="prep"),
             K.run_cv(train, ["B3"], "P1", "E1", fixed, log=log, tag="prep"),
             K.run_cv(train, ["B3"], "P1", "E2", fixed, log=log, tag="prep")]
    prep_cv = pd.concat(parts, ignore_index=True)
    csv(prep_cv, C.METRICS / "classical_prep_ablation_cv_folds.csv")
    ps = K.summarise_cv(prep_cv)
    csv(ps, C.METRICS / "classical_prep_ablation_cv_summary.csv")
    g = ps[ps.family == "B3"].set_index(["prep", "emoji", "task"]).cv_macro_f1_mean
    p0, p1 = g[("P0", "E0", "multilabel")], g[("P1", "E0", "multilabel")]
    prep = "P0" if p0 > p1 + C.TIE_MARGIN else "P1"
    decision({"id": "MB-DEC-1", "rule": "protocol s5 P-variant", "inputs": {"B3_P0_ml": p0, "B3_P1_ml": p1,
              "B3_P0_bin": g[("P0", "E0", "binary")], "B3_P1_bin": g[("P1", "E0", "binary")]},
              "decision": f"use {prep}"})
    e0, e1, e2 = (g[(prep if prep == "P1" else "P1", e, "multilabel")] for e in ("E0", "E1", "E2"))
    emo = "E0"
    best_alt = max((e1, "E1"), (e2, "E2"))
    if best_alt[0] > e0 + C.TIE_MARGIN:
        emo = best_alt[1]
    decision({"id": "MB-DEC-2", "rule": "protocol s5 emoji variant", "inputs": {"E0_ml": e0, "E1_ml": e1, "E2_ml": e2,
              "E0_bin": g[("P1", "E0", "binary")], "E1_bin": g[("P1", "E1", "binary")], "E2_bin": g[("P1", "E2", "binary")]},
              "decision": f"use {emo}"})
    save_json({"prep": prep, "emoji": emo, "decided_by": ["MB-DEC-1", "MB-DEC-2"]}, C.CONFIGS / "preprocessing_decision.json")
    h1 = ps[(ps.family.isin(["B1", "B1def"])) & (ps.task == "multilabel")].set_index("family").cv_macro_f1_mean
    out["H1_bangla_pattern_minus_default_ml"] = float(h1["B1"] - h1["B1def"])
    # ---- 2. full grid with the chosen preprocessing ---------------------------------------------------
    fams = list(K.FAMILIES)
    cv = K.run_cv(train, fams, prep, emo, log=log, tag="grid")
    s = K.summarise_cv(cv)
    sel_b3b = s[(s.family == "B3") & (s.task == "binary") & s.selected].iloc[0]
    if sel_b3b["C"] == 16.0:
        ext = K.run_cv(train, ["B3"], prep, emo, {"B3": K.B3_BINARY_EXTENSION}, tasks=("binary",), log=log, tag="b3bin_ext")
        cv = pd.concat([cv, ext], ignore_index=True)
        se = K.summarise_cv(ext)
        best = se[se.selected].iloc[0]
        decision({"id": "MB-DEC-3", "rule": "protocol s7 B3 binary C extension",
                  "inputs": {"grid_best": float(sel_b3b.cv_macro_f1_mean), "ext_best": float(best.cv_macro_f1_mean),
                             "ext_C": best.C, "ext_cw": best.class_weight},
                  "decision": f"B3 binary uses C={best.C} cw={best.class_weight}" if best.cv_macro_f1_mean > sel_b3b.cv_macro_f1_mean
                  else "keep C=16 (extension not better)"})
        if best.cv_macro_f1_mean > sel_b3b.cv_macro_f1_mean:
            s.loc[(s.family == "B3") & (s.task == "binary"), "selected"] = False
            s = pd.concat([s, se.assign(tag="b3bin_ext")], ignore_index=True)
        else:
            s = pd.concat([s, se.assign(selected=False)], ignore_index=True)
    csv(cv, C.METRICS / "classical_cv_folds.csv")
    csv(s, C.METRICS / "classical_cv_summary.csv")
    dcv = K.dummy_cv(train)
    csv(dcv, C.METRICS / "dummy_cv_folds.csv")
    # ---- 3. OOF scores for every family's selected config ----------------------------------------------
    sel = s[s.selected]
    specs = {}
    for _, r in sel.iterrows():
        cw = None if r.class_weight == "None" else r.class_weight
        specs[f"{r.family}__{r.task}"] = (r.family, r.task, float(r.C), cw)
    oof = K.oof_scores(train, specs, prep, emo, log)
    np.savez(C.PREDICTIONS / "classical_oof_scores.npz", pair_id=np.asarray(train.pair_id.values, dtype="U"), fold=oof["folds"],
             **{k: v for k, v in oof["scores"].items()})
    yb, Ym = train[C.BINARY].values, train[C.LABELS].values
    rows, res_all = [], {}
    for fam in fams:
        stype = "margin" if K.FAMILIES[fam]["clf"] == "svm" else "log_odds"
        res = pp.assess_and_fit(oof["scores"][f"{fam}__binary"], yb, oof["scores"][f"{fam}__multilabel"], Ym,
                                oof["folds"], "platt", stype)
        res["calibration_data"] = "out-of-fold scores on the official training partition (5 group-aware folds)"
        res_all[fam] = res
        est = res["development_estimates"]
        rows.append({"family": fam, "model_id": K.FAMILIES[fam]["id"],
                     "C_binary": specs[f"{fam}__binary"][2], "cw_binary": str(specs[f"{fam}__binary"][3]),
                     "C_multilabel": specs[f"{fam}__multilabel"][2], "cw_multilabel": str(specs[f"{fam}__multilabel"][3]),
                     "cv_binary_macro_f1": float(sel[(sel.family == fam) & (sel.task == "binary")].cv_macro_f1_mean.iloc[0]),
                     "cv_ml_macro_f1": float(sel[(sel.family == fam) & (sel.task == "multilabel")].cv_macro_f1_mean.iloc[0]),
                     "oof_cf_tuned_binary_macro_f1": est["crossfit_tuned_binary_macro_f1"],
                     "oof_cf_tuned_ml_macro_f1": est["crossfit_tuned_ml_macro_f1"],
                     "oof_cf_binary_ece": est["crossfit_calibrated"]["binary_ece"],
                     "oof_cf_ml_macro_ece": est["crossfit_calibrated"]["ml_macro_ece"],
                     "oof_raw_binary_ece": est.get("raw", {}).get("binary_ece"),
                     "oof_raw_ml_macro_ece": est.get("raw", {}).get("ml_macro_ece"),
                     "oof_raw_default_ml_macro_f1": est.get("raw_default_ml_macro_f1"),
                     "threshold_policy": res["thresholds"]["multilabel_policy"],
                     "binary_threshold": res["thresholds"]["binary_threshold"]})
    tab = pd.DataFrame(rows)
    # ---- 4. F1 = strongest calibrated LR family (tie -> simpler) --------------------------------------
    order = ["B1", "B2a", "B2b", "B3"]
    lr = tab[tab.family.isin(order)].set_index("family").oof_cf_tuned_ml_macro_f1
    best = lr.max()
    f1_fam = next(f for f in order if lr[f] >= best - C.TIE_MARGIN)
    decision({"id": "MB-DEC-4", "rule": "protocol s10 F1 = strongest calibrated LR, tie -> simpler",
              "inputs": lr.to_dict(), "decision": f"F1 = {f1_fam}"})
    # ---- 5. full-training fits for all five families + bundles ---------------------------------------
    sizes = []
    for fam in fams:
        models, secs, src = {}, {}, {}
        for task in ("binary", "multilabel"):
            _, _, Cv, cw = specs[f"{fam}__{task}"]
            models[task], secs[task] = K.fit_full(train, fam, task, Cv, cw, prep, emo)
            src[task] = {"C": Cv, "class_weight": str(cw)}
        name = f"modelB_{fam}cal" if fam != "B4" else "modelB_B4cal"
        K.save_bundle(name, models, res_all[fam], fam, prep, emo,
                      {"fitting_data": "official training partition (7,092)", "calibration_data": res_all[fam]["calibration_data"],
                       "n_fit": len(train), "n_calibration": len(train), "selection_data": "5-fold group CV inside training",
                       "hyperparameters": src, "fit_seconds": secs,
                       "n_features": {t: K.n_features(m) for t, m in models.items()}})
        bdir = C.MODELS / name
        mb = sum(p.stat().st_size for p in bdir.rglob("*") if p.is_file()) / 2**20
        tab.loc[tab.family == fam, "bundle"] = name
        tab.loc[tab.family == fam, "fit_seconds_total"] = sum(secs.values())
        tab.loc[tab.family == fam, "n_features_multilabel"] = K.n_features(models["multilabel"])
        tab.loc[tab.family == fam, "bundle_mib"] = mb
        log(f"{name}: OOF cf tuned ML {tab.loc[tab.family == fam, 'oof_cf_tuned_ml_macro_f1'].iloc[0]:.4f}, "
            f"bin {tab.loc[tab.family == fam, 'oof_cf_tuned_binary_macro_f1'].iloc[0]:.4f}, {mb:.1f} MiB")
    tab["n_fit"] = len(train)
    csv(tab, C.METRICS / "classical_oof_calibrated_summary.csv")
    save_json({f: {k: v for k, v in r.items()} for f, r in res_all.items()}, C.METRICS / "classical_postproc.json")
    # ---- 6. matched reference (FIT only; DEV_CAL calibration) -----------------------------------------
    out["matched"] = matched_b3(d, specs, prep, emo)
    out.update({"prep": prep, "emoji": emo, "F1_family": f1_fam, "seconds": round(time.time() - t_start, 1)})
    save_json(out, C.METRICS / "classical_stage_summary.json")
    return out


def matched_b3(d: dict, specs: dict, prep: str, emo: str) -> dict:
    from . import classical as K
    from ..phase2.train import quick_metrics   # read-only reuse
    fit, ds, dc = d["fit"], d["dev_sel"], d["dev_cal"]
    pipes, secs = {}, {}
    for task in ("binary", "multilabel"):
        _, _, Cv, cw = specs[f"B3__{task}"]
        pipes[task], secs[task] = K.fit_full(fit, "B3", task, Cv, cw, prep, emo)
    scores = {}
    pdir = C.PREDICTIONS / "modelB_B3_matched"
    pdir.mkdir(parents=True, exist_ok=True)
    for split, df in (("dev_sel", ds), ("dev_cal", dc)):
        X = K.texts_for(df, prep, emo)
        sb, sm = K.raw_scores(pipes["binary"], X, "B3"), K.raw_scores(pipes["multilabel"], X, "B3")
        scores[split] = (sb, sm)
        np.savez(pdir / f"{split}_logits.npz", pair_id=np.asarray(df.pair_id.values, dtype="U"), binary=sb, multilabel=sm)
    res = pp.assess_and_fit(scores["dev_cal"][0], dc[C.BINARY].values, scores["dev_cal"][1], dc[C.LABELS].values,
                            pp.calibration_parts(dc), "platt", "log_odds")
    res["calibration_data"] = "DEV_CAL (same as neural models; 4 group-disjoint parts for cross-fitting)"
    res["dev_sel_raw"] = quick_metrics(ds[C.BINARY].values, ds[C.LABELS].values, *scores["dev_sel"])
    K.save_bundle("modelB_B3_matched", pipes, res, "B3", prep, emo,
                  {"fitting_data": "FIT subset (5,653), identical to neural models", "n_fit": len(fit),
                   "calibration_data": res["calibration_data"], "n_calibration": len(dc), "n_selection": len(ds),
                   "hyperparameters": {t: {"C": specs[f"B3__{t}"][2], "class_weight": str(specs[f"B3__{t}"][3])} for t in pipes},
                   "fit_seconds": secs, "n_features": {t: K.n_features(m) for t, m in pipes.items()}})
    save_json(res, C.METRICS / "matched_B3_postproc.json")
    log(f"matched B3: DEV_SEL raw ML@best-global {res['dev_sel_raw']['ml_macro_f1_bestglobal']:.4f}, "
        f"DEV_CAL cf tuned ML {res['development_estimates']['crossfit_tuned_ml_macro_f1']:.4f}")
    return {"dev_sel_raw": res["dev_sel_raw"], "dev_cal_estimates": res["development_estimates"],
            "thresholds": res["thresholds"]}


# =============================================================================================
# Neural post-processing (temperature scaling + thresholds on DEV_CAL; DEV_SEL report only)
# =============================================================================================
def _logits(run: str, split: str):
    z = np.load(C.PREDICTIONS / run / f"{split}_logits.npz", allow_pickle=False)
    return z["pair_id"], z["binary"], z["multilabel"]


def neural_postproc(d: dict, run: str) -> dict:
    """Fit temperature scaling + thresholds on DEV_CAL (cross-fitted estimate on 4 parts) and write
    calibration.json / thresholds.json into the run bundle. DEV_SEL metrics are reported with the
    DEV_CAL-chosen thresholds (selection used DEV_SEL; calibration never sees DEV_SEL)."""
    from ..phase2.train import quick_metrics
    dc, ds = d["dev_cal"], d["dev_sel"]
    pid, sb, Sm = _logits(run, "dev_cal")
    assert list(pid) == list(dc.pair_id), "DEV_CAL order mismatch"
    parts = pp.calibration_parts(dc)
    res = pp.assess_and_fit(sb, dc[C.BINARY].values, Sm, dc[C.LABELS].values, parts, "temperature", "logit")
    out = C.MODELS / run
    save_json(res["calibrator"], out / "calibration.json")
    save_json(res["thresholds"], out / "thresholds.json")
    cfg = json.loads((out / "model_config.json").read_text(encoding="utf-8"))
    cfg["score_type"] = "logit"
    (out / "model_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    pid2, sb2, Sm2 = _logits(run, "dev_sel")
    assert list(pid2) == list(ds.pair_id)
    cal_ = pp.calibrator_from_dict(res["calibrator"])
    pb, Pm = pp.apply_calibrator(cal_, sb2, Sm2)
    t = res["thresholds"]
    db = (pb >= t["binary_threshold"]).astype(int)
    Dm = (Pm >= np.array([t["multilabel_thresholds"][l] for l in C.LABELS])[None, :]).astype(int)
    from sklearn.metrics import f1_score
    rj = json.loads((C.METRICS / f"run__{run}.json").read_text(encoding="utf-8"))
    row = {"run": run, "arch": rj["config"]["arch"], "hf_key": rj["config"]["hf_key"], "prep": rj["config"]["prep"],
           "emoji": rj["config"]["emoji"], "pos_weight": rj["config"]["pos_weight"], "seed": rj["config"]["seed"],
           "lr": rj["config"]["lr"], "best_epoch": rj["best_epoch"], "epochs_run": rj["epochs_run"],
           "train_seconds": rj["train_seconds"], "peak_gpu_mib": rj["peak_gpu_mib"], "n_params": rj["n_params_total"],
           **{f"dev_sel_{k}": v for k, v in rj["dev_sel_final"].items() if not k.startswith("f1_")},
           "dev_sel_tuned_binary_macro_f1": float(f1_score(ds[C.BINARY].values, db, average="macro")),
           "dev_sel_tuned_ml_macro_f1": float(f1_score(ds[C.LABELS].values, Dm, average="macro", zero_division=0)),
           "temperature_binary": res["calibrator"]["t_binary"], "temperature_multilabel": res["calibrator"]["t_multilabel_shared"],
           "dev_cal_cf_tuned_ml_macro_f1": res["development_estimates"]["crossfit_tuned_ml_macro_f1"],
           "dev_cal_cf_binary_ece": res["development_estimates"]["crossfit_calibrated"]["binary_ece"],
           "dev_cal_cf_ml_macro_ece": res["development_estimates"]["crossfit_calibrated"]["ml_macro_ece"],
           "dev_cal_raw_binary_ece": res["development_estimates"]["raw"]["binary_ece"],
           "dev_cal_raw_ml_macro_ece": res["development_estimates"]["raw"]["ml_macro_ece"],
           "threshold_policy": t.get("multilabel_policy"), "binary_threshold": t["binary_threshold"]}
    save_json(res, C.METRICS / f"postproc__{run}.json")
    return row


def stage_neural_postproc(d: dict) -> pd.DataFrame:
    runs = [json.loads(l) for l in (C.LOGS / "neural_runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    done = [r["run"] for r in runs if r["status"] == "completed"]
    rows = [neural_postproc(d, r) for r in dict.fromkeys(done)]
    df = pd.DataFrame(rows)
    csv(df, C.METRICS / "neural_development_comparison.csv")
    log(f"neural postproc: {len(df)} runs")
    return df


def run_metric(run: str, key: str = "ml_macro_f1_bestglobal") -> float:
    return float(json.loads((C.METRICS / f"run__{run}.json").read_text(encoding="utf-8"))["dev_sel_final"][key])
