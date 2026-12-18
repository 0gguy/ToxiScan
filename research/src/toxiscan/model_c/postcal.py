"""Precision comparison, calibration, thresholds (K0 / K1) and development bundles for Model C candidates.

* neural: CPU-fp32 DEV_CAL logits (deployment precision, long-input window policy) -> temperature scaling +
  thresholds, cross-fitted over 4 group-disjoint DEV_CAL quarters (pair-level parts mapped to both instances);
  CPU fp32 vs GPU fp32 vs GPU bf16 compared on DEV_CAL first.
* classical: OOF scores (5 pair-level folds) -> Platt + thresholds; final models refit on all training instances of
  the condition (T3 both scripts, T1 Banglish, T2 Bangla).
* specialists are calibrated on the instances of their own script only.
* K1 (script-specific calibration + thresholds) is a diagnostic, adopted only under the frozen rule.
Nothing here touches validation data.
"""
from __future__ import annotations

import json
import shutil
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ..phase2 import calibration as cal
from ..phase2 import postproc as pp
from ..phase2 import thresholds as th
from . import cfg as C
from . import data as D
from . import declog as L
from .classical import FAMILIES
from .scoring import ClassicalScorer, NeuralScorer, sha256

NEURAL_RUNS = {"R1": "mc_charcnn_T3_pw-sqrt_s42", "R2": "mc_xlmr_T3_s42", "R4": "mc_xlmr_T1_s42", "R5": "mc_xlmr_T2_s42",
               "R6": "mc_xlmr_T4_s42", "R7cons": "mc_xlmr_T3_cons0.5_s42", "R7pw": "mc_xlmr_T3_pw-sqrt_s42",
               "R8": "mc_xlmr_T3_s17"}
SPECIALIST_SCRIPT = {"T1": "banglish", "T2": "bangla"}


def dev_cal_parts(d) -> pd.Series:
    """4 group-disjoint quarters of DEV_CAL pairs (Model A procedure), mapped to instances by pair_id."""
    pc = d["pairs_dev_cal"]
    parts = pd.Series(pp.calibration_parts(pc), index=pc.pair_id.values)
    return parts


# ============================================================================ cross-fitting
def crossfit(sb, yb, Sm, Ym, parts, method, strata=None):
    """Held-out calibrated probabilities/decisions; strata (script array) -> separate fits per stratum (K1)."""
    n = len(yb)
    pb, Pm, db, Dm = np.zeros(n), np.zeros(Sm.shape), np.zeros(n, int), np.zeros(Sm.shape, int)
    groups = {"all": np.ones(n, bool)} if strata is None else {s: strata == s for s in np.unique(strata)}
    for _, g in groups.items():
        for k in np.unique(parts[g]):
            tr, te = g & (parts != k), g & (parts == k)
            c = pp.fit_calibrator(method, sb[tr], yb[tr], Sm[tr], Ym[tr])
            ptr, Ptr = pp.apply_calibrator(c, sb[tr], Sm[tr])
            t = th.fit_thresholds(yb[tr], ptr, Ym[tr], Ptr, parts[tr])
            pte, Pte = pp.apply_calibrator(c, sb[te], Sm[te])
            pb[te], Pm[te] = pte, Pte
            db[te] = (pte >= t["binary_threshold"]).astype(int)
            Dm[te] = th.apply(Pte, [t["multilabel_thresholds"][l] for l in C.LABELS])
    return pb, Pm, db, Dm


def per_script_estimates(yb, Ym, pb, Pm, db, Dm, script) -> dict:
    out = {}
    for s in np.unique(script):
        m = script == s
        cs = cal.calibration_summary(yb[m], pb[m], Ym[m], Pm[m])
        out[s] = {"binary_macro_f1": float(f1_score(yb[m], db[m], average="macro", zero_division=0)),
                  "ml_macro_f1": float(f1_score(Ym[m], Dm[m], average="macro", zero_division=0)),
                  **{k: v for k, v in cs.items() if k != "per_label"}}
    if len(out) == 2:
        out["balanced_ml_macro_f1"] = (out["banglish"]["ml_macro_f1"] + out["bangla"]["ml_macro_f1"]) / 2
        out["balanced_binary_macro_f1"] = (out["banglish"]["binary_macro_f1"] + out["bangla"]["binary_macro_f1"]) / 2
    return out


def fit_post(sb, yb, Sm, Ym, parts, method, score_type, script, unified: bool) -> dict:
    """Final K0 fit (+ K1 diagnostic and the frozen adoption rule for unified models)."""
    res = pp.assess_and_fit(sb, yb, Sm, Ym, parts, method, score_type)
    res["policy"] = "K0"
    k0 = per_script_estimates(yb, Ym, *crossfit(sb, yb, Sm, Ym, parts, method), script)
    res["crossfit_by_script_K0"] = k0
    if score_type != "margin":
        rb, Rm = cal.sigmoid(sb), cal.sigmoid(Sm)
        res["raw_by_script"] = per_script_estimates(yb, Ym, rb, Rm, (rb >= 0.5).astype(int), (Rm >= 0.5).astype(int), script)
    if unified:
        k1 = per_script_estimates(yb, Ym, *crossfit(sb, yb, Sm, Ym, parts, method, strata=script), script)
        res["crossfit_by_script_K1"] = k1
        gain = k1["balanced_ml_macro_f1"] - k0["balanced_ml_macro_f1"]
        drops = {s: k0[s]["ml_macro_f1"] - k1[s]["ml_macro_f1"] for s in C.SCRIPTS}
        adopt = gain >= 0.010 and all(v <= 0.005 for v in drops.values())
        res["K1_rule"] = {"balanced_gain": gain, "per_script_drop": drops, "adopted": bool(adopt)}
        if adopt:
            res["policy"] = "K1"
            res["per_script"] = {s: pp.assess_and_fit(sb[script == s], yb[script == s], Sm[script == s], Ym[script == s],
                                                      parts[script == s], method, score_type) for s in C.SCRIPTS}
    return res


# ============================================================================ neural
def precision_compare(name, texts, d) -> tuple[dict, tuple]:
    import torch
    ck = C.CHECKPOINTS / name
    t0 = time.perf_counter()
    cpu = NeuralScorer(ck, "cpu", "fp32").logits(texts)
    t_cpu = time.perf_counter() - t0
    out = {"cpu_fp32_seconds": t_cpu, "n": len(texts), "n_chunked_inputs": int((cpu[2] > 1).sum())}
    if torch.cuda.is_available():
        for prec in ("fp32", "bf16"):
            s = NeuralScorer(ck, "cuda", prec)
            g = s.logits(texts)
            del s
            torch.cuda.empty_cache()
            pc, pg = cal.sigmoid(np.column_stack([cpu[0], cpu[1]])), cal.sigmoid(np.column_stack([g[0], g[1]]))
            out[f"gpu_{prec}"] = {"max_abs_dp": float(np.abs(pc - pg).max()), "mean_abs_dp": float(np.abs(pc - pg).mean()),
                                  "binary_decision_changes_at_0.5": int(((pc[:, 0] >= .5) != (pg[:, 0] >= .5)).sum()),
                                  "category_decision_changes_at_0.5": int(((pc[:, 1:] >= .5) != (pg[:, 1:] >= .5)).sum())}
    return out, cpu


def write_neural_bundle(run_id, name, res, prec, d):
    ck = C.CHECKPOINTS / name
    out = C.MODELS / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in ("model_config.json",):
        shutil.copy2(ck / f, out / f)
    for sub in ("tokenizer", "encoder_config"):
        if (ck / sub).exists():
            shutil.copytree(ck / sub, out / sub)
    if (ck / "char_vocab.json").exists():
        shutil.copy2(ck / "char_vocab.json", out / "char_vocab.json")
    w = ck / "model.safetensors"
    (out / "WEIGHTS_REFERENCE.json").write_text(json.dumps({
        "weights": w.relative_to(C.ROOT).as_posix(), "sha256": sha256(w), "bytes": w.stat().st_size,
        "note": "weights are kept once in checkpoints/; the predictor verifies this checksum before loading"}, indent=1), encoding="utf-8")
    _write_post(out, res, {"run_id": run_id, "arch": json.loads((ck / "model_config.json").read_text())["arch"],
                           "precision_comparison_dev_cal": prec})


def _write_post(out, res, meta):
    (out / "calibration.json").write_text(json.dumps({"policy": res["policy"], "calibrator": res["calibrator"],
                                                      **({"per_script": {s: {"calibrator": r["calibrator"], "thresholds": r["thresholds"]}
                                                                         for s, r in res["per_script"].items()}} if res["policy"] == "K1" else {})},
                                                     indent=1), encoding="utf-8")
    (out / "thresholds.json").write_text(json.dumps(res["thresholds"], indent=1), encoding="utf-8")
    est = {k: v for k, v in res.items() if k not in ("calibrator", "thresholds", "per_script")}
    (out / "postproc_estimates.json").write_text(json.dumps({**meta, **est}, indent=1, default=str), encoding="utf-8")


def stage_neural_post():
    d = D.load()
    dc = d["dev_cal"]
    parts_pair = dev_cal_parts(d)
    done = {e["run"]: e["name"] for e in L.read("neural_runs.jsonl") if e["event"] == "completed"}
    rows = {}
    for rid, name in done.items():
        cond = json.loads((C.CHECKPOINTS / name / "model_config.json").read_text())["condition"]
        sub = dc if cond not in SPECIALIST_SCRIPT else dc[dc.script == SPECIALIST_SCRIPT[cond]].reset_index(drop=True)
        prec, (sb, sm, nw) = precision_compare(name, sub.text.tolist(), d)
        np.savez(C.PREDICTIONS / name / "dev_cal_logits_cpu_fp32.npz", instance_id=np.asarray(sub.instance_id.values, dtype="U"),
                 binary=sb, multilabel=sm, n_windows=nw)
        parts = parts_pair.loc[sub.pair_id].values
        res = fit_post(sb, sub[C.BINARY].values, sm, sub[C.LABELS].values, parts, "temperature", "logit", sub.script.values,
                       unified=cond not in SPECIALIST_SCRIPT)
        write_neural_bundle(rid, name, res, prec, d)
        rows[rid] = {"name": name, "policy": res["policy"], "K1_rule": res.get("K1_rule"), "precision": prec,
                     "temperature": res["calibrator"], "thresholds": {k: res["thresholds"][k] for k in ("binary_threshold", "multilabel_policy")},
                     "crossfit_by_script_K0": res["crossfit_by_script_K0"]}
        print(f"{rid} {name}: policy {res['policy']}, precision {prec}")
    (C.METRICS / "neural_postproc_summary.json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    return {k: {"policy": v["policy"], "gpu_fp32_maxdp": v["precision"].get("gpu_fp32", {}).get("max_abs_dp"),
                "gpu_bf16_changes": v["precision"].get("gpu_bf16", {}).get("binary_decision_changes_at_0.5")} for k, v in rows.items()}


# ============================================================================ classical
def classical_finalists() -> dict:
    sel = json.loads((C.CONFIGS / "classical_selection.json").read_text(encoding="utf-8"))
    fam = sel["strongest_recipe"]
    fid = FAMILIES[fam]["id"]
    out = {sel["best_lr_family"]: {"cond": "T3", "family": sel["best_lr_family"], "oof": f"oof__{FAMILIES[sel['best_lr_family']]['id']}.npz"},
           "C4": {"cond": "T3", "family": "C4", "oof": "oof__modelC_union_svm.npz"}}
    out[f"{fam}_T1"] = {"cond": "T1", "family": fam, "oof": f"oof__transfer_T1_{fid}.npz"}
    out[f"{fam}_T2"] = {"cond": "T2", "family": fam, "oof": f"oof__transfer_T2_{fid}.npz"}
    if fam not in out:
        out[fam] = {"cond": "T3", "family": fam, "oof": f"oof__{fid}.npz"}
    return {"selection": sel, "finalists": out}


def stage_classical_post():
    d = D.load()
    tr = d["train"]
    cf = classical_finalists()
    sel = cf["selection"]
    prep, emoji = sel["prep"]
    rows = {}
    for key, spec in cf["finalists"].items():
        fam, cond = spec["family"], spec["cond"]
        hp = {t: tuple(sel["selected"][fam][t]) for t in ("binary", "multilabel")}
        name = f"{FAMILIES[fam]['id']}" + ("" if cond == "T3" else f"_{cond}_{SPECIALIST_SCRIPT[cond]}_only")
        z = np.load(C.PREDICTIONS / spec["oof"], allow_pickle=False)
        assert (z["instance_id"] == tr.instance_id.values.astype("U")).all()
        m = np.ones(len(tr), bool) if cond == "T3" else (tr.script.values == SPECIALIST_SCRIPT[cond])
        sub = tr[m].reset_index(drop=True)
        stype = "margin" if FAMILIES[fam]["clf"] == "svm" else "log_odds"
        res = fit_post(z["binary"][m], sub[C.BINARY].values, z["multilabel"][m], sub[C.LABELS].values, sub.fold.values,
                       "platt", stype, sub.script.values, unified=cond == "T3")
        t0 = time.perf_counter()
        sc = ClassicalScorer.fit(sub.text.tolist(), sub[C.BINARY].values, sub[C.LABELS].values, fam, hp, prep, emoji)
        fit_s = time.perf_counter() - t0
        out = C.MODELS / name
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        import joblib
        for task, p in sc.pipes.items():
            joblib.dump(p, out / f"{task}.joblib", compress=3)
        from .classical import FAMILIES as F
        (out / "model_config.json").write_text(json.dumps({
            "arch": "classical", "family": fam, "family_id": F[fam]["id"], "description": F[fam]["desc"], "condition": cond,
            "score_type": stype, "labels": C.LABELS, "binary_target": C.BINARY, "binary_definition": "1 if any of the nine toxic labels is 1",
            "text_input": "one text instance (any script)" if cond == "T3" else f"{SPECIALIST_SCRIPT[cond]} only (matched control)",
            "prep": prep, "emoji": emoji, "hyperparameters": {k: list(v) for k, v in hp.items()},
            "fitting_data": f"all official training instances of condition {cond} ({len(sub)} instances / {sub.pair_id.nunique()} pairs)",
            "calibration_data": "out-of-fold scores (5 pair-level group-aware folds)", "split_fingerprint": C.SPLIT_FINGERPRINT,
            "model_version": f"modelC-{name}", "seed": C.SEED, "refit_seconds": fit_s}, indent=1), encoding="utf-8")
        _write_post(out, res, {"arch": "classical", "condition": cond})
        rows[name] = {"policy": res["policy"], "K1_rule": res.get("K1_rule"), "crossfit_by_script_K0": res["crossfit_by_script_K0"],
                      "refit_seconds": fit_s}
    (C.METRICS / "classical_postproc_summary.json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    return {k: {"policy": v["policy"], "K0_balanced": v["crossfit_by_script_K0"].get("balanced_ml_macro_f1")} for k, v in rows.items()}
