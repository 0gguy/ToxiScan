"""Phase 2 stage functions (called by scripts/run_phase2.py and the notebook)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

import joblib
import numpy as np
import pandas as pd

from .. import baselines as bs
from .. import config
from ..utils import save_json
from . import classical as cl
from . import p2config as C
from . import postproc as pp

ENC = "utf-8-sig"


def _csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding=ENC)


def log(msg):
    print(msg, flush=True)
    C.LOGS.mkdir(parents=True, exist_ok=True)
    with open(C.LOGS / "phase2.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


# ==========================================================================================
# Classical optimisation
# ==========================================================================================
def stage_classical(d: dict) -> dict:
    train = d["train"]
    t0 = time.perf_counter()
    cv, summ = cl.extended_cv_b3_binary(train, log)
    _csv(cv, C.METRICS / "classical_extended_cv_folds.csv")
    _csv(summ, C.METRICS / "classical_extended_cv_summary.csv")
    sel = summ[summ.selected].iloc[0]
    cw = None if sel["class_weight"] == "None" else sel["class_weight"]
    b3_bin = (float(sel["C"]), cw)
    log(f"B3o binary selected C={b3_bin[0]} class_weight={b3_bin[1]} (CV macro-F1 {sel['cv_macro_f1_mean']:.4f})")

    specs = cl.model_specs(b3_bin)
    oof = cl.oof_scores(train, specs, log)
    np.savez(C.PREDICTIONS / "classical_oof_scores.npz", pair_id=train["pair_id"].values.astype(str), fold=oof["folds"],
             **{k.replace("+", "p"): v for k, v in oof["scores"].items()})

    yb, Ym = train[C.BINARY].values, train[C.LABELS].values
    bundles = {"B2a": ("B2a__binary", "B2a__multilabel", "B2a_charwb_LR"),
               "B3o": ("B3o__binary", "B3__multilabel", "B3_word+charwb_LR"),
               "B4cal": ("B4__binary", "B4__multilabel", "B4_word+charwb_SVM")}
    out = {"b3_binary_selected": {"C": b3_bin[0], "class_weight": str(b3_bin[1])}, "bundles": {}}
    for bname, (nb, nm, fam) in bundles.items():
        stype = "margin" if bs.FAMILIES[fam]["clf"] == "svm" else "log_odds"
        res = pp.assess_and_fit(oof["scores"][nb], yb, oof["scores"][nm], Ym, oof["folds"], "platt", stype)
        res["calibration_data"] = "out-of-fold scores on the official training partition (5 group-aware folds)"
        # Final models on the full official training partition.
        models = {}
        for task, name in (("binary", nb), ("multilabel", nm)):
            _, _, Cval, cwv = specs[name]
            p1 = cl.PHASE1_SELECTED[(fam, task)]
            if (Cval, cwv) == p1:
                models[task] = cl.load_phase1_model(fam, task)        # identical config -> reuse Phase 1 fit
                src = "phase1_model_reused"
            else:
                models[task], secs = cl.fit_full(train, fam, task, Cval, cwv)
                src = f"refit_on_train ({secs:.1f}s)"
            res.setdefault("model_source", {})[task] = {"C": Cval, "class_weight": str(cwv), "source": src}
        save_classical_bundle(f"classical_{bname}", models, res, fam, stype)
        out["bundles"][bname] = res
        log(f"{bname}: OOF cross-fitted tuned binary F1 {res['development_estimates']['crossfit_tuned_binary_macro_f1']:.4f} "
            f"| ML F1 {res['development_estimates']['crossfit_tuned_ml_macro_f1']:.4f} "
            f"| policy {res['thresholds']['multilabel_policy']}")

    out["matched_B3"] = stage_matched_b3(d, b3_bin)
    out["seconds"] = time.perf_counter() - t0
    save_json(out, C.METRICS / "classical_optimisation.json")
    return out


def save_classical_bundle(name, models: dict, res: dict, fam: str, score_type: str):
    out = C.MODELS / name
    out.mkdir(parents=True, exist_ok=True)
    for task, m in models.items():
        joblib.dump(m, out / f"{task}.joblib", compress=3)
    save_json(res["calibrator"], out / "calibration.json")
    save_json(res["thresholds"], out / "thresholds.json")
    save_json({"arch": "classical", "family": fam, "score_type": score_type, "labels": C.LABELS,
               "binary_target": C.BINARY, "binary_definition": "1 if any of the nine toxic labels is 1",
               "text_input": C.TEXT, "preprocessing": "E0 (TF-IDF lowercasing only)",
               "split_fingerprint": C.SPLIT_FINGERPRINT, "model_version": f"modelA-{name}",
               "model_source": res.get("model_source"), "seed": C.SEED}, out / "model_config.json")
    shutil.copy(out / "calibration.json", C.CALIBRATION / f"{name}.json")
    shutil.copy(out / "thresholds.json", C.THRESHOLDS / f"{name}.json")


def stage_matched_b3(d: dict, b3_bin) -> dict:
    """B3 trained on the neural FIT subset; calibrated / thresholded on DEV_CAL like the neural models."""
    fam = "B3_word+charwb_LR"
    fit = d["fit"]
    pipes = {"binary": bs.build_pipeline(fam, *b3_bin, "binary"),
             "multilabel": bs.build_pipeline(fam, *cl.PHASE1_SELECTED[(fam, "multilabel")], "multilabel")}
    for task, p in pipes.items():
        p.fit(fit[C.TEXT].values, bs.targets(fit, task))
        bs.strip_for_saving(p)
    scores = {}
    for split in ("dev_sel", "dev_cal"):
        sb, _ = cl.raw_scores(pipes["binary"], d[split][C.TEXT].values, fam)
        sm, _ = cl.raw_scores(pipes["multilabel"], d[split][C.TEXT].values, fam)
        scores[split] = (sb, sm)
        pdir = C.PREDICTIONS / "B3_matched"
        pdir.mkdir(parents=True, exist_ok=True)
        np.savez(pdir / f"{split}_logits.npz", pair_id=d[split]["pair_id"].values.astype(str), binary=sb, multilabel=sm)
    dc = d["dev_cal"]
    res = pp.assess_and_fit(*scores["dev_cal"][:1], dc[C.BINARY].values, scores["dev_cal"][1], dc[C.LABELS].values,
                            pp.calibration_parts(dc), "platt", "log_odds")
    res["calibration_data"] = "DEV_CAL (same as neural models)"
    res["model_source"] = {"binary": {"C": b3_bin[0], "class_weight": str(b3_bin[1]), "source": "fit_subset"},
                           "multilabel": {"C": 4.0, "class_weight": "balanced", "source": "fit_subset"}}
    from .train import quick_metrics
    res["dev_sel_raw"] = quick_metrics(d["dev_sel"][C.BINARY].values, d["dev_sel"][C.LABELS].values, *scores["dev_sel"])
    save_classical_bundle("classical_B3_matched", pipes, res, fam, "log_odds")
    log(f"matched B3 (FIT subset): DEV_SEL ML macro-F1 {res['dev_sel_raw']['ml_macro_f1']:.4f}, "
        f"binary {res['dev_sel_raw']['binary_macro_f1']:.4f}")
    return res


# ==========================================================================================
# Neural post-processing (calibration + thresholds on DEV_CAL) and development comparison
# ==========================================================================================
def completed_runs() -> list[str]:
    return sorted(p.name[len("run__"):-len(".json")] for p in C.METRICS.glob("run__*.json"))


def _load_logits(run, split):
    z = np.load(C.PREDICTIONS / run / f"{split}_logits.npz", allow_pickle=False)
    return z["pair_id"], z["binary"], z["multilabel"]


def stage_neural_postproc(d: dict, runs=None) -> pd.DataFrame:
    """Fits temperature scaling + thresholds on DEV_CAL for every completed neural run (no validation data)."""
    from transformers import AutoConfig
    from .tokenization import CANDIDATES
    dc = d["dev_cal"]
    parts = pp.calibration_parts(dc)
    rows = []
    for run in runs or completed_runs():
        ids, sb, sm = _load_logits(run, "dev_cal")
        assert (ids == dc["pair_id"].values.astype(str)).all()
        res = pp.assess_and_fit(sb, dc[C.BINARY].values, sm, dc[C.LABELS].values, parts, "temperature", "logit")
        res["calibration_data"] = "DEV_CAL (4 group-disjoint parts for cross-fitting)"
        bdir = C.MODELS / run
        save_json(res["calibrator"], bdir / "calibration.json")
        save_json(res["thresholds"], bdir / "thresholds.json")
        save_json(res, C.CALIBRATION / f"{run}__postproc.json")
        shutil.copy(bdir / "thresholds.json", C.THRESHOLDS / f"{run}.json")
        cfgj = json.loads((bdir / "model_config.json").read_text(encoding="utf-8"))
        if cfgj["arch"] == "transformer" and not (bdir / "encoder_config" / "config.json").exists():
            spec = CANDIDATES[cfgj["train_config"]["hf_key"]]
            AutoConfig.from_pretrained(spec["hf_id"], revision=spec["revision"]).save_pretrained(bdir / "encoder_config")
        rows.append({"run": run, **_dev_row(run, d, res)})
    tab = pd.DataFrame(rows)
    _csv(tab, C.METRICS / "neural_development_comparison.csv")
    return tab


def _dev_row(run, d, res) -> dict:
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    from .textprep import has_emoji
    rj = json.loads((C.METRICS / f"run__{run}.json").read_text(encoding="utf-8")) if (C.METRICS / f"run__{run}.json").exists() else {}
    est = res["development_estimates"]
    row = {"arch": rj.get("config", {}).get("arch", "classical"),
           "preprocessing": rj.get("config", {}).get("preprocessing", "E0"),
           "pos_weight": rj.get("config", {}).get("pos_weight", "n/a"), "seed": rj.get("config", {}).get("seed", 42),
           "best_epoch": rj.get("best_epoch"), "epochs_run": rj.get("epochs_run"),
           "train_seconds": rj.get("train_seconds"), "peak_gpu_mib": rj.get("peak_gpu_mib"),
           "n_params_trainable": rj.get("n_params_trainable")}
    sel = rj.get("dev_sel_final") or {}
    for k in ("ml_macro_f1_bestglobal", "ml_macro_f1", "ml_macro_ap", "binary_macro_f1", "binary_roc_auc", "loss"):
        row[f"dev_sel_{k}"] = sel.get(k)
    row.update({"dev_cal_cf_tuned_ml_macro_f1": est["crossfit_tuned_ml_macro_f1"],
                "dev_cal_cf_tuned_binary_macro_f1": est["crossfit_tuned_binary_macro_f1"],
                "dev_cal_cf_binary_ece": est["crossfit_calibrated"]["binary_ece"],
                "dev_cal_cf_ml_macro_ece": est["crossfit_calibrated"]["ml_macro_ece"],
                "dev_cal_raw_binary_ece": est.get("raw", {}).get("binary_ece"),
                "dev_cal_raw_ml_macro_ece": est.get("raw", {}).get("ml_macro_ece"),
                "threshold_policy": res["thresholds"]["multilabel_policy"]})
    # Emoji subgroups on DEV_SEL+DEV_CAL (raw sigmoid scores; threshold-free AP + binary F1 at 0.5)
    pieces = []
    for split in ("dev_sel", "dev_cal"):
        ids, sb, sm = _load_logits(run, split)
        df = d[split]
        assert (ids == df["pair_id"].values.astype(str)).all()
        pieces.append((df, sb, sm))
    df = pd.concat([p[0] for p in pieces], ignore_index=True)
    sb = np.concatenate([p[1] for p in pieces]); sm = np.concatenate([p[2] for p in pieces])
    emo = df[C.TEXT].map(has_emoji).values
    for name, m in (("emoji", emo), ("no_emoji", ~emo)):
        y, Y = df[C.BINARY].values[m], df[C.LABELS].values[m]
        row[f"dev_{name}_n"] = int(m.sum())
        row[f"dev_{name}_binary_macro_f1"] = float(f1_score(y, sb[m] >= 0, average="macro"))
        row[f"dev_{name}_binary_auc"] = float(roc_auc_score(y, sb[m]))
        row[f"dev_{name}_ml_macro_ap"] = float(np.mean([average_precision_score(Y[:, j], sm[m, j])
                                                        for j in range(Y.shape[1]) if Y[:, j].sum() > 0]))
    return row


# ==========================================================================================
# P2 counterfactual diagnostic
# ==========================================================================================
def stage_counterfactual(bundles: dict) -> pd.DataFrame:
    from . import counterfactual as cf
    from .inference import ToxiScanPredictor
    cs = cf.build()
    _csv(cs, C.DIAGNOSTICS / "p2_counterfactual_set.csv")
    items, summ = [], []
    for name, b in bundles.items():
        p = ToxiScanPredictor(b, device="cuda" if not name.startswith("classical") else "cpu")
        pb, Pm = p.predict_proba(cs["text"].tolist())
        db, _ = p.decide(pb, Pm)
        it, s = cf.evaluate(cs, pb, db, name)
        items.append(it); summ.append(s)
    items, summ = pd.concat(items), pd.concat(summ)
    _csv(items, C.DIAGNOSTICS / "p2_counterfactual_predictions.csv")
    _csv(summ, C.DIAGNOSTICS / "p2_counterfactual_summary.csv")
    return summ


# ==========================================================================================
# P1 neural block-aware diagnostic
# ==========================================================================================
def stage_p1_neural(d: dict, cfg, epochs: int) -> pd.DataFrame:
    from . import diagnostics as dg
    train = d["train"]
    out = {}
    for scheme in ("block", "random"):
        sb, sm, secs = dg.neural_scheme_oof(cfg, train, epochs, scheme, log)
        out[scheme] = (sb, sm)
        np.savez(C.PREDICTIONS / f"p1_{scheme}_oof__{cfg.name}.npz", pair_id=train["pair_id"].values.astype(str), binary=sb, multilabel=sm)
        log(f"P1 neural {scheme} total train seconds {secs:.0f}")
    tab = dg.compare_schemes(train, cfg.name, out["block"], out["random"])
    _csv(tab, C.DIAGNOSTICS / f"p1_block_vs_random__{cfg.name}.csv")
    return tab


# ==========================================================================================
# Finalists on official validation
# ==========================================================================================
def stage_finalists(finalists: dict, d: dict, criteria: str) -> dict:
    from sklearn.metrics import f1_score
    from . import finalists as fz
    from . import gboot
    val = d["val"]
    res = fz.evaluate_finalists(finalists, val, criteria)
    summ, per = res["summary"], res["per_label"]
    groups, blocks = val["group_id"].values, (val["source_row"].values // 500)
    yb, Y = val[C.BINARY].values, val[C.LABELS].values
    mf_b = lambda a, b: f1_score(a, b, average="macro", zero_division=0)
    ci_rows = []
    for name, p in res["preds"].items():
        for metric, y, dec in (("binary_macro_f1", yb, p["db"]), ("ml_macro_f1", Y, p["Dm"])):
            g = gboot.group_bootstrap(mf_b, [y, dec], groups, C.N_BOOT, seed=0)
            bl = gboot.group_bootstrap(mf_b, [y, dec], blocks, C.N_BOOT, seed=0)
            ci_rows.append({"model": name, "metric": metric, "estimate": g["estimate"], "ci_low": g["ci_low"],
                            "ci_high": g["ci_high"], "block_ci_low": bl["ci_low"], "block_ci_high": bl["ci_high"],
                            "n_groups": g["n_clusters"], "n_blocks": bl["n_clusters"]})
    ci = pd.DataFrame(ci_rows)
    names = list(res["preds"])
    pairs = []
    for i, a in enumerate(names):
        for bname in names[i + 1:]:
            for metric, y, key in (("binary_macro_f1", yb, "db"), ("ml_macro_f1", Y, "Dm")):
                r = gboot.paired_group_bootstrap(mf_b, y, res["preds"][a][key], res["preds"][bname][key], groups, C.N_BOOT, seed=1)
                pairs.append({"metric": metric, "model_a": a, "model_b": bname, **r})
    pairs = pd.DataFrame(pairs)
    _csv(summ, C.METRICS / "validation_finalists_summary.csv")
    _csv(per, C.METRICS / "validation_finalists_per_label.csv")
    _csv(ci, C.METRICS / "validation_finalists_bootstrap_ci.csv")
    _csv(pairs, C.METRICS / "validation_finalists_paired_bootstrap.csv")
    res.update({"ci": ci, "pairs": pairs})
    return res


def stage_analysis(res: dict, d: dict, primary: list[str]) -> dict:
    from . import analysis as an
    val, train = d["val"], d["train"]
    Y, yb = val[C.LABELS].values, val[C.BINARY].values
    out = {}
    cons_rows, cons_rates, sub_rows, err_rows, card_rows, lab_rows = [], {}, [], [], [], []
    for name, p in res["preds"].items():
        pol, rates = an.consistency(val, p["pb"], p["Pm"], p["db"], p["Dm"])
        pol.insert(0, "model", name); cons_rows.append(pol); cons_rates[name] = rates
        s = an.subgroup_errors(val, p["db"], p["Dm"], train[C.TEXT].values); s.insert(0, "model", name); sub_rows.append(s)
        c = an.cardinality(Y, p["Dm"], yb == 1); c.insert(0, "model", name); card_rows.append(c)
        l = an.label_error_summary(Y, p["Dm"], p["Pm"]); l.insert(0, "model", name); lab_rows.append(l)
        if name in primary:
            e = an.error_examples(val, p["pb"], p["Pm"], p["db"], p["Dm"]); e.insert(0, "model", name); err_rows.append(e)
            sm = an.substitution_matrix(Y, p["Dm"])
            sm.to_csv(C.DIAGNOSTICS / f"label_substitution__{name}.csv", encoding=ENC)
    _csv(pd.concat(cons_rows), C.DIAGNOSTICS / "consistency_policies.csv")
    save_json(cons_rates, C.DIAGNOSTICS / "consistency_rates.json")
    _csv(pd.concat(sub_rows), C.DIAGNOSTICS / "validation_subgroup_errors.csv")
    _csv(pd.concat(card_rows), C.DIAGNOSTICS / "validation_label_cardinality.csv")
    _csv(pd.concat(lab_rows), C.DIAGNOSTICS / "validation_label_error_summary.csv")
    if err_rows:
        _csv(pd.concat(err_rows), C.DIAGNOSTICS / "validation_error_examples.csv")
    return {"consistency": cons_rates}


# ==========================================================================================
# Reload equivalence + CPU inference
# ==========================================================================================
def _rss_mib() -> float:
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.WorkingSetSize / 2**20


def stage_reload_and_cpu(bundles: dict, d: dict) -> pd.DataFrame:
    """For each bundle: reload on CPU, compare with the saved DEV_CAL scores, measure CPU latency."""
    import gc
    from .inference import ToxiScanPredictor
    dc = d["dev_cal"]
    texts = dc[C.TEXT].tolist()
    rows = []
    for name, b in bundles.items():
        gc.collect()
        rss0 = _rss_mib()
        t0 = time.perf_counter()
        p = ToxiScanPredictor(b, device="cpu")
        load_s = time.perf_counter() - t0
        sb, sm = p.raw_scores(texts)
        sb2, sm2 = ToxiScanPredictor(b, device="cpu").raw_scores(texts)
        row = {"bundle": name, "load_seconds": load_s, "rss_increase_mib_after_load_and_scoring": _rss_mib() - rss0,
               "cpu_reload_identical": bool(np.array_equal(sb, sb2) and np.array_equal(sm, sm2))}
        ref = C.PREDICTIONS / (name if not name.startswith("classical") else "B3_matched") / "dev_cal_logits.npz"
        if name.startswith("classical") and name != "classical_B3_matched":
            ref = None
        if ref is not None and ref.exists():
            z = np.load(ref)
            pb_ref, Pm_ref = apply_calib(p, z["binary"], z["multilabel"])
            pb, Pm = apply_calib(p, sb, sm)
            row.update({"reference": "saved DEV_CAL scores (GPU bf16 for transformers)",
                        "max_abs_dprob_binary": float(np.abs(pb - pb_ref).max()),
                        "max_abs_dprob_labels": float(np.abs(Pm - Pm_ref).max()),
                        "binary_decision_agreement": float(np.mean((pb >= p.t_bin) == (pb_ref >= p.t_bin))),
                        "label_decision_agreement": float(np.mean((Pm >= p.t_ml) == (Pm_ref >= p.t_ml)))})
        lat = []
        for t in texts[:200]:
            t1 = time.perf_counter(); p.predict(t); lat.append(time.perf_counter() - t1)
        t1 = time.perf_counter(); p.predict(texts); batch_s = time.perf_counter() - t1
        row.update({"cpu_latency_single_ms_median": 1000 * float(np.median(lat)),
                    "cpu_latency_single_ms_p95": 1000 * float(np.percentile(lat, 95)),
                    "cpu_batch_ms_per_comment": 1000 * batch_s / len(texts),
                    "bundle_size_mb": sum(f.stat().st_size for f in Path(b).rglob("*") if f.is_file()) / 1e6})
        rows.append(row)
        log(f"reload/CPU {name}: {row}")
        del p
    tab = pd.DataFrame(rows)
    _csv(tab, C.METRICS / "reload_and_cpu_inference.csv")
    return tab


def apply_calib(p, sb, sm):
    return pp.apply_calibrator(p.calibrator, sb, sm)
