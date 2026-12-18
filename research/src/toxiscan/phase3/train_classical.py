"""Experiments E (B3n, normalisation-aware) and F (B3aug, spelling augmentation).

Both reuse the frozen B3o recipe (word 1-2 + char_wb 2-5 TF-IDF, liblinear LR; binary C=32 balanced,
multi-label C=4 balanced one-vs-rest). Every fold-specific step (dictionary, augmentation, vectoriser,
classifier) sees only that fold's fitting rows. Platt calibration and thresholds come from the OOF
scores, exactly like classical_B3o in Phase 2.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .. import baselines as bs
from ..phase2 import classical as cl
from ..phase2 import postproc as pp
from ..utils import save_json, sha256_file
from . import dictionary as D, p3config as C
from .normalise import Normaliser
from .perturb import Perturber

FAM = "B3_word+charwb_LR"
PARAMS = {"binary": (32.0, "balanced"), "multilabel": (4.0, "balanced")}


# ---- preparation strategies: fit_rows -> (texts_fit, y_frame_fit, apply_fn) -------------------
def prep_normalised(mode="N2"):
    def f(fit_rows: pd.DataFrame):
        norm = Normaliser(D.build(fit_rows), mode)
        return norm.many(fit_rows[C.TEXT].tolist()), fit_rows, norm.many, len(norm.map)
    return f


def augment_rows(fit_rows: pd.DataFrame) -> pd.DataFrame:
    """One SYN-S2 variant per fitting comment (same labels), kept inside the same fitting set."""
    pt = Perturber()
    rows = []
    for r in fit_rows.itertuples(index=False):
        res = pt.perturb(getattr(r, C.TEXT), f"AUG|{r.pair_id}", "SYN", "S2")
        if res["status"] != "unchanged" and res["perturbed"] != getattr(r, C.TEXT):
            rows.append(res["perturbed"])
        else:
            rows.append(None)
    aug = fit_rows.assign(**{C.TEXT: rows}).dropna(subset=[C.TEXT])
    aug = aug.assign(pair_id=aug.pair_id + "_aug")
    out = pd.concat([fit_rows, aug], ignore_index=True)
    return out.drop_duplicates(subset=[C.TEXT] + [C.BINARY] + C.LABELS)


def prep_augmented():
    def f(fit_rows: pd.DataFrame):
        a = augment_rows(fit_rows)
        return a[C.TEXT].tolist(), a, (lambda xs: list(xs)), len(a) - len(fit_rows)
    return f


def fit_pipes(texts, frame):
    pipes = {}
    for task, (Cv, cw) in PARAMS.items():
        p = bs.build_pipeline(FAM, Cv, cw, task)
        p.fit(np.asarray(texts, dtype=object), bs.targets(frame, task))
        pipes[task] = bs.strip_for_saving(p)
    return pipes


def scheme_oof(train: pd.DataFrame, splits, prep, log=print):
    sb = np.zeros(len(train)); Sm = np.zeros((len(train), len(C.LABELS)))
    info = []
    for k, (fm, tm) in enumerate(splits):
        t = time.perf_counter()
        fit_rows = train[fm]
        texts, frame, apply, extra = prep(fit_rows)
        pipes = fit_pipes(texts, frame)
        test_texts = apply(train.loc[tm, C.TEXT].tolist())
        sb[tm] = cl.raw_scores(pipes["binary"], test_texts, FAM)[0]
        Sm[tm] = cl.raw_scores(pipes["multilabel"], test_texts, FAM)[0]
        info.append({"split": k, "n_fit": int(fm.sum()), "n_test": int(tm.sum()), "extra": extra,
                     "seconds": round(time.perf_counter() - t, 1)})
        log(f"  split {k}: {info[-1]}")
    return sb, Sm, info


def build_candidate(name: str, train: pd.DataFrame, prep, normaliser_mode: str | None, log=print) -> dict:
    """OOF (group 5-fold, Phase 1 folds) -> Platt + thresholds -> full fit -> bundle."""
    t0 = time.perf_counter()
    folds = bs.cv_folds(train)
    splits = [(folds != k, folds == k) for k in range(5)]
    sb, Sm, info = scheme_oof(train.reset_index(drop=True), splits, prep, log)
    yb, Ym = train[C.BINARY].values, train[C.LABELS].values
    res = pp.assess_and_fit(sb, yb, Sm, Ym, folds, "platt", "log_odds")
    texts, frame, _, extra = prep(train)
    pipes = fit_pipes(texts, frame)
    out = C.MODELS / name
    out.mkdir(parents=True, exist_ok=True)
    for task, p in pipes.items():
        joblib.dump(p, out / f"{task}.joblib", compress=3)
    save_json(res["calibrator"], out / "calibration.json")
    save_json(res["thresholds"], out / "thresholds.json")
    cfg = {"arch": "classical", "family": FAM, "score_type": "log_odds", "labels": C.LABELS,
           "binary_target": C.BINARY, "text_input": C.TEXT, "split_fingerprint": C.SPLIT_FINGERPRINT,
           "model_version": f"modelA-{name}-p3", "params": {k: list(v) for k, v in PARAMS.items()},
           "fit_rows": int(len(train)), "fit_extra": extra, "seed": C.SEED,
           "calibration_data": "OOF scores, official training partition, 5 group-aware folds; fold-specific preprocessing"}
    if normaliser_mode:
        shutil.copy(C.DICTIONARIES / "dict_full_train.json", out / "dictionary.json")
        cfg["normaliser"] = {"mode": normaliser_mode, "dictionary_file": "dictionary.json",
                             "dictionary_sha256": sha256_file(out / "dictionary.json")}
        cfg["preprocessing"] = f"spelling normaliser {normaliser_mode} (training-only dictionary) then TF-IDF lowercasing"
    else:
        cfg["preprocessing"] = "TF-IDF lowercasing only; training augmented with one SYN-S2 variant per comment"
    save_json(cfg, out / "model_config.json")
    dev = res["development_estimates"]
    summary = {"name": name, "oof_info": info, "seconds": round(time.perf_counter() - t0, 1),
               "oof_crossfit_tuned_binary_macro_f1": dev["crossfit_tuned_binary_macro_f1"],
               "oof_crossfit_tuned_ml_macro_f1": dev["crossfit_tuned_ml_macro_f1"],
               "thresholds_policy": res["thresholds"]["multilabel_policy"]}
    from . import io
    io.save_scores(C.PREDICTIONS / f"oof__{name}.npz", train.pair_id, binary=sb, multilabel=Sm,
                   fold=folds.astype(np.int64))
    (C.METRICS / f"build__{name}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
