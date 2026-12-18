"""Classical reference optimisation (Model A, Banglish text only).

1. Extended C grid for the binary B3 model (Phase 1 selected the grid maximum C = 16):
   C in {16, 32, 64} x class_weight in {None, balanced}, same 5-fold group-aware CV inside train.
2. Out-of-fold (OOF) scores on the whole official training partition for B2a, B3(-o) and B4.
   Each fold's vectoriser and classifier see only that fold's training part, so every OOF score is
   produced by a model that never saw the comment.
3. Platt calibration and thresholds are fitted on these OOF scores (never on validation).
4. A "matched" B3 is also fitted on the neural FIT subset and calibrated/thresholded on DEV_CAL,
   exactly like the neural models, so the classical-vs-neural comparison uses identical data.
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .. import baselines as bs
from .. import config
from . import p2config as C
from .calibration import logit

EXT_GRID_BINARY_B3 = [{"C": c, "class_weight": w} for c in (16.0, 32.0, 64.0) for w in (None, "balanced")]

# Phase 1 selected configurations (artifacts/metrics/cv_summary.csv, selected == True).
PHASE1_SELECTED = {
    ("B2a_charwb_LR", "binary"): (16.0, "balanced"), ("B2a_charwb_LR", "multilabel"): (4.0, "balanced"),
    ("B3_word+charwb_LR", "binary"): (16.0, None), ("B3_word+charwb_LR", "multilabel"): (4.0, "balanced"),
    ("B4_word+charwb_SVM", "binary"): (0.3, "balanced"), ("B4_word+charwb_SVM", "multilabel"): (0.3, "balanced"),
}


def extended_cv_b3_binary(train: pd.DataFrame, log=print) -> pd.DataFrame:
    folds = bs.cv_folds(train)
    texts, y = train[C.TEXT].values, train[C.BINARY].values
    rows = []
    for k in range(config.CV_FOLDS):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        vec = bs.word_charwb_union()
        Xtr, Xva = vec.fit_transform(texts[tr]), vec.transform(texts[va])
        for p in EXT_GRID_BINARY_B3:
            clf = bs.make_classifier("lr", p["C"], p["class_weight"], "binary").fit(Xtr, y[tr])
            rows.append({"family": "B3_word+charwb_LR", "task": "binary", "fold": k, "C": p["C"],
                         "class_weight": str(p["class_weight"]),
                         "cv_macro_f1": f1_score(y[va], clf.predict(Xva), average="macro")})
        log(f"extended CV fold {k} done")
    cv = pd.DataFrame(rows)
    s = (cv.groupby(["C", "class_weight"]).cv_macro_f1.agg(["mean", "std"]).reset_index()
         .rename(columns={"mean": "cv_macro_f1_mean", "std": "cv_macro_f1_std"}))
    s["selected"] = False
    s.loc[s.sort_values(["cv_macro_f1_mean", "C"], ascending=[False, True]).index[0], "selected"] = True
    return cv, s


def _score(clf, X, kind):
    """LR -> log-odds (logit of probability); SVM -> signed margin. Both are monotone scores."""
    if kind == "lr":
        p = clf.predict_proba(X)
        p = p[:, 1] if p.ndim == 2 and p.shape[1] == 2 else p
        return logit(p), p
    m = clf.decision_function(X)
    return m, None


def model_specs(b3_binary: tuple) -> dict:
    """name -> (family, task, C, class_weight)."""
    return {
        "B2a__binary": ("B2a_charwb_LR", "binary", *PHASE1_SELECTED[("B2a_charwb_LR", "binary")]),
        "B2a__multilabel": ("B2a_charwb_LR", "multilabel", *PHASE1_SELECTED[("B2a_charwb_LR", "multilabel")]),
        "B3o__binary": ("B3_word+charwb_LR", "binary", *b3_binary),
        "B3__multilabel": ("B3_word+charwb_LR", "multilabel", *PHASE1_SELECTED[("B3_word+charwb_LR", "multilabel")]),
        "B4__binary": ("B4_word+charwb_SVM", "binary", *PHASE1_SELECTED[("B4_word+charwb_SVM", "binary")]),
        "B4__multilabel": ("B4_word+charwb_SVM", "multilabel", *PHASE1_SELECTED[("B4_word+charwb_SVM", "multilabel")]),
    }


def oof_scores(train: pd.DataFrame, specs: dict, log=print) -> dict:
    """OOF log-odds / margins for every spec over the official training partition."""
    folds = bs.cv_folds(train)
    texts = train[C.TEXT].values
    out = {n: None for n in specs}
    vec_for = {"B2a_charwb_LR": bs.charwb_vectorizer, "B3_word+charwb_LR": bs.word_charwb_union,
               "B4_word+charwb_SVM": bs.word_charwb_union}
    for k in range(config.CV_FOLDS):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        cache = {}
        for name, (fam, task, Cval, cw) in specs.items():
            vkey = "union" if vec_for[fam] is bs.word_charwb_union else "charwb"
            if vkey not in cache:
                v = vec_for[fam]()
                cache[vkey] = (v.fit_transform(texts[tr]), v.transform(texts[va]))
            Xtr, Xva = cache[vkey]
            y = bs.targets(train, task)
            kind = bs.FAMILIES[fam]["clf"]
            clf = bs.make_classifier(kind, Cval, cw, task).fit(Xtr, y[tr])
            s, _ = _score(clf, Xva, kind)
            if out[name] is None:
                out[name] = np.zeros((len(train),) + s.shape[1:], dtype=np.float64)
            out[name][va] = s
        log(f"OOF fold {k} done")
    return {"folds": folds, "scores": out}


def fit_full(train: pd.DataFrame, fam: str, task: str, Cval: float, cw):
    pipe = bs.build_pipeline(fam, Cval, cw, task)
    t0 = time.perf_counter()
    pipe.fit(train[C.TEXT].values, bs.targets(train, task))
    return bs.strip_for_saving(pipe), time.perf_counter() - t0


def load_phase1_model(fam: str, task: str):
    return joblib.load(config.MODELS_DIR / f"modelA__{task}__{fam}.joblib")


def raw_scores(pipe, texts, fam):
    kind = bs.FAMILIES[fam]["clf"]
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    s, p = _score(clf, vec.transform(texts), kind)
    return s, p
