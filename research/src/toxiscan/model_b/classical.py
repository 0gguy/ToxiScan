"""Classical TF-IDF baselines for Model B (Bangla script, CPU).

Differences from Model A's baselines (which are imported read-only for the classifier factory and the
group-aware CV fold assignment):
* word features use ``unicode_prep.BANGLA_TOKEN_PATTERN`` (Model A's ``\\b\\w+\\b`` shreds Bangla words);
* text is preprocessed (P0/P1 + emoji variant) BEFORE vectorising; the spec is stored in every bundle;
* a grapheme-cluster n-gram diagnostic (B2g).
Vectorisers are fitted inside each fold on that fold's training part only.
"""
from __future__ import annotations

import json
import shutil
import time

import joblib
import numpy as np
import pandas as pd
import regex
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

from .. import baselines as bsA          # read-only reuse: make_classifier, cv_folds
from ..phase2 import postproc as pp      # read-only reuse: Platt + threshold cross-fitting
from ..phase2.calibration import logit
from ..utils import save_json
from . import mb_config as C
from . import unicode_prep as U

_GRAPHEME = regex.compile(r"\X")


def grapheme_ngrams(doc: str, n_min: int = 1, n_max: int = 4) -> list[str]:
    """Extended-grapheme-cluster n-grams (a conjunct like ক্ষ or an emoji ZWJ sequence is one unit)."""
    out = []
    for w in doc.lower().split():
        g = _GRAPHEME.findall(f" {w} ")
        for n in range(n_min, n_max + 1):
            out.extend("".join(g[i:i + n]) for i in range(len(g) - n + 1))
    return out


def word_vec(pattern: str = U.BANGLA_TOKEN_PATTERN):
    return TfidfVectorizer(analyzer="word", lowercase=True, token_pattern=pattern, ngram_range=(1, 2),
                           min_df=2, sublinear_tf=True, dtype=np.float32)


def charwb_vec():
    return TfidfVectorizer(analyzer="char_wb", lowercase=True, ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                           dtype=np.float32)


def char_vec():
    return TfidfVectorizer(analyzer="char", lowercase=True, ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                           dtype=np.float32)


def grapheme_vec():
    return TfidfVectorizer(analyzer=grapheme_ngrams, min_df=2, sublinear_tf=True, dtype=np.float32)


def union_vec():
    return FeatureUnion([("word", word_vec()), ("char_wb", charwb_vec())])


FAMILIES = {
    "B1": {"id": "modelB_word_lr", "vec": word_vec, "clf": "lr", "desc": "word 1-2 TF-IDF (Bangla-aware pattern) + LR"},
    "B2a": {"id": "modelB_charwb_lr", "vec": charwb_vec, "clf": "lr", "desc": "char_wb 2-5 TF-IDF + LR"},
    "B2b": {"id": "modelB_char_lr", "vec": char_vec, "clf": "lr", "desc": "char 2-5 TF-IDF + LR"},
    "B3": {"id": "modelB_union_lr", "vec": union_vec, "clf": "lr", "desc": "word 1-2 + char_wb 2-5 + LR"},
    "B4": {"id": "modelB_union_svm", "vec": union_vec, "clf": "svm", "desc": "word 1-2 + char_wb 2-5 + LinearSVC"},
}
DIAGNOSTIC_FAMILIES = {
    "B1def": {"id": "modelB_word_lr_defaultpattern", "vec": lambda: word_vec(U.DEFAULT_TOKEN_PATTERN), "clf": "lr",
              "desc": "DIAGNOSTIC: word 1-2 with Model A's default \\b\\w+\\b pattern"},
    "B2g": {"id": "modelB_grapheme_lr", "vec": grapheme_vec, "clf": "lr", "desc": "DIAGNOSTIC: grapheme 1-4 + LR"},
}
ALL_FAMILIES = {**FAMILIES, **DIAGNOSTIC_FAMILIES}
GRID = {"lr": [(c, w) for c in (1.0, 4.0, 16.0) for w in (None, "balanced")],
        "svm": [(c, w) for c in (0.1, 0.3, 1.0) for w in (None, "balanced")]}
B3_BINARY_EXTENSION = [(c, w) for c in (16.0, 32.0, 64.0) for w in (None, "balanced")]
VEC_KEY = {"B3": "union", "B4": "union"}


def targets(df, task):
    return df[C.BINARY].values if task == "binary" else df[C.LABELS].values


def macro_f1(task, y, pred):
    return f1_score(y, pred, average="macro", zero_division=0)


def texts_for(df: pd.DataFrame, prep: str, emoji: str) -> np.ndarray:
    return np.array(U.preprocess_many(df[C.TEXT].astype(str), prep, emoji), dtype=object)


# =============================================================================================
def run_cv(train: pd.DataFrame, fams: list[str], prep: str, emoji: str, grid: dict | None = None,
           tasks=("binary", "multilabel"), log=print, tag: str = "") -> pd.DataFrame:
    """grid: family -> list of (C, class_weight); default = GRID of the family's classifier."""
    folds = bsA.cv_folds(train)
    X_all = texts_for(train, prep, emoji)
    rows = []
    for k in range(5):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        cache = {}
        for fam in fams:
            spec = ALL_FAMILIES[fam]
            vkey = VEC_KEY.get(fam, fam)
            if vkey not in cache:
                t0 = time.perf_counter()
                v = spec["vec"]()
                cache[vkey] = (v.fit_transform(X_all[tr]), v.transform(X_all[va]), time.perf_counter() - t0)
            Xtr, Xva, vsec = cache[vkey]
            for task in tasks:
                y = targets(train, task)
                for (Cv, cw) in (grid or {}).get(fam, GRID[spec["clf"]]):
                    t0 = time.perf_counter()
                    clf = bsA.make_classifier(spec["clf"], Cv, cw, task).fit(Xtr, y[tr])
                    fs = time.perf_counter() - t0
                    rows.append({"tag": tag, "family": fam, "model_id": spec["id"], "prep": prep, "emoji": emoji,
                                 "task": task, "fold": k, "C": Cv, "class_weight": str(cw),
                                 "cv_macro_f1": macro_f1(task, y[va], clf.predict(Xva)),
                                 "fit_seconds": fs, "vectorise_seconds": vsec, "n_features": Xtr.shape[1]})
        log(f"CV {tag} {prep}+{emoji} fold {k} done")
    return pd.DataFrame(rows)


def summarise_cv(cv: pd.DataFrame) -> pd.DataFrame:
    s = (cv.groupby(["tag", "family", "model_id", "prep", "emoji", "task", "C", "class_weight"])
         .agg(cv_macro_f1_mean=("cv_macro_f1", "mean"), cv_macro_f1_std=("cv_macro_f1", "std"),
              mean_fit_seconds=("fit_seconds", "mean"), n_features=("n_features", "mean")).reset_index())
    s["selected"] = False
    for _, g in s.groupby(["tag", "family", "prep", "emoji", "task"]):
        s.loc[g.sort_values(["cv_macro_f1_mean", "C"], ascending=[False, True]).index[0], "selected"] = True
    return s


# =============================================================================================
def _score(clf, X, kind):
    if kind == "lr":
        p = clf.predict_proba(X)
        p = p[:, 1] if p.ndim == 2 and p.shape[1] == 2 else p
        return logit(p)
    return clf.decision_function(X)


def oof_scores(train: pd.DataFrame, specs: dict, prep: str, emoji: str, log=print) -> dict:
    """specs: name -> (family, task, C, class_weight). OOF log-odds (LR) or margins (SVM)."""
    folds = bsA.cv_folds(train)
    X_all = texts_for(train, prep, emoji)
    out = {n: None for n in specs}
    for k in range(5):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        cache = {}
        for name, (fam, task, Cv, cw) in specs.items():
            spec = ALL_FAMILIES[fam]
            vkey = VEC_KEY.get(fam, fam)
            if vkey not in cache:
                v = spec["vec"]()
                cache[vkey] = (v.fit_transform(X_all[tr]), v.transform(X_all[va]))
            Xtr, Xva = cache[vkey]
            y = targets(train, task)
            clf = bsA.make_classifier(spec["clf"], Cv, cw, task).fit(Xtr, y[tr])
            s = _score(clf, Xva, spec["clf"])
            if out[name] is None:
                out[name] = np.zeros((len(train),) + s.shape[1:])
            out[name][va] = s
        log(f"OOF fold {k} done")
    return {"folds": folds, "scores": out}


def build_pipeline(fam: str, Cv, cw, task) -> Pipeline:
    spec = ALL_FAMILIES[fam]
    return Pipeline([("tfidf", spec["vec"]()), ("clf", bsA.make_classifier(spec["clf"], Cv, cw, task))])


def strip(pipe: Pipeline) -> Pipeline:
    t = pipe.named_steps["tfidf"]
    for v in ([v for _, v in t.transformer_list] if isinstance(t, FeatureUnion) else [t]):
        if hasattr(v, "stop_words_"):
            delattr(v, "stop_words_")
    return pipe


def n_features(pipe: Pipeline) -> int:
    t = pipe.named_steps["tfidf"]
    return int(sum(len(v.vocabulary_) for _, v in t.transformer_list) if isinstance(t, FeatureUnion) else len(t.vocabulary_))


def fit_full(df: pd.DataFrame, fam, task, Cv, cw, prep, emoji):
    pipe = build_pipeline(fam, Cv, cw, task)
    t0 = time.perf_counter()
    pipe.fit(texts_for(df, prep, emoji), targets(df, task))
    return strip(pipe), time.perf_counter() - t0


def raw_scores(pipe: Pipeline, texts, fam: str) -> np.ndarray:
    kind = ALL_FAMILIES[fam]["clf"]
    return _score(pipe.named_steps["clf"], pipe.named_steps["tfidf"].transform(texts), kind)


def save_bundle(name: str, models: dict, res: dict, fam: str, prep: str, emoji: str, extra: dict) -> None:
    out = C.MODELS / name
    out.mkdir(parents=True, exist_ok=True)
    for task, m in models.items():
        joblib.dump(m, out / f"{task}.joblib", compress=3)
    save_json(res["calibrator"], out / "calibration.json")
    save_json(res["thresholds"], out / "thresholds.json")
    stype = "margin" if ALL_FAMILIES[fam]["clf"] == "svm" else "log_odds"
    save_json({"arch": "classical", "family": fam, "family_id": ALL_FAMILIES[fam]["id"],
               "description": ALL_FAMILIES[fam]["desc"], "score_type": stype, "labels": C.LABELS,
               "binary_target": C.BINARY, "binary_definition": "1 if any of the nine toxic labels is 1",
               "text_input": C.TEXT, "preprocessing": prep, "emoji": emoji,
               "token_pattern": U.BANGLA_TOKEN_PATTERN, "split_fingerprint": C.SPLIT_FINGERPRINT,
               "model_version": f"modelB-{name}", "seed": C.SEED, **extra}, out / "model_config.json")


def dummy_cv(train: pd.DataFrame) -> pd.DataFrame:
    folds = bsA.cv_folds(train)
    rows = []
    for strat in ("most_frequent", "stratified"):
        for task in ("binary", "multilabel"):
            y = targets(train, task)
            for k in range(5):
                tr, va = folds != k, folds == k
                d = DummyClassifier(strategy=strat, random_state=C.SEED)
                d = OneVsRestClassifier(d) if task == "multilabel" else d
                d.fit(np.zeros((tr.sum(), 1)), y[tr])
                rows.append({"family": "B0", "model_id": f"modelB_dummy_{strat}", "task": task, "fold": k,
                             "cv_macro_f1": macro_f1(task, y[va], d.predict(np.zeros((va.sum(), 1))))})
    return pd.DataFrame(rows)
