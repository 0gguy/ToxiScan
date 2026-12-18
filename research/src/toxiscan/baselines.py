"""Stage 8-9: classical baselines for Model A (Banglish text only).

Two tasks:
* binary: is_toxic (derived = any of the nine toxic labels)
* multi-label: the nine toxic labels (non-toxic comments have all nine = 0)

Protocol (designed to limit over-fitting to the validation set):
1. For every model family, a SMALL hyper-parameter grid (C x class_weight) is
   compared with 5-fold *group-aware* stratified cross-validation INSIDE the
   training partition. Vectorisers are re-fitted on each fold's training part.
2. The best configuration per family is re-fitted on the full training
   partition (vectoriser fitted on training text only).
3. Each selected model is evaluated ONCE on the validation partition.
The test partition is never loaded here.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from . import config
from . import evaluation as ev
from .splitting import group_iterative_stratification

TEXT = "text_banglish"  # Model A input: Banglish only


# --------------------------------------------------------------------------
# Model definitions
# --------------------------------------------------------------------------
def word_vectorizer():
    # token_pattern keeps 1-character tokens such as "e"/"o" (meaningful in Banglish).
    return TfidfVectorizer(analyzer="word", lowercase=True, token_pattern=r"(?u)\b\w+\b",
                           ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)


def charwb_vectorizer():
    return TfidfVectorizer(analyzer="char_wb", lowercase=True, ngram_range=(2, 5),
                           min_df=2, sublinear_tf=True, dtype=np.float32)


def char_vectorizer():
    return TfidfVectorizer(analyzer="char", lowercase=True, ngram_range=(2, 5),
                           min_df=2, sublinear_tf=True, dtype=np.float32)


def word_charwb_union():
    return FeatureUnion([("word", word_vectorizer()), ("char_wb", charwb_vectorizer())])


FAMILIES = {
    "B1_word_LR": {"vectorizer": word_vectorizer, "clf": "lr",
                   "description": "Word 1-2-gram TF-IDF + Logistic Regression"},
    "B2a_charwb_LR": {"vectorizer": charwb_vectorizer, "clf": "lr",
                      "description": "char_wb 2-5-gram TF-IDF + Logistic Regression"},
    "B2b_char_LR": {"vectorizer": char_vectorizer, "clf": "lr",
                    "description": "char 2-5-gram TF-IDF (crosses word boundaries) + Logistic Regression"},
    "B3_word+charwb_LR": {"vectorizer": word_charwb_union, "clf": "lr",
                          "description": "Word 1-2 + char_wb 2-5 TF-IDF + Logistic Regression"},
    "B4_word+charwb_SVM": {"vectorizer": word_charwb_union, "clf": "svm",
                           "description": "Word 1-2 + char_wb 2-5 TF-IDF + LinearSVC (scores are margins, not probabilities)"},
}
GRID = {
    "lr": [{"C": c, "class_weight": w} for c in (1.0, 4.0, 16.0) for w in (None, "balanced")],
    "svm": [{"C": c, "class_weight": w} for c in (0.1, 0.3, 1.0) for w in (None, "balanced")],
}


def make_classifier(kind: str, C: float, class_weight, task: str):
    if kind == "lr":
        base = LogisticRegression(solver="liblinear", C=C, class_weight=class_weight,
                                  max_iter=5000, random_state=config.SEED)
    else:
        base = LinearSVC(C=C, class_weight=class_weight, max_iter=10000, random_state=config.SEED)
    return OneVsRestClassifier(base) if task == "multilabel" else base


def scores_of(model, X) -> np.ndarray:
    """Probability of the positive class for LR; signed margin for SVM."""
    if hasattr(model, "predict_proba") and not _is_svm(model):
        s = model.predict_proba(X)
        return s[:, 1] if s.ndim == 2 and s.shape[1] == 2 and not _is_multilabel(model) else s
    return model.decision_function(X)


def _final_estimator(model):
    return model.steps[-1][1] if isinstance(model, Pipeline) else model


def _is_svm(model) -> bool:
    est = _final_estimator(model)
    est = est.estimator if isinstance(est, OneVsRestClassifier) else est
    return isinstance(est, LinearSVC)


def _is_multilabel(model) -> bool:
    return isinstance(_final_estimator(model), OneVsRestClassifier)


def targets(df: pd.DataFrame, task: str) -> np.ndarray:
    return df[config.BINARY_TARGET].values if task == "binary" else df[config.TOXIC_LABELS].values


def primary_metric(task: str, y, pred) -> float:
    return ev.macro_f1_bin(y, pred) if task == "binary" else ev.macro_f1_ml(y, pred)


# --------------------------------------------------------------------------
# Cross-validation inside the training partition
# --------------------------------------------------------------------------
def cv_folds(train: pd.DataFrame, n_folds: int = config.CV_FOLDS) -> np.ndarray:
    cols = config.TOXIC_LABELS + [config.NON_TOXIC_COL, config.BINARY_TARGET]
    ratios = {f"fold{k}": 1 / n_folds for k in range(n_folds)}
    assign = group_iterative_stratification(train, "group_id", cols, ratios, config.SEED)
    return train["group_id"].map(assign).str.replace("fold", "").astype(int).values


def run_cv(train: pd.DataFrame, log=print) -> pd.DataFrame:
    folds = cv_folds(train)
    texts = train[TEXT].values
    rows = []
    for fam, spec in FAMILIES.items():
        for k in range(config.CV_FOLDS):
            tr_idx, va_idx = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            vec = spec["vectorizer"]()
            t0 = time.perf_counter()
            Xtr = vec.fit_transform(texts[tr_idx])
            Xva = vec.transform(texts[va_idx])
            vec_time = time.perf_counter() - t0
            for params in GRID[spec["clf"]]:
                for task in ("binary", "multilabel"):
                    y = targets(train, task)
                    clf = make_classifier(spec["clf"], params["C"], params["class_weight"], task)
                    t0 = time.perf_counter()
                    clf.fit(Xtr, y[tr_idx])
                    fit_time = time.perf_counter() - t0
                    pred = clf.predict(Xva)
                    rows.append({"family": fam, "task": task, "fold": k, "C": params["C"],
                                 "class_weight": str(params["class_weight"]),
                                 "cv_macro_f1": primary_metric(task, y[va_idx], pred),
                                 "fit_seconds": fit_time, "vectorise_seconds": vec_time,
                                 "n_features": Xtr.shape[1]})
        log(f"CV finished for {fam}")
    return pd.DataFrame(rows)


def summarise_cv(cv: pd.DataFrame) -> pd.DataFrame:
    s = (cv.groupby(["family", "task", "C", "class_weight"])
         .agg(cv_macro_f1_mean=("cv_macro_f1", "mean"), cv_macro_f1_std=("cv_macro_f1", "std"),
              mean_fit_seconds=("fit_seconds", "mean"), n_features=("n_features", "mean"))
         .reset_index())
    s["selected"] = False
    for (fam, task), grp in s.groupby(["family", "task"]):
        # Highest mean CV macro-F1; ties -> smaller C (simpler model).
        best = grp.sort_values(["cv_macro_f1_mean", "C"], ascending=[False, True]).index[0]
        s.loc[best, "selected"] = True
    return s


# --------------------------------------------------------------------------
# Final fit on training partition + validation evaluation
# --------------------------------------------------------------------------
def build_pipeline(fam: str, C: float, class_weight, task: str) -> Pipeline:
    spec = FAMILIES[fam]
    return Pipeline([("tfidf", spec["vectorizer"]()),
                     ("clf", make_classifier(spec["clf"], C, class_weight, task))])


def build_dummy(task: str, strategy: str):
    d = DummyClassifier(strategy=strategy, random_state=config.SEED)
    return Pipeline([("clf", OneVsRestClassifier(d) if task == "multilabel" else d)])


def strip_for_saving(pipe: Pipeline) -> Pipeline:
    """Remove ``stop_words_`` (terms pruned by min_df). sklearn documents this attribute
    as safe to delete before pickling; it only exists for introspection and is large."""
    steps = []
    if "tfidf" in pipe.named_steps:
        t = pipe.named_steps["tfidf"]
        steps = [v for _, v in t.transformer_list] if isinstance(t, FeatureUnion) else [t]
    for v in steps:
        if hasattr(v, "stop_words_"):
            delattr(v, "stop_words_")
    return pipe


def fit_and_evaluate(name: str, pipe: Pipeline, task: str, train: pd.DataFrame, val: pd.DataFrame):
    Xtr, Xva = train[TEXT].values, val[TEXT].values
    ytr, yva = targets(train, task), targets(val, task)
    t0 = time.perf_counter()
    pipe.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    out = {"name": name, "task": task, "model": pipe, "fit_seconds": fit_s}
    for split_name, X, y in [("training", Xtr, ytr), ("validation", Xva, yva)]:
        t0 = time.perf_counter()
        pred = pipe.predict(X)
        is_dummy = "tfidf" not in pipe.named_steps
        score = None
        if is_dummy:
            s = pipe.predict_proba(X)
            score = s[:, 1] if task == "binary" else s
        else:
            score = scores_of(pipe, X)
        infer_s = time.perf_counter() - t0
        if task == "binary":
            m = ev.binary_metrics(y, pred, score)
            per = None
        else:
            m, per = ev.multilabel_metrics(y, pred, score, config.TOXIC_LABELS)
        out[split_name] = {"metrics": m, "per_label": per, "pred": pred, "score": score,
                           "inference_seconds": infer_s, "n": len(y)}
    if "tfidf" in pipe.named_steps:
        t = pipe.named_steps["tfidf"]
        out["n_features"] = (sum(len(v.vocabulary_) for _, v in t.transformer_list)
                             if isinstance(t, FeatureUnion) else len(t.vocabulary_))
    else:
        out["n_features"] = 0
    out["score_type"] = ("probability" if ("tfidf" not in pipe.named_steps or not _is_svm(pipe))
                         else "decision_function_margin")
    return out


def top_coefficients(pipe: Pipeline, n: int = 20, label_index: int | None = None) -> pd.DataFrame:
    t = pipe.named_steps["tfidf"]
    names = np.asarray(t.get_feature_names_out())
    clf = pipe.named_steps["clf"]
    if isinstance(clf, OneVsRestClassifier):
        coef = clf.estimators_[label_index].coef_.ravel()
    else:
        coef = clf.coef_.ravel()
    coef = coef.toarray().ravel() if sparse.issparse(coef) else coef
    order = np.argsort(coef)
    neg, pos = order[:n], order[::-1][:n]
    return pd.concat([
        pd.DataFrame({"direction": "toxic (+)", "feature": names[pos], "coefficient": coef[pos]}),
        pd.DataFrame({"direction": "non-toxic (-)", "feature": names[neg], "coefficient": coef[neg]}),
    ], ignore_index=True)
