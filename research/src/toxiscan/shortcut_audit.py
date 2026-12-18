"""Stage 7: dataset shortcut and bias audit (development partitions only).

Question: can the labels be predicted from superficial patterns that are not
the toxic meaning itself (length, punctuation, emoji, a few function words)?
Every model is fitted on the TRAINING partition and evaluated on VALIDATION.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config
from . import evaluation as ev
from . import features as ft

FEATURE_SETS = {
    "B_length_only": ft.LENGTH_FEATURES,
    "C_style_only": ft.STYLE_FEATURES,
    "D1_style+english_marker": ft.STYLE_FEATURES + ft.ENGLISH_PROXY,
    "D2_style+pronouns": ft.STYLE_FEATURES + ft.PRONOUN_PROXIES,
    "D3_style+english+pronouns": ft.STYLE_FEATURES + ft.ENGLISH_PROXY + ft.PRONOUN_PROXIES,
    "D4_lexical_proxies_only": ft.ENGLISH_PROXY + ft.PRONOUN_PROXIES,
}
FEATURE_KIND = {
    "B_length_only": "structural",
    "C_style_only": "structural",
    "D1_style+english_marker": "structural + lexical proxy",
    "D2_style+pronouns": "structural + lexical proxy",
    "D3_style+english+pronouns": "structural + lexical proxy",
    "D4_lexical_proxies_only": "lexical proxy",
}


def _lr_pipeline(class_weight=None) -> Pipeline:
    return make_pipeline(FunctionTransformer(ft.log_length_transform),
                         StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight=class_weight,
                                            random_state=config.SEED))


def run_binary_audit(train: pd.DataFrame, val: pd.DataFrame):
    """Returns (results table, coefficient table, fitted models)."""
    Ftr = ft.style_features(train["text_banglish"])
    Fva = ft.style_features(val["text_banglish"])
    ytr, yva = train[config.BINARY_TARGET].values, val[config.BINARY_TARGET].values
    rows, coefs, models = [], [], {}

    def record(name, kind, model, cols, model_type):
        model.fit(Ftr[cols], ytr)
        models[name] = model
        for split_name, F, y in [("training", Ftr, ytr), ("validation", Fva, yva)]:
            score = model.predict_proba(F[cols])[:, 1]
            pred = model.predict(F[cols])
            m = ev.binary_metrics(y, pred, score)
            rows.append({"experiment": name, "model": model_type, "feature_kind": kind,
                         "features": ", ".join(cols), "evaluated_on": split_name, **m})

    record("A_dummy_most_frequent", "none", DummyClassifier(strategy="most_frequent"),
           ft.LENGTH_FEATURES, "DummyClassifier")
    for name, cols in FEATURE_SETS.items():
        record(name + "_LR", FEATURE_KIND[name], _lr_pipeline(), cols, "LogisticRegression")
        lr = models[name + "_LR"][-1]
        for c, w in zip(cols, lr.coef_[0]):
            coefs.append({"experiment": name + "_LR", "feature": c,
                          "standardised_coefficient": float(w),
                          "odds_ratio_per_1sd": float(np.exp(w))})
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=config.SEED)
    record("C_style_only_Tree(depth3)", "structural", tree, ft.STYLE_FEATURES, "DecisionTree")
    for c, imp in zip(ft.STYLE_FEATURES, tree.feature_importances_):
        coefs.append({"experiment": "C_style_only_Tree(depth3)", "feature": c,
                      "tree_importance": float(imp)})
    return pd.DataFrame(rows), pd.DataFrame(coefs), models


def run_multilabel_audit(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Per-label validation ROC-AUC / F1 of style-only and style+lexical-proxy models.

    class_weight='balanced' is used so that rare labels receive positive
    predictions at all; ROC-AUC is threshold-free and is the main quantity here.
    """
    Ftr = ft.style_features(train["text_banglish"])
    Fva = ft.style_features(val["text_banglish"])
    Ytr, Yva = train[config.TOXIC_LABELS].values, val[config.TOXIC_LABELS].values
    rows = []
    for name in ["C_style_only", "D3_style+english+pronouns"]:
        cols = FEATURE_SETS[name]
        model = make_pipeline(FunctionTransformer(ft.log_length_transform), StandardScaler(),
                              OneVsRestClassifier(LogisticRegression(max_iter=2000, class_weight="balanced",
                                                                     random_state=config.SEED)))
        model.fit(Ftr[cols], Ytr)
        S = model.predict_proba(Fva[cols])
        P = model.predict(Fva[cols])
        summary, per = ev.multilabel_metrics(Yva, P, S, config.TOXIC_LABELS)
        per.insert(0, "experiment", name + "_OvR_LR_balanced")
        per["macro_f1_all_labels"] = summary["macro_f1"]
        rows.append(per)
    # Reference: label-frequency (stratified) dummy
    dummy = OneVsRestClassifier(DummyClassifier(strategy="stratified", random_state=config.SEED))
    dummy.fit(Ftr[ft.LENGTH_FEATURES], Ytr)
    P = dummy.predict(Fva[ft.LENGTH_FEATURES])
    summary, per = ev.multilabel_metrics(Yva, P, None, config.TOXIC_LABELS)
    per.insert(0, "experiment", "dummy_stratified")
    per["macro_f1_all_labels"] = summary["macro_f1"]
    rows.append(per)
    out = pd.concat(rows, ignore_index=True)
    out.insert(1, "evaluated_on", "validation")
    return out


def row_order_diagnostic(dev: pd.DataFrame, block_size: int = 500):
    """Does the original row order (a proxy for collection batch / source) carry label information?

    Descriptive table per block of original rows (development partitions only),
    plus a depth-limited tree trained on ``source_row`` alone (train -> validation).
    Row position is NOT a legitimate model feature; this is a data-provenance check.
    """
    d = dev.copy()
    F = ft.style_features(d["text_banglish"])
    d = pd.concat([d, F[["char_count", "has_emoji", "has_exclamation", "has_english_marker"]]], axis=1)
    d["row_block"] = (d["source_row"] // block_size) * block_size
    blocks = d.groupby("row_block").agg(
        n=("pair_id", "size"), toxic_rate=(config.BINARY_TARGET, "mean"),
        mean_chars=("char_count", "mean"), emoji_rate=("has_emoji", "mean"),
        exclamation_rate=("has_exclamation", "mean"), english_marker_rate=("has_english_marker", "mean"),
        **{f"{lab}_rate": (lab, "mean") for lab in config.TOXIC_LABELS}).reset_index()
    tr, va = d[d["partition"] == "train"], d[d["partition"] == "validation"]
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=50, random_state=config.SEED)
    tree.fit(tr[["source_row"]], tr[config.BINARY_TARGET])
    m = ev.binary_metrics(va[config.BINARY_TARGET], tree.predict(va[["source_row"]]),
                          tree.predict_proba(va[["source_row"]])[:, 1])
    return blocks, {"experiment": "S_row_position_only_Tree(depth4)", "evaluated_on": "validation", **m}
