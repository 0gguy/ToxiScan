"""Phase 1 pipeline: each stage is a function, called in order by the notebook
(``Banglish_Phase1.ipynb``) or by ``scripts/run_phase1.py``.

The TEST partition is never loaded into any modelling frame; see
``load_development_data``.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from importlib import metadata

import joblib
import numpy as np
import pandas as pd

from . import baselines as bs
from . import config
from . import data_prep as dp
from . import eda_verify
from . import evaluation as ev
from . import figures as fg
from . import shortcut_audit as sa
from . import splitting as sp
from . import utils

log = utils.get_logger()
CSV_ENC = "utf-8-sig"  # BOM so that Excel displays Bangla text correctly


def _csv(df: pd.DataFrame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding=CSV_ENC)
    return path


# ---------------------------------------------------------------------------
def stage_start() -> pd.DataFrame:
    utils.ensure_dirs()
    integrity = utils.verify_original_files()
    _csv(integrity, config.LOGS_DIR / "integrity_start.csv")
    log.info("Original file integrity at start: %s", integrity["unchanged"].all())
    if not integrity["unchanged"].all():
        raise RuntimeError("An original input file differs from its audited SHA-256 hash.")
    return integrity


def stage_environment() -> dict:
    pkgs = ["pandas", "numpy", "scipy", "scikit-learn", "joblib", "openpyxl", "regex", "matplotlib",
            "seaborn", "plotly", "nbformat", "nbconvert", "ipykernel", "jupyter", "tqdm", "pytest"]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    env = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
           "packages": versions, "seed": config.SEED}
    utils.save_json(env, config.LOGS_DIR / "environment.json")
    return env


def stage_eda_verification(bl, bn) -> pd.DataFrame:
    t = eda_verify.recompute(bl, bn)
    _csv(t, config.METRICS_DIR / "eda_verification.csv")
    log.info("EDA findings reproduced: %d/%d", int(t["match"].sum()), len(t))
    return t


def stage_prepare(bl, bn) -> dict:
    raw_checks = dp.verify_raw(bl, bn)
    pairs = dp.apply_exclusions(dp.add_quality_flags(dp.build_pairs(bl, bn)))
    summary = dp.exclusion_summary(pairs)
    flag_cols = [c for c in pairs.columns if c.startswith("flag_")]
    log_cols = ["pair_id", "source_row", "excel_row", "retained", "exclusion_reasons",
                "exact_dup_group", "exact_dup_group_size", "label_vector", "word_count_diff",
                "conflict_via_banglish_key", "conflict_via_bangla_key"] + flag_cols
    _csv(pairs[log_cols], config.DATA_DIR / "cleaning_log.csv")
    excluded = pairs[~pairs["retained"]][["pair_id", "excel_row", "exclusion_reasons", "exact_dup_group",
                                          "label_vector", "text_banglish", "text_bangla"]]
    _csv(excluded, config.DATA_DIR / "excluded_pairs.csv")
    _csv(summary, config.DATA_DIR / "exclusion_summary.csv")
    _csv(raw_checks, config.LOGS_DIR / "raw_data_checks.csv")
    log.info("Pairs retained: %d, excluded: %d", int(pairs["retained"].sum()), int((~pairs["retained"]).sum()))
    return {"pairs": pairs, "summary": summary, "raw_checks": raw_checks, "excluded": excluded}


def stage_split(pairs: pd.DataFrame) -> dict:
    retained, edges, group_stats = dp.assign_leakage_groups(pairs)
    part1 = sp.make_split(retained)
    part2 = sp.make_split(retained)  # determinism check: identical inputs -> identical output
    deterministic = bool((part1.values == part2.values).all())
    retained["partition"] = part1.values
    manifest = sp.build_manifest(pairs, retained, part1)
    fp = sp.manifest_fingerprint(manifest)
    checks = sp.leakage_checks(manifest, pairs, edges)
    checks = pd.concat([checks, pd.DataFrame([{
        "check": "Split is deterministic (two runs, same seed)", "passed": deterministic,
        "detail": f"manifest fingerprint {fp[:16]}..."}])], ignore_index=True)
    dist = sp.distribution_table(retained)
    rand = retained["group_id"].map(sp.random_group_split(retained, "group_id", config.SPLIT_RATIOS, config.SEED))
    strat_err = {"group_iterative_stratification_mean_abs_pp": sp.stratification_error(retained, "partition"),
                 "random_group_split_mean_abs_pp": sp.stratification_error(retained.assign(r=rand), "r")}

    # Near-duplicate label agreement (diagnostic of annotation consistency)
    acc = edges[edges["accepted"]].copy()
    lv = pairs.set_index("pair_id")["label_vector"]
    acc["labels_equal"] = acc["pair_a"].map(lv).values == acc["pair_b"].map(lv).values
    group_stats["near_dup_links_with_different_labels"] = int((~acc["labels_equal"]).sum())

    # Clean paired dataset (retained pairs only, original raw text preserved)
    clean_cols = (["pair_id", "source_row", "excel_row", "group_id", "group_size", "partition",
                   "text_banglish", "text_bangla", config.BINARY_TARGET] + config.ALL_LABEL_COLS +
                  ["flag_alignment_suspect", "flag_banglish_has_bengali_chars", "flag_bangla_has_latin_chars"])
    clean = retained[clean_cols].sort_values("source_row")
    _csv(clean, config.DATA_DIR / "paired_dataset_clean.csv")
    _csv(manifest, config.SPLITS_DIR / "split_manifest.csv")
    _csv(edges.drop(columns=["key_a", "key_b"]).assign(
        text_a=edges["key_a"], text_b=edges["key_b"]), config.SPLITS_DIR / "near_duplicate_candidates.csv")
    _csv(checks, config.SPLITS_DIR / "leakage_checks.csv")
    _csv(dist, config.SPLITS_DIR / "partition_label_distribution.csv")
    meta = {
        "seed": config.SEED, "ratios": config.SPLIT_RATIOS,
        "algorithm": "group-aware iterative multi-label stratification (custom; Sechidis et al. 2011 adapted to groups)",
        "stratification_columns": sp.STRAT_COLUMNS,
        "grouping": "union-find over: basic-normalised text (both scripts), punctuation/emoji-stripped text "
                    "(both scripts), accepted near-duplicate links (both scripts)",
        "near_dup_params": {"cosine_candidate": config.NEAR_DUP_COSINE_CANDIDATE,
                            "seq_ratio_long": config.NEAR_DUP_SEQ_RATIO, "min_chars_long": config.NEAR_DUP_MIN_CHARS,
                            "seq_ratio_short": config.NEAR_DUP_SHORT_SEQ_RATIO,
                            "min_chars_short": config.NEAR_DUP_SHORT_MIN_CHARS},
        "group_stats": group_stats, "stratification_error": strat_err,
        "manifest_sha256_of_pair_group_partition": fp,
        "manifest_file_sha256": utils.sha256_file(config.SPLITS_DIR / "split_manifest.csv"),
        "partition_sizes": manifest["partition"].value_counts().to_dict(),
        "all_checks_passed": bool(checks["passed"].all()),
        "usage": "Models A, B and C must all use this manifest. Model A uses text_banglish only.",
    }
    utils.save_json(meta, config.SPLITS_DIR / "split_metadata.json")
    utils.save_json({"toxic_labels_in_order": config.TOXIC_LABELS, "non_toxic_column": config.NON_TOXIC_COL,
                     "binary_target": config.BINARY_TARGET,
                     "binary_definition": "is_toxic = 1 if any of the nine toxic labels is 1, else 0 "
                                          "(equals 1 - Non-Toxic for every retained pair)",
                     "multilabel_definition": "nine independent binary targets; non-toxic comments have all nine = 0"},
                    config.DATA_DIR / "label_definitions.json")
    log.info("Split: %s | checks passed: %s", meta["partition_sizes"], meta["all_checks_passed"])
    if not checks["passed"].all():
        raise RuntimeError("Leakage checks failed - see artifacts/splits/leakage_checks.csv")
    return {"retained": retained, "manifest": manifest, "edges": edges, "checks": checks,
            "distribution": dist, "meta": meta}


def load_development_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and validation pairs ONLY. Test rows are filtered out before anything else."""
    clean = pd.read_csv(config.DATA_DIR / "paired_dataset_clean.csv", encoding=CSV_ENC,
                        keep_default_na=False, dtype={"text_banglish": str, "text_bangla": str})
    dev = clean[clean["partition"].isin(["train", "validation"])].reset_index(drop=True)
    assert "test" not in set(dev["partition"]), "test rows leaked into development data"
    train = dev[dev["partition"] == "train"].reset_index(drop=True)
    val = dev[dev["partition"] == "validation"].reset_index(drop=True)
    return train, val


def stage_shortcut_audit(train, val) -> dict:
    res, coefs, models = sa.run_binary_audit(train, val)
    ml = sa.run_multilabel_audit(train, val)
    blocks, row_diag = sa.row_order_diagnostic(pd.concat([train, val], ignore_index=True))
    rd = pd.DataFrame([{"model": "DecisionTree", "feature_kind": "provenance (row order)",
                        "features": "source_row", **row_diag}])
    res_all = pd.concat([res, rd], ignore_index=True)
    _csv(res_all, config.METRICS_DIR / "shortcut_binary_results.csv")
    _csv(coefs, config.METRICS_DIR / "shortcut_coefficients.csv")
    _csv(ml, config.METRICS_DIR / "shortcut_multilabel_per_label.csv")
    _csv(blocks, config.METRICS_DIR / "row_order_blocks.csv")
    fg.shortcut_comparison(res_all)
    fg.coefficient_bars(coefs[coefs["experiment"] == "D3_style+english+pronouns_LR"],
                        "Shortcut model D3: standardised LR coefficients", "shortcut_coefficients_D3.png")
    fg.row_order_plot(blocks)
    log.info("Shortcut audit complete")
    return {"binary": res_all, "coefficients": coefs, "multilabel": ml, "blocks": blocks, "models": models}


def provenance_regions(train: pd.DataFrame, df: pd.DataFrame, block_size: int = 500) -> pd.Series:
    """Label each row 'homogeneous' or 'mixed' using the TRAINING toxic rate of its 500-row block.

    homogeneous: training toxic rate <= 10% or >= 90% in that block; mixed: otherwise.
    """
    rate = train.groupby(train["source_row"] // block_size)[config.BINARY_TARGET].mean()
    block_rate = (df["source_row"] // block_size).map(rate)
    return np.where((block_rate <= 0.10) | (block_rate >= 0.90), "homogeneous_block", "mixed_block")


def stage_provenance_subgroups(train, val, shortcut: dict, base: dict) -> pd.DataFrame:
    """Validation performance separately for label-homogeneous vs mixed collection blocks."""
    from . import features as ft
    region = provenance_regions(train, val)
    Fva = ft.style_features(val["text_banglish"])
    rows = []
    for reg in ["homogeneous_block", "mixed_block"]:
        idx = np.flatnonzero(region == reg)
        yb = bs.targets(val, "binary")[idx]
        ym = bs.targets(val, "multilabel")[idx]
        for (name, task), r in base["results"].items():
            if name.startswith("B0"):
                continue
            pred = np.asarray(r["validation"]["pred"])[idx]
            score = np.asarray(r["validation"]["score"])[idx]
            if task == "binary":
                m = ev.binary_metrics(yb, pred, score)
                rows.append({"region": reg, "n": len(idx), "toxic_rate": yb.mean(), "model": name, "task": task,
                             "macro_f1": m["macro_f1"], "balanced_accuracy": m["balanced_accuracy"],
                             "roc_auc": m["roc_auc"]})
            else:
                m, _ = ev.multilabel_metrics(ym, pred, score, config.TOXIC_LABELS)
                rows.append({"region": reg, "n": len(idx), "toxic_rate": yb.mean(), "model": name, "task": task,
                             "macro_f1": m["macro_f1"], "balanced_accuracy": np.nan,
                             "roc_auc": m["macro_roc_auc"]})
        for name in ["C_style_only_LR", "D3_style+english+pronouns_LR"]:
            mdl = shortcut["models"][name]
            cols = list(mdl.feature_names_in_)
            m = ev.binary_metrics(yb, mdl.predict(Fva.iloc[idx][cols]), mdl.predict_proba(Fva.iloc[idx][cols])[:, 1])
            rows.append({"region": reg, "n": len(idx), "toxic_rate": yb.mean(), "model": "shortcut_" + name,
                         "task": "binary", "macro_f1": m["macro_f1"], "balanced_accuracy": m["balanced_accuracy"],
                         "roc_auc": m["roc_auc"]})
    out = pd.DataFrame(rows)
    _csv(out, config.METRICS_DIR / "validation_by_provenance_region.csv")
    return out


def stage_baselines(train, val) -> dict:
    assert set(train["partition"]) == {"train"} and set(val["partition"]) == {"validation"}
    t0 = time.perf_counter()
    cv = bs.run_cv(train, log=log.info)
    cv_time = time.perf_counter() - t0
    cv_sum = bs.summarise_cv(cv)
    _csv(cv, config.METRICS_DIR / "cv_fold_results.csv")
    _csv(cv_sum, config.METRICS_DIR / "cv_summary.csv")

    experiments = []
    results = {}
    # B0 dummies
    for task in ("binary", "multilabel"):
        for strat in ("most_frequent", "stratified"):
            name = f"B0_dummy_{strat}"
            results[(name, task)] = bs.fit_and_evaluate(name, bs.build_dummy(task, strat), task, train, val)
            experiments.append({"name": name, "task": task, "params": {"strategy": strat}})
    # Selected configurations per family
    sel = cv_sum[cv_sum["selected"]]
    for _, row in sel.iterrows():
        cw = None if row["class_weight"] == "None" else row["class_weight"]
        pipe = bs.build_pipeline(row["family"], row["C"], cw, row["task"])
        results[(row["family"], row["task"])] = bs.fit_and_evaluate(row["family"], pipe, row["task"], train, val)
        experiments.append({"name": row["family"], "task": row["task"],
                            "params": {"C": row["C"], "class_weight": row["class_weight"]},
                            "cv_macro_f1_mean": row["cv_macro_f1_mean"], "cv_macro_f1_std": row["cv_macro_f1_std"]})
        log.info("Fitted %s / %s", row["family"], row["task"])

    # ---- Tables
    bin_rows, ml_rows, per_rows, run_rows = [], [], [], []
    for (name, task), r in results.items():
        run_rows.append({"model": name, "task": task, "fit_seconds": r["fit_seconds"],
                         "validation_inference_seconds": r["validation"]["inference_seconds"],
                         "n_features": r["n_features"], "score_type": r["score_type"]})
        for split_name in ("training", "validation"):
            m = r[split_name]["metrics"]
            row = {"model": name, "evaluated_on": split_name, **m}
            (bin_rows if task == "binary" else ml_rows).append(row)
            if task == "multilabel":
                per = r[split_name]["per_label"].copy()
                per.insert(0, "model", name)
                per.insert(1, "evaluated_on", split_name)
                per_rows.append(per)
    binary_tbl = pd.DataFrame(bin_rows)
    ml_tbl = pd.DataFrame(ml_rows)
    per_tbl = pd.concat(per_rows, ignore_index=True)
    runtime = pd.DataFrame(run_rows)
    runtime.loc[len(runtime)] = {"model": "ALL_CV_grid", "task": "both", "fit_seconds": cv_time,
                                 "validation_inference_seconds": np.nan, "n_features": np.nan, "score_type": ""}
    _csv(binary_tbl, config.METRICS_DIR / "baseline_binary_metrics.csv")
    _csv(ml_tbl, config.METRICS_DIR / "baseline_multilabel_metrics.csv")
    _csv(per_tbl, config.METRICS_DIR / "baseline_multilabel_per_label.csv")
    _csv(runtime, config.METRICS_DIR / "runtime.csv")

    # ---- Bootstrap CIs on validation + choice of best models
    val_y_bin, val_y_ml = bs.targets(val, "binary"), bs.targets(val, "multilabel")
    boot = []
    for (name, task), r in results.items():
        pred = r["validation"]["pred"]
        fn = ev.macro_f1_bin if task == "binary" else ev.macro_f1_ml
        lo, hi = ev.bootstrap_ci(fn, val_y_bin if task == "binary" else val_y_ml, pred, seed=config.SEED)
        boot.append({"model": name, "task": task, "macro_f1": fn(val_y_bin if task == "binary" else val_y_ml, pred),
                     "ci95_low": lo, "ci95_high": hi})
    boot = pd.DataFrame(boot)
    _csv(boot, config.METRICS_DIR / "validation_bootstrap_ci.csv")

    comparisons = {}
    for task, y in (("binary", val_y_bin), ("multilabel", val_y_ml)):
        b = boot[(boot["task"] == task) & ~boot["model"].str.startswith("B0")].sort_values("macro_f1", ascending=False)
        best, second = b["model"].iloc[0], b["model"].iloc[1]
        fn = ev.macro_f1_bin if task == "binary" else ev.macro_f1_ml
        comparisons[task] = {"best": best, "runner_up": second,
                             **ev.paired_bootstrap_diff(fn, y, results[(best, task)]["validation"]["pred"],
                                                        results[(second, task)]["validation"]["pred"],
                                                        seed=config.SEED)}
    utils.save_json(comparisons, config.METRICS_DIR / "best_vs_runner_up.json")

    # ---- Validation predictions (for later analysis / Django integration)
    pred_dir = config.METRICS_DIR / "validation_predictions"
    for (name, task), r in results.items():
        out = pd.DataFrame({"pair_id": val["pair_id"]})
        if task == "binary":
            out["y_true"] = val_y_bin
            out["score"] = r["validation"]["score"]
            out["pred"] = r["validation"]["pred"]
        else:
            for j, lab in enumerate(config.TOXIC_LABELS):
                out[f"true__{lab}"] = val_y_ml[:, j]
                out[f"score__{lab}"] = np.asarray(r["validation"]["score"])[:, j]
                out[f"pred__{lab}"] = np.asarray(r["validation"]["pred"])[:, j]
        out.insert(1, "score_type", r["score_type"])
        _csv(out, pred_dir / f"{task}__{name}.csv")

    # ---- Save models
    saved = []
    for (name, task), r in results.items():
        path = config.MODELS_DIR / f"modelA__{task}__{name}.joblib"
        joblib.dump(bs.strip_for_saving(r["model"]), path, compress=3)
        saved.append({"model": name, "task": task, "path": str(path.relative_to(config.ROOT)).replace("\\", "/"),
                      "size_kb": round(path.stat().st_size / 1024, 1)})
    saved = pd.DataFrame(saved)
    _csv(saved, config.MODELS_DIR / "model_index.csv")

    # ---- Coefficients of interpretable models
    coef_rows = []
    for fam in ("B1_word_LR", "B3_word+charwb_LR"):
        c = bs.top_coefficients(results[(fam, "binary")]["model"], n=20)
        c.insert(0, "model", fam)
        coef_rows.append(c)
    coef_tbl = pd.concat(coef_rows, ignore_index=True)
    _csv(coef_tbl, config.METRICS_DIR / "baseline_top_coefficients_binary.csv")
    lab_rows = []
    for j, lab in enumerate(config.TOXIC_LABELS):
        c = bs.top_coefficients(results[("B1_word_LR", "multilabel")]["model"], n=10, label_index=j)
        c = c[c["direction"] == "toxic (+)"].assign(label=lab)
        lab_rows.append(c)
    _csv(pd.concat(lab_rows, ignore_index=True), config.METRICS_DIR / "baseline_top_words_per_label_B1.csv")

    # ---- Experiment log
    with open(config.LOGS_DIR / "experiments.jsonl", "w", encoding="utf-8") as fh:
        for e in experiments:
            fh.write(json.dumps(e, default=str) + "\n")
    utils.save_json({"cv_grid": {k: v for k, v in bs.GRID.items()},
                     "families": {k: v["description"] for k, v in bs.FAMILIES.items()},
                     "cv_folds": config.CV_FOLDS, "seed": config.SEED,
                     "selection_rule": "highest mean 5-fold group-aware CV macro-F1 inside TRAIN; ties -> smaller C",
                     "decision_thresholds": "LR: probability 0.5; SVM: margin 0 (no threshold tuning in Phase 1)",
                     "model_input": "text_banglish only"},
                    config.LOGS_DIR / "experiment_config.json")

    # ---- Figures
    vb = binary_tbl[binary_tbl["evaluated_on"] == "validation"]
    vm = ml_tbl[ml_tbl["evaluated_on"] == "validation"]
    fg.baseline_comparison(vb, vm)
    vper = per_tbl[(per_tbl["evaluated_on"] == "validation") & ~per_tbl["model"].str.startswith("B0")]
    fg.per_label_f1_heatmap(vper)
    best_ml = comparisons["multilabel"]["best"]
    fg.per_label_precision_recall(vper[vper["model"] == best_ml], best_ml)
    fg.multilabel_confusions(vper[vper["model"] == best_ml], best_ml)
    fg.binary_confusions([(n, vb.set_index("model").loc[n].to_dict())
                          for n in ["B1_word_LR", "B2a_charwb_LR", "B3_word+charwb_LR", "B4_word+charwb_SVM"]])
    top = coef_tbl[coef_tbl["model"] == "B1_word_LR"].rename(columns={"coefficient": "standardised_coefficient"})
    fg.coefficient_bars(top, "B1 word LR (binary): strongest word features", "baseline_B1_top_coefficients.png")
    log.info("Baselines complete")
    return {"results": results, "cv": cv, "cv_summary": cv_sum, "binary": binary_tbl, "multilabel": ml_tbl,
            "per_label": per_tbl, "runtime": runtime, "bootstrap": boot, "comparisons": comparisons,
            "saved": saved, "coefficients": coef_tbl}


def stage_reload_check(results: dict, val: pd.DataFrame) -> pd.DataFrame:
    """Reload every saved model and confirm identical predictions and scores on validation + smoke inputs."""
    smoke = np.array(["tumi onek bhalo manush", "khub sundor video bhai ❤️", "ki bolbo bujhtesi na"])
    rows = []
    for (name, task), r in results.items():
        path = config.MODELS_DIR / f"modelA__{task}__{name}.joblib"
        loaded = joblib.load(path)
        X = val["text_banglish"].values
        same_pred = bool(np.array_equal(loaded.predict(X), r["validation"]["pred"]))
        if "tfidf" in loaded.named_steps:
            s_new = bs.scores_of(loaded, X)
        else:
            s = loaded.predict_proba(X)
            s_new = s[:, 1] if task == "binary" else s
        same_score = bool(np.allclose(s_new, r["validation"]["score"], atol=1e-6, equal_nan=True))
        smoke_ok = bool(np.array_equal(loaded.predict(smoke), r["model"].predict(smoke)))
        rows.append({"model": name, "task": task, "identical_validation_predictions": same_pred,
                     "identical_validation_scores": same_score, "smoke_inputs_identical": smoke_ok})
    out = pd.DataFrame(rows)
    _csv(out, config.LOGS_DIR / "model_reload_check.csv")
    return out


def stage_final_qa() -> dict:
    integrity = utils.verify_original_files()
    _csv(integrity, config.LOGS_DIR / "integrity_end.csv")
    # No test predictions / metrics may exist
    test_named = [p for p in config.ARTIFACTS.rglob("*") if p.is_file() and "test" in p.name.lower()
                  and p.suffix in {".csv", ".json"} and p.name not in {"leakage_checks.csv"}]
    sizes = utils.artifact_sizes(config.ARTIFACTS)
    _csv(sizes, config.LOGS_DIR / "artifact_sizes.csv")
    qa = {"originals_unchanged": bool(integrity["unchanged"].all()),
          "files_with_test_in_name": [str(p) for p in test_named],
          "artifact_total_mb": round(sizes["size_kb"].sum() / 1024, 2)}
    utils.save_json(qa, config.LOGS_DIR / "final_qa.json")
    log.info("Final QA: %s", qa)
    return qa
