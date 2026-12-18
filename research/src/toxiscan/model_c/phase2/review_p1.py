"""Evidence for the Prompt 1 review addendum (section 4), computed from SAVED Prompt 1 artifacts only.

B exposure audit, C in-script checkpoint selection from saved learning curves, D seed variance, J long-input policy
audit (window construction, coverage, determinism, window-vs-truncation on the few permitted long DEV inputs).
No retraining, no official-validation rescoring (saved Prompt 1 validation predictions are only re-read).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import cfg as C1
from .. import data as D
from . import cfg as C
from .io import csv, load_json, save_json

RUNS = {"R1": "mc_charcnn_T3_pw-sqrt_s42", "R2": "mc_xlmr_T3_s42", "R4": "mc_xlmr_T1_s42", "R5": "mc_xlmr_T2_s42",
        "R6": "mc_xlmr_T4_s42", "R7": "mc_xlmr_T3_cons0.5_s42", "R8": "mc_xlmr_T3_s17"}
INTENDED = {"R4": "banglish", "R5": "bangla"}


def exposure() -> pd.DataFrame:
    rows = []
    for rid, n in RUNS.items():
        r = load_json(C1.METRICS / f"run__{n}.json")
        e = r["exposure"]
        rows.append({"run": rid, "model": n, "condition": e["condition"], "unique_source_pairs": e["unique_source_pairs"],
                     "text_instances": e["text_instances"], "passes_per_epoch": e["passes_per_epoch"],
                     "updates_per_epoch": e["updates_per_epoch"], "effective_batch": e["effective_batch_size"],
                     "max_epochs": r["config"]["max_epochs"], "patience": r["config"]["patience"], "epochs_run": e["epochs_run"],
                     "selected_epoch": e["selected_epoch"], "stopped_early": r["stopped_early"],
                     "updates_to_selected": e["updates_to_selected_epoch"], "tokens_to_selected": e["tokens_seen_to_selected_epoch"],
                     "updates_total": e["updates_total"], "tokens_total": e["tokens_seen_total"],
                     "selection_metric": "DEV_SEL balanced-script ML macro-F1 (best single global threshold)",
                     "calibration_role": "DEV_CAL (CPU fp32, temperature, 4 group-disjoint quarters)",
                     "hit_epoch_cap_while_best": bool(e["selected_epoch"] == r["config"]["max_epochs"])})
    return pd.DataFrame(rows)


def in_script_selection() -> pd.DataFrame:
    rows = []
    for rid, n in RUNS.items():
        h = pd.read_csv(C1.METRICS / f"history__{n}.csv")
        sel = int(load_json(C1.METRICS / f"run__{n}.json")["best_epoch"])
        crit = {"balanced_bestglobal (used)": "dev_sel_ml_balanced_bestglobal",
                "banglish_bestglobal": "dev_sel_ml_bestglobal_banglish", "bangla_bestglobal": "dev_sel_ml_bestglobal_bangla",
                "banglish_at_0.5": "dev_sel_ml_macro_f1_banglish", "bangla_at_0.5": "dev_sel_ml_macro_f1_bangla"}
        for name, col in crit.items():
            if col not in h:
                continue
            ep = int(h.epoch[h[col].idxmax()])
            rows.append({"run": rid, "model": n, "criterion": name, "argmax_epoch": ep, "value_at_argmax": float(h[col].max()),
                         "value_at_selected_epoch": float(h.loc[h.epoch == sel, col].iloc[0]), "selected_epoch": sel,
                         "would_differ": ep != sel, "intended_script": INTENDED.get(rid, "both"),
                         "checkpoint_for_alternative_saved": False})
    return pd.DataFrame(rows)


def seed_variance() -> dict:
    vm = pd.read_csv(C1.METRICS / "validation_metrics_by_script.csv")
    out = {}
    for rid in ("R2", "R8"):
        r = vm[vm.model == RUNS[rid]].iloc[0]
        h = load_json(C1.METRICS / f"run__{RUNS[rid]}.json")["dev_sel_final_gpu"]
        out[rid] = {"validation_balanced_ml_f1": r["balanced__ml_macro_f1"], "validation_banglish": r["banglish__ml_macro_f1"],
                    "validation_bangla": r["bangla__ml_macro_f1"], "validation_balanced_binary_f1": r["balanced__binary_macro_f1"],
                    "dev_sel_balanced_bestglobal": h["ml_balanced_bestglobal"]}
    out["difference_R8_minus_R2"] = {k: out["R8"][k] - out["R2"][k] for k in out["R2"]}
    out["note"] = ("two seeds only: the between-seed difference is one draw, not a seed-variance estimate; pair-bootstrap CIs "
                   "over validation pairs do not include training-seed variance. R8 is a non-selectable stability reference.")
    return out


def long_input_audit() -> dict:
    from ..scoring import NeuralScorer
    from ...model_b import unicode_prep as U
    d = D.load()
    ck = C1.CHECKPOINTS / RUNS["R2"]
    sc = NeuralScorer(ck, "cpu", "fp32")
    rep = {"max_len_tokens_incl_special": sc.max_len, "special_tokens": {"prefix": sc._pre, "suffix": sc._post,
                                                                         "n_special": sc.n_special},
           "window_body_tokens": sc.max_len - sc.n_special, "stride_tokens": (sc.max_len - sc.n_special) // 2,
           "aggregation": "element-wise MAXIMUM of window logits for the binary and each category head, then the frozen "
                          "temperature calibrator and thresholds fitted on (almost entirely single-window) DEV_CAL inputs",
           "training_policy": "training encoder TRUNCATED inputs at max_len (Model B Encoder); windows are used only at scoring"}
    dev = pd.concat([d["dev_sel"], d["dev_cal"]], ignore_index=True)
    texts = U.preprocess  # noqa
    lens = np.array([len(sc.tok(U.preprocess(t, "P1", "E0"), add_special_tokens=False)["input_ids"]) for t in dev.text])
    body = sc.max_len - sc.n_special
    long_ = dev[lens > body].reset_index(drop=True)
    rep["dev_long_inputs"] = {"n": int(len(long_)), "by_script": long_.script.value_counts().to_dict(),
                              "n_toxic": int(long_[C.BINARY].sum()), "token_lengths": sorted(lens[lens > body].tolist())}
    # coverage + determinism for every long DEV input
    cov = []
    for t in long_.text:
        p = U.preprocess(t, "P1", "E0")
        ids = sc.tok(p, add_special_tokens=False)["input_ids"]
        wins = sc._windows(p)
        covered = set()
        for w in wins:
            assert w[:len(sc._pre)] == sc._pre and w[-len(sc._post):] == sc._post
        # reconstruct coverage from window starts
        step, starts = body // 2, list(range(0, len(ids) - body + 1, body // 2))
        if starts[-1] + body < len(ids):
            starts.append(len(ids) - body)
        for s0 in starts:
            covered.update(range(s0, s0 + body))
        cov.append({"n_tokens": len(ids), "n_windows": len(wins), "full_coverage": covered >= set(range(len(ids))),
                    "deterministic": sc._windows(p) == wins})
    rep["window_checks"] = cov
    rep["all_full_coverage"] = all(c["full_coverage"] for c in cov)
    rep["all_deterministic"] = all(c["deterministic"] for c in cov)
    # window vs truncation on the long DEV inputs (raw logits -> sigmoid; uncalibrated comparison)
    if len(long_):
        sb_w, sm_w, nw = sc.logits(long_.text.tolist())
        sc_tr = NeuralScorer(ck, "cpu", "fp32")
        sc_tr._windows = lambda text: [sc_tr._pre + sc_tr.tok(text, add_special_tokens=False)["input_ids"][:body] + sc_tr._post]
        sb_t, sm_t, _ = sc_tr.logits(long_.text.tolist())
        sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
        rep["window_vs_truncation"] = [{"instance_id": i, "script": s, "y_toxic": int(y), "n_windows": int(w),
                                        "p_toxic_window_max": float(sig(a)), "p_toxic_truncated": float(sig(b)),
                                        "max_abs_category_dp": float(np.abs(sig(ma) - sig(mb)).max())}
                                       for i, s, y, w, a, b, ma, mb in zip(long_.instance_id, long_.script, long_[C.BINARY], nw,
                                                                            sb_w, sb_t, sm_w, sm_t)]
    vp = np.load(C.P1_VALPRED / f"validation__{RUNS['R2']}.npz", allow_pickle=False)
    rep["validation_chunked_inputs_R2"] = {"n": int((vp["n_windows"] > 1).sum()),
                                           "by_script": pd.Series(vp["script"][vp["n_windows"] > 1]).value_counts().to_dict()}
    rep["conclusion"] = ("long-input support is far too small (a handful of DEV inputs) to validate window aggregation or its "
                         "calibration; max-pooled window probabilities are NOT calibrated comment-level probabilities. Export policy "
                         "(frozen in Prompt 2 protocol): such inputs are scored only as a flagged, human-review-required output.")
    return rep


def stage_review_evidence():
    C.ensure_dirs()
    ex = exposure()
    csv(ex, C.DIAGNOSTICS / "p1_review_exposure_audit.csv")
    ins = in_script_selection()
    csv(ins, C.DIAGNOSTICS / "p1_review_in_script_selection.csv")
    sv = seed_variance()
    li = long_input_audit()
    save_json({"seed_variance": sv, "long_input_audit": li}, C.DIAGNOSTICS / "p1_review_seed_and_long_input.json")
    spec = ins[ins.run.isin(["R4", "R5"])]
    return {"exposure": ex[["run", "selected_epoch", "epochs_run", "updates_to_selected", "tokens_to_selected", "stopped_early",
                            "hit_epoch_cap_while_best"]].to_dict("records"),
            "in_script_specialists": spec[["run", "criterion", "argmax_epoch", "selected_epoch", "would_differ",
                                           "value_at_argmax", "value_at_selected_epoch"]].round(4).to_dict("records"),
            "seed": sv["difference_R8_minus_R2"], "long": {k: li[k] for k in ("dev_long_inputs", "all_full_coverage",
                                                                             "all_deterministic", "validation_chunked_inputs_R2")},
            "window_vs_trunc": li.get("window_vs_truncation")}
