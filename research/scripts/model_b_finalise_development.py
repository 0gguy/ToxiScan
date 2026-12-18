"""Model B Prompt 1 - neural stage decisions, post-processing, diagnostics, frozen validation comparison,
error analysis, Model A/B (validation only), efficiency, figures.

    .venv\\Scripts\\python.exe scripts\\model_b_finalise_development.py <step> [...]

Steps (in protocol order):
  decide-leader | decide-weighting | decide-e1   neural stage decisions (DEV_PROTOCOL s8), logged before next runs
  postproc                                        temperature scaling + thresholds on DEV_CAL for all completed runs
  p1                                              block-held-out vs group-random (B3 recipe + CharCNN), training only
  validate                                        freeze F1-F6, score OFFICIAL VALIDATION once (ledger), bootstrap+Holm
  post                                            errors, subgroups, consistency, alignment, counterfactual, Model A/B
  efficiency                                      fresh-subprocess CPU load/latency/RSS + reload + CPU/GPU equivalence
  figures                                         all figures
No step reads the held-out test partition.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from toxiscan.model_b import data as D  # noqa: E402
from toxiscan.model_b import mb_config as C  # noqa: E402
from toxiscan.model_b import stages as S  # noqa: E402
from toxiscan.model_b import training as T  # noqa: E402
from toxiscan.model_b.pipeline import csv, log  # noqa: E402

SEL = C.CONFIGS / "neural_selection.json"
MAXLEN = json.loads((C.TOKENIZATION / "tokenization_summary.json").read_text(encoding="utf-8"))
OTHER = {"xlmr": "banglabert", "banglabert": "xlmr"}
PREP_OF = {"xlmr": "P1", "banglabert": "P2"}


def tname(hf, pw="none", seed=42, emoji="E0", lr=2e-5):
    return T.transformer_cfg(hf, pw, seed, PREP_OF[hf], emoji, max_len=MAXLEN["selected_max_len"][hf], lr=lr).name


def cname(pw="none", seed=42):
    return T.charcnn_cfg(pw, seed, "P1", "E0", max_len=MAXLEN["charcnn_max_len"]).name


def sel() -> dict:
    return json.loads(SEL.read_text(encoding="utf-8")) if SEL.exists() else {}


def save_sel(s):
    SEL.write_text(json.dumps(s, indent=1), encoding="utf-8")


def runs_done() -> dict:
    out = {}
    for l in (C.LOGS / "neural_runs.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            out[r["run"]] = r
    return out


def m(run, key="ml_macro_f1_bestglobal"):
    return S.run_metric(run, key)


def pick(a, b):
    """Protocol weighting/config rule: higher DEV_SEL ML F1 (best global); within delta -> higher macro AP."""
    fa, fb = m(a), m(b)
    if abs(fa - fb) <= C.TIE_MARGIN:
        return (a if m(a, "ml_macro_ap") >= m(b, "ml_macro_ap") else b), "within delta -> higher DEV_SEL macro AP"
    return (a if fa > fb else b), "higher DEV_SEL ML macro-F1 (best global threshold)"


# ============================================================================================ decisions
def decide_leader():
    r1, r2, r3 = cname(), tname("xlmr"), tname("banglabert")
    f1, f2, f3 = m(r1), m(r2), m(r3)
    collapse = {k: (v < 0.40 or v < f1) for k, v in (("xlmr", f2), ("banglabert", f3))}
    leader = "xlmr" if f2 > f3 + C.TIE_MARGIN else "banglabert"
    s = sel()
    s.update({"R1": r1, "R2": r2, "R3": r3, "leader": leader, "collapse": collapse})
    save_sel(s)
    S.decision({"id": "MB-DEC-5", "rule": "protocol s8 leading Transformer (within delta -> BanglaBERT); collapse rule",
                "inputs": {"R1_charcnn": f1, "R2_xlmr": f2, "R3_banglabert": f3,
                           "R2_ap": m(r2, "ml_macro_ap"), "R3_ap": m(r3, "ml_macro_ap")},
                "collapse_triggered": collapse, "decision": f"leader = {leader}"})
    print(json.dumps(s, indent=1))


def decide_weighting():
    s = sel()
    r4, r5 = cname("sqrt"), tname(s["leader"], "sqrt")
    lead0 = tname(s["leader"])
    c_win, c_why = pick(s["R1"], r4)
    t_win, t_why = pick(lead0, r5)
    s.update({"R4": r4, "R5": r5, "charcnn_selected": c_win, "leader_weighting": "sqrt" if t_win == r5 else "none",
              "charcnn_weighting": "sqrt" if c_win == r4 else "none"})
    save_sel(s)
    S.decision({"id": "MB-DEC-6", "rule": "protocol s8 weighting (within delta -> higher DEV_SEL macro AP)",
                "inputs": {r: {"ml_f1_bestglobal": m(r), "ml_ap": m(r, "ml_macro_ap")} for r in (s["R1"], r4, lead0, r5)},
                "decision": f"CharCNN -> {c_win} ({c_why}); leader -> {s['leader_weighting']} ({t_why})",
                "H6_charcnn_sqrt_minus_none": m(r4) - m(s["R1"])})
    print(json.dumps(s, indent=1))


def decide_e1():
    s = sel()
    e0 = tname(s["leader"], s["leader_weighting"])
    r6 = tname(s["leader"], s["leader_weighting"], emoji="E1")
    adopt = m(r6) > m(e0) + C.TIE_MARGIN
    s.update({"R6": r6, "leader_emoji": "E1" if adopt else "E0", "F4_run": r6 if adopt else e0})
    save_sel(s)
    S.decision({"id": "MB-DEC-7", "rule": "protocol s8 E1 adopted only if > E0 + delta",
                "inputs": {e0: m(e0), r6: m(r6)}, "decision": f"{'E1' if adopt else 'E0'}; F4 = {s['F4_run']}"})
    print(json.dumps(s, indent=1))


# ============================================================================================ postproc
def postproc():
    d = D.load_all()
    df = S.stage_neural_postproc(d)
    print(df[["run", "dev_sel_ml_macro_f1_bestglobal", "dev_sel_tuned_ml_macro_f1", "dev_sel_ml_macro_ap",
              "dev_cal_cf_tuned_ml_macro_f1", "temperature_binary", "temperature_multilabel", "threshold_policy"]].to_string())


# ============================================================================================ P1
def p1():
    from toxiscan.model_b import diagnostics as G
    d = D.load_all()
    train = d["train"]
    D.assert_no_test(train)
    prep, emo = S.chosen_prep()
    summ = pd.read_csv(C.METRICS / "classical_oof_calibrated_summary.csv").set_index("family")
    b3 = summ.loc["B3"]
    cw = lambda v: None if (pd.isna(v) or v == "None") else v  # noqa: E731
    specs = {"B3__binary": ("B3", "binary", float(b3.C_binary), cw(b3.cw_binary)),
             "B3__multilabel": ("B3", "multilabel", float(b3.C_multilabel), cw(b3.cw_multilabel))}
    t0 = time.time()
    blk = G.classical_block_oof(train, specs, prep, emo, log)
    z = np.load(C.PREDICTIONS / "classical_oof_scores.npz", allow_pickle=False)
    assert list(z["pair_id"]) == list(train.pair_id)
    rows = [G.compare_schemes(train, "B3_union_LR", (blk["B3__binary"], blk["B3__multilabel"]),
                              (z["B3__binary"], z["B3__multilabel"]))]
    np.savez(C.PREDICTIONS / "p1_block_oof__B3.npz", pair_id=np.asarray(train.pair_id.values, dtype="U"),
             binary=blk["B3__binary"], multilabel=blk["B3__multilabel"])
    cls_secs = time.time() - t0
    s = sel()
    crun = s["charcnn_selected"]
    rj = json.loads((C.METRICS / f"run__{crun}.json").read_text(encoding="utf-8"))
    cfg = T.RunConfig(**rj["config"])
    ep = int(rj["best_epoch"])
    S.decision({"id": "MB-DEC-8", "rule": "protocol s12 P1 CharCNN at fixed epochs = finalist best epoch",
                "decision": f"{crun}, epochs = {ep}, trained on official training rows per scheme (diagnostic only)"})
    bb, bm, bs = G.neural_scheme_oof(cfg, train, ep, "block", log)
    rb, rm, rs = G.neural_scheme_oof(cfg, train, ep, "random", log)
    for nm, a, b in (("block", bb, bm), ("random", rb, rm)):
        np.savez(C.PREDICTIONS / f"p1_{nm}_oof__{crun}.npz", pair_id=np.asarray(train.pair_id.values, dtype="U"), binary=a, multilabel=b)
    rows.append(G.compare_schemes(train, f"CharCNN ({crun})", (bb, bm), (rb, rm)))
    full = pd.concat(rows, ignore_index=True)
    csv(full, C.DIAGNOSTICS / "p1_block_vs_random_by_region.csv")
    pooled = full[full.region == "ALL (pooled)"]
    tidy = []
    for model, g in pooled.groupby("model", sort=False):
        g = g.set_index("scheme")
        for met in ("binary_macro_f1", "ml_macro_f1", "ml_macro_ap", "binary_roc_auc"):
            tidy.append({"model": model, "metric": met, "group_random": g.loc["group_random_cv", met],
                         "block_held_out": g.loc["block_heldout", met],
                         "drop": g.loc["group_random_cv", met] - g.loc["block_heldout", met]})
    tidy = pd.DataFrame(tidy)
    csv(tidy, C.DIAGNOSTICS / "block_vs_random_cv.csv")
    h7 = float(tidy[(tidy.model == "B3_union_LR") & (tidy.metric == "ml_macro_f1")]["drop"].iloc[0])
    S.decision({"id": "MB-H7", "rule": "H7: block-held-out ML F1 >= 0.10 lower than group-random (B3)",
                "inputs": {"drop": h7}, "decision": "supported" if h7 >= 0.10 else "not supported"})
    (C.DIAGNOSTICS / "p1_runtime.json").write_text(json.dumps({"classical_seconds": cls_secs, "charcnn_block_seconds": bs,
                                                               "charcnn_random_seconds": rs}, indent=1), encoding="utf-8")
    print(tidy.to_string())


# ============================================================================================ validation
def finalists():
    s = sel()
    summ = pd.read_csv(C.METRICS / "classical_oof_calibrated_summary.csv").set_index("family")
    f1fam = [json.loads(l) for l in (C.LOGS / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip() and json.loads(l)["id"] == "MB-DEC-4"][-1]["decision"].split("= ")[1]
    lead, other = s["leader"], OTHER[s["leader"]]
    fin = {"F1": C.MODELS / f"modelB_{f1fam}cal", "F2": C.MODELS / "modelB_B4cal",
           "F3": C.MODELS / s["charcnn_selected"], "F4": C.MODELS / s["F4_run"],
           "F5": C.MODELS / tname(other), "F6": C.MODELS / "modelB_B3_matched"}
    reasons = {"F1": f"strongest calibrated LR family ({f1fam}; MB-DEC-4)", "F2": "B4 union SVM, Platt-calibrated",
               "F3": f"CharCNN, selected weighting (MB-DEC-6): {s['charcnn_selected']}",
               "F4": f"leading Transformer ({lead}; MB-DEC-5/6/7), seed 42",
               "F5": f"other Transformer ({other}), R2/R3 configuration", "F6": "matched B3 (FIT only, DEV_CAL Platt)"}
    best_cls = "F1" if summ.loc[f1fam, "oof_cf_tuned_ml_macro_f1"] >= summ.loc["B4", "oof_cf_tuned_ml_macro_f1"] else "F2"
    xl, bb = ("F4", "F5") if lead == "xlmr" else ("F5", "F4")
    primary = {"C1": ("F4", best_cls), "C2": (bb, xl), "C3": ("F1", "F6"), "C4": ("F4", "F3")}
    return fin, reasons, primary, best_cls


def validate():
    from toxiscan.model_b import evaluation as E
    fin, reasons, primary, best_cls = finalists()
    for k, b in fin.items():
        for f in ("model_config.json", "calibration.json", "thresholds.json"):
            assert (b / f).exists(), f"{k}: {b / f} missing"
    _, val, _ = D.load_dev()
    D.assert_no_test(val)
    crit = ("DEV_PROTOCOL s10: F1 OOF cross-fitted tuned ML F1 (tie->simpler); F2 fixed; F3/F4/F5 DEV_SEL rules s8; "
            f"F6 matched. Primary comparisons (Holm, ML macro-F1): {primary}; best classical for C1 = {best_cls} (OOF)")
    res = E.evaluate_finalists({k: str(v) for k, v in fin.items()}, reasons, val, crit)
    csv(res["summary"], C.METRICS / "validation_finalists_summary.csv")
    csv(res["per_label"], C.METRICS / "validation_per_label.csv")
    ci, pairs = E.bootstrap_tables(res, val, primary)
    csv(ci, C.METRICS / "validation_bootstrap_ci.csv")
    csv(pairs, C.METRICS / "validation_paired_differences.csv")
    (C.METRICS / "validation_primary_comparisons.json").write_text(json.dumps(
        {"primary": primary, "holm": pairs[pairs.primary_id != ""][["primary_id", "model_a", "model_b", "diff", "ci_low", "ci_high",
                                                                     "p_two_sided_boot", "p_holm"]].to_dict("records")},
        indent=1), encoding="utf-8")
    cols = ["model", "role", "tuned_binary_macro_f1", "tuned_ml_macro_f1", "default_ml_macro_f1", "tuned_ml_macro_ap",
            "calibrated_binary_ece", "calibrated_ml_macro_ece"]
    print(res["summary"][[c for c in cols if c in res["summary"]]].to_string())
    print(pairs[pairs.primary_id != ""].to_string())


# ============================================================================================ post
def _val_preds(name):
    z = np.load(C.PREDICTIONS / f"validation__{name}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def post():
    from toxiscan.model_b import diagnostics as G
    from toxiscan.model_b import evaluation as E
    from toxiscan.model_b.inference import ToxiScanBDevelopmentPredictor
    d = D.load_all()
    _, val, _ = D.load_dev()
    D.assert_no_test(val)
    fin, reasons, primary, _ = finalists()
    preds = {}
    for k in fin:
        p = _val_preds(k)
        assert list(p["pair_id"]) == list(val.pair_id)
        preds[k] = {"pb": p["p_toxic"], "Pm": p["p_labels"], "db": p["decision_toxic"], "Dm": p["decision_labels"]}
    # --- subgroups (F4 + best classical F1 + F3)
    from toxiscan.model_b.tokenization import load_tokenizer
    s = sel()
    tok = load_tokenizer(s["leader"])
    from toxiscan.model_b import unicode_prep as U
    pv = [U.preprocess(t, PREP_OF[s["leader"]], "E0") for t in val[C.TEXT]]
    frag = np.array([len(tok(t, add_special_tokens=False)["input_ids"]) / max(1, len(U.bangla_words(t))) for t in pv])
    masks = G.subgroup_masks(val, d["train"][C.TEXT].tolist(), frag)
    sub = pd.concat([G.subgroup_errors(val, preds[k]["db"], preds[k]["Dm"], masks).assign(model=k) for k in fin], ignore_index=True)
    csv(sub, C.DIAGNOSTICS / "validation_subgroups.csv")
    # --- error examples (F4)
    p4 = preds["F4"]
    csv(G.error_examples(val, p4["pb"], p4["Pm"], p4["db"], p4["Dm"]), C.DIAGNOSTICS / "validation_error_examples_F4.csv")
    # --- per-label confusion for every finalist
    rows = []
    Y = val[C.LABELS].values
    for k, p in preds.items():
        for j, lab in enumerate(C.LABELS):
            y, dd = Y[:, j], p["Dm"][:, j]
            rows.append({"model": k, "label": lab, "support": int(y.sum()), "tp": int((y & dd).sum()),
                         "fp": int(((1 - y) & dd).sum()), "fn": int((y & (1 - dd)).sum()),
                         "predicted": int(dd.sum())})
    csv(pd.DataFrame(rows), C.DIAGNOSTICS / "validation_category_confusion.csv")
    # --- consistency: binary/category disagreement + cross-model agreement
    cons = []
    for k, p in preds.items():
        n_cat = p["Dm"].sum(1)
        cons.append({"model": k, "binary_toxic_no_category": int(((p["db"] == 1) & (n_cat == 0)).sum()),
                     "binary_nontoxic_with_category": int(((p["db"] == 0) & (n_cat > 0)).sum()),
                     "pred_mean_cardinality_toxic_pred": float(n_cat[p["db"] == 1].mean()),
                     "true_mean_cardinality_toxic": float(Y[val[C.BINARY].values == 1].sum(1).mean())})
    csv(pd.DataFrame(cons), C.DIAGNOSTICS / "validation_consistency.csv")
    names = list(preds)
    agree = pd.DataFrame([[float((preds[a]["db"] == preds[b]["db"]).mean()) for b in names] for a in names], index=names, columns=names)
    csv(agree.reset_index().rename(columns={"index": "model"}), C.DIAGNOSTICS / "validation_binary_agreement.csv")
    csv(G.alignment_sensitivity(val, preds), C.DIAGNOSTICS / "validation_alignment_suspect_sensitivity.csv")
    # --- counterfactual (constructed; all finalists)
    cf = G.counterfactual_set()
    csv(cf, C.DIAGNOSTICS / "counterfactual_set_bangla.csv")
    items_all, summ_all = [], []
    for k, b in fin.items():
        arch = json.loads((b / "model_config.json").read_text(encoding="utf-8"))["arch"]
        p = ToxiScanBDevelopmentPredictor(b, device="cpu" if arch == "classical" else "cuda")
        pb, Pm = p.predict_proba(cf.text.tolist())
        db, Dm = p.decide(pb, Pm)
        it, sm = G.evaluate_counterfactual(cf, pb, db, k, Dm)
        items_all.append(it); summ_all.append(sm)
        del p
    csv(pd.concat(items_all, ignore_index=True), C.DIAGNOSTICS / "counterfactual_items.csv")
    csv(pd.concat(summ_all, ignore_index=True), C.DIAGNOSTICS / "counterfactual_summary.csv")
    # --- Model A/B preliminary comparison (Model A VALIDATION predictions only)
    model_a_b()
    print(sub[sub.model == "F4"].to_string())


def model_a_b():
    from toxiscan.model_b import evaluation as E
    from toxiscan.phase2 import gboot
    _, val, _ = D.load_dev()
    fin, _, _, _ = finalists()
    s = sel()
    xl_key = "F4" if s["leader"] == "xlmr" else "F5"
    pairs = {"B4cal": ("validation__classical_B4cal.csv", "F2"), "B3_matched": ("validation__classical_B3_matched.csv", "F6"),
             "CharCNN": ("validation__charcnn_E0_pw-sqrt_s42.csv", "F3"), "XLM-R": ("validation__xlmr_E0_pw-sqrt_s42.csv", xl_key)}
    rows, agree = [], []
    Y, y = val[C.LABELS].values, val[C.BINARY].values
    g = val.group_id.values
    for fam, (fa, fb) in pairs.items():
        a = pd.read_csv(ROOT / "artifacts" / "phase2" / "predictions" / fa, encoding="utf-8-sig")
        assert "test" not in fa
        a = a.set_index("pair_id").loc[val.pair_id]
        assert (a.y_toxic.values == y).all() and (a[[f"y__{l}" for l in C.LABELS]].values == Y).all(), "label mismatch A/B"
        adb, aDm = a.decision_toxic.values.astype(int), a[[f"dec__{l}" for l in C.LABELS]].values.astype(int)
        b = _val_preds(fb)
        bdb, bDm = b["decision_toxic"].astype(int), b["decision_labels"].astype(int)
        for met, yy, da, dbb in (("binary_macro_f1", y, adb, bdb), ("ml_macro_f1", Y, aDm, bDm)):
            r = gboot.paired_group_bootstrap(E.fast_macro_f1, yy, dbb, da, g, C.N_BOOT, seed=1)
            rows.append({"family": fam, "model_a_file": fa, "model_b_finalist": fb, "metric": met,
                         "model_a": E.fast_macro_f1(yy, da), "model_b": E.fast_macro_f1(yy, dbb),
                         "diff_b_minus_a": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"]})
        both_wrong = ((adb != y) & (bdb != y)).mean()
        agree.append({"family": fam, "binary_decision_agreement": float((adb == bdb).mean()),
                      "both_wrong_binary": float(both_wrong), "only_a_wrong": float(((adb != y) & (bdb == y)).mean()),
                      "only_b_wrong": float(((adb == y) & (bdb != y)).mean()),
                      "category_vector_agreement": float((aDm == bDm).all(1).mean()),
                      "oracle_either_correct_binary_acc": float(1 - both_wrong)})
    csv(pd.DataFrame(rows), C.DIAGNOSTICS / "model_a_vs_b_validation.csv")
    csv(pd.DataFrame(agree), C.DIAGNOSTICS / "model_a_vs_b_agreement.csv")
    print(pd.DataFrame(rows).to_string())


# ============================================================================================ efficiency
def efficiency(n=200):
    fin, _, _, _ = finalists()
    py = sys.executable
    rows, eq = [], []
    probe = str(ROOT / "scripts" / "model_b_efficiency_probe.py")

    def run(b, dev):
        r = subprocess.run([py, probe, str(b), dev, str(n)], capture_output=True, text=True, encoding="utf-8",
                           env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        line = [l for l in r.stdout.splitlines() if l.startswith("JSON::")]
        if not line:
            raise RuntimeError(f"probe failed for {b} {dev}: {r.stderr[-2000:]}")
        return json.loads(line[0][6:])

    for k, b in fin.items():
        arch = json.loads((b / "model_config.json").read_text(encoding="utf-8"))["arch"]
        r1 = run(b, "cpu")
        r2 = run(b, "cpu")                      # fresh reload
        row = {"finalist": k, **{kk: v for kk, v in r1.items() if kk not in ("p_toxic", "p_labels")}}
        row["reload_max_abs_diff"] = float(max(np.abs(np.array(r1["p_toxic"]) - r2["p_toxic"]).max(),
                                               np.abs(np.array(r1["p_labels"]) - r2["p_labels"]).max()))
        if arch != "classical":
            rg = run(b, "cuda")
            dpb = np.abs(np.array(r1["p_toxic"]) - rg["p_toxic"])
            dpm = np.abs(np.array(r1["p_labels"]) - np.array(rg["p_labels"]))
            row.update({"gpu_latency_batch1_median_ms": rg["latency_batch1_median_ms"],
                        "gpu_throughput_comments_per_s": rg["throughput_batched_comments_per_s"],
                        "cpu_vs_gpu_max_abs_prob_diff": float(max(dpb.max(), dpm.max()))})
            from toxiscan.model_b.inference import ToxiScanBDevelopmentPredictor as Pr
            p = Pr(b, device="cpu")
            thr_b, thr_m = p.t_bin, p.t_ml
            db_c, db_g = np.array(r1["p_toxic"]) >= thr_b, np.array(rg["p_toxic"]) >= thr_b
            Dm_c, Dm_g = np.array(r1["p_labels"]) >= thr_m, np.array(rg["p_labels"]) >= thr_m
            row["cpu_vs_gpu_decision_agreement"] = float(((db_c == db_g) & (Dm_c == Dm_g).all(1)).mean())
            del p
        # saved DEV_SEL logits reproduce (neural) - first n texts
        rows.append(row)
        log(f"efficiency {k}: load {row['load_seconds']:.2f}s, p50 {row['latency_batch1_median_ms']:.1f}ms, reload diff {row['reload_max_abs_diff']:.2e}")
    df = pd.DataFrame(rows)
    csv(df, C.METRICS / "cpu_efficiency.csv")
    print(df.to_string())


def figures():
    from toxiscan.model_b import figures as F
    print(json.dumps(F.make_all(), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    steps = {"decide-leader": decide_leader, "decide-weighting": decide_weighting, "decide-e1": decide_e1,
             "postproc": postproc, "p1": p1, "validate": validate, "post": post, "model-a-b": model_a_b,
             "efficiency": efficiency, "figures": figures}
    for st in sys.argv[1:]:
        log(f"--- finalise step {st}")
        steps[st]()
