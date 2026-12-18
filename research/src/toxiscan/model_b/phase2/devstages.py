"""Prompt 2 development stages (training data only: FIT / DEV_SEL / DEV_CAL / OOF). No validation, no test."""
from __future__ import annotations

import hashlib
import json
import shutil
import time

import numpy as np
import pandas as pd

from ...phase2 import postproc as pp
from ...utils import sha256_file
from .. import data as D
from .. import mb_config as C1
from . import cfg as C
from . import dev as V
from . import pert_bn as P
from . import spelldict as S
from .declog import decision, deviation

F4_DIR = C1.MODELS / "mb_banglabert_P2E0_pw-none_s42"
F5_DIR = C1.MODELS / "mb_xlmr_P1E0_pw-none_s42"
F4_DEV_SEL_ML = 0.7148792216775096          # Prompt 1 run log (MB-DEC-6/7), best-global ML F1 on DEV_SEL


def _save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False), encoding="utf-8")


def _csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def _data():
    d = D.load_all()
    D.assert_no_test(d["train"])
    return d


# ===================================================================== dictionaries (training only)
def build_dicts(d):
    return {"fit": S.build(d["fit"][C1.TEXT], d["fit"][C1.PAIR_TEXT]),
            "full": S.build(d["train"][C1.TEXT], d["train"][C1.PAIR_TEXT])}


def stage_dictionary():
    d = _data()
    C.ensure_dirs()
    out = {}
    for k, sd in build_dicts(d).items():
        _csv(pd.DataFrame(sd.records), C.DICTIONARIES / f"{k}_candidates.csv")
        _save_json({"meta": sd.meta, "mapping": sd.mapping, "clusters": sd.clusters}, C.DICTIONARIES / f"{k}_dictionary.json")
        out[k] = sd.meta
    _save_json(out, C.DICTIONARIES / "dictionary_summary.json")
    return out


# ===================================================================== perturbations for DEV_SEL
def rule_hashes():
    import pathlib
    src = pathlib.Path(P.__file__).parent
    return {f: sha256_file(src / f) for f in ("pert_bn.py", "spelldict.py")} | {
        "keyboard_layout": sha256_file(C.PERTURBATIONS / "xkeyboard-config_symbols_bd.txt"),
        "generator_version": P.VERSION, "dictionary_version": S.VERSION}


def stage_perturb_dev():
    d = _data()
    sd = build_dicts(d)["fit"]
    freeze = C.PERTURBATIONS / "rule_freeze.json"
    h = rule_hashes()
    if freeze.exists():
        old = json.loads(freeze.read_text(encoding="utf-8"))
        assert old["hashes"] == h, "perturbation / dictionary rules changed after freeze"
    else:
        _save_json({"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "hashes": h,
                    "note": "frozen before any perturbed-text model comparison"}, freeze)
    pp_ = P.Perturber(sd.counts, sd.clusters)
    ds = d["dev_sel"]
    g = P.generate(ds, pp_)
    u = P.unicode_variants(ds)
    f = pd.DataFrame([P.fmt_variant(t, pid, fam) for pid, t in zip(ds.pair_id, ds[C1.TEXT]) for fam in P.FMT_FAMILIES])
    _csv(g, C.PERTURBATIONS / "dev_sel_perturbations.csv")
    _csv(u, C.PERTURBATIONS / "dev_sel_unicode_variants.csv")
    _csv(f, C.PERTURBATIONS / "dev_sel_fmt_variants.csv")
    st = g.groupby("condition").status.value_counts().unstack(fill_value=0).reset_index()
    _csv(st, C.PERTURBATIONS / "dev_sel_status_counts.csv")
    q = {m: S.quality(sd, ds[C1.TEXT], g[g.condition == c], m) | {"condition": c}
         for m in ("N1", "N2") for c in ("NAT-S2", "SYN-S2", "TYP-S2")}
    qrows = [v | {"key": k} for k, v in q.items()]
    _csv(pd.DataFrame([{"mode": m, "condition": c, **S.quality(sd, ds[C1.TEXT], g[g.condition == c], m)}
                       for m in ("N1", "N2") for c in ("NAT-S2", "SYN-S2", "TYP-S2")]),
         C.DICTIONARIES / "normaliser_quality_dev_sel.csv")
    assert all(u.canonically_equivalent), "U variant not canonically equivalent"
    del qrows
    return {"n_rows": len(g), "status": st.to_dict("records")[:6], "u_equivalent": bool(u.canonically_equivalent.all())}


# ===================================================================== neural selection (R9 / R10 / R11)
def neural_runs():
    led = C.LOGS / "neural_runs.jsonl"
    return [json.loads(l) for l in led.read_text(encoding="utf-8").splitlines() if l.strip()] if led.exists() else []


def stage_r11_rule():
    runs = {r["tag"]: r for r in neural_runs() if r["status"] == "completed"}
    assert {"R9", "R10"} <= set(runs), "R9 and R10 must be complete"
    s9, s10 = runs["R9"]["dev_sel_ml_macro_f1_bestglobal"], runs["R10"]["dev_sel_ml_macro_f1_bestglobal"]
    best_tag = "R10" if s10 > s9 + 0.005 else "R9"
    best = max(s9, s10)
    rule_a = best >= F4_DEV_SEL_ML + C.MARGIN_MEANINGFUL
    spec = {"R9": ("P2", "E0"), "R10": ("PO", "E0")}[best_tag]
    rec = {"id": "MB2-DEC-R11", "rule": "DEV_PROTOCOL s5 R11 rule",
           "inputs": {"F4": F4_DEV_SEL_ML, "R9": s9, "R10": s10, "margin": C.MARGIN_MEANINGFUL},
           "decision": (f"R11a: stability run of {best_tag} ({spec[0]}/{spec[1]}) with seed 17" if rule_a
                        else "R11b: PO + E2 corrected emoji-structure candidate, seed 42"),
           "selected_config": best_tag if rule_a else None,
           "r11_args": [spec[0], spec[1], 17] if rule_a else ["PO", "E2", 42]}
    decision(rec)
    return rec


def candidate():
    """Protocol s6: new BanglaBERT candidate only if the R9/R10 choice beats F4 by >= 0.010."""
    runs = {r["tag"]: r for r in neural_runs() if r["status"] == "completed"}
    s = {t: runs[t]["dev_sel_ml_macro_f1_bestglobal"] for t in ("R9", "R10") if t in runs}
    r11 = runs.get("R11a") or runs.get("R11b")
    if "R11b" in runs:                                    # R11b is a candidate configuration in its own right
        s["R11b"] = runs["R11b"]["dev_sel_ml_macro_f1_bestglobal"]
    best_tag = max(s, key=s.get)
    if "R10" in s and best_tag == "R10" and s["R10"] <= s.get("R9", -1) + 0.005:
        best_tag = "R9"
    adopt = s[best_tag] >= F4_DEV_SEL_ML + C.MARGIN_MEANINGFUL
    return {"adopt_new": adopt, "tag": best_tag if adopt else None, "run": runs[best_tag]["run"] if adopt else None,
            "scores": s, "F4": F4_DEV_SEL_ML, "r11": r11}


# ===================================================================== precision + CPU fp32 recalibration
def stage_precision(which="F4"):
    d = _data()
    bdir = _bundle_dir(which)
    texts = pd.concat([d["dev_sel"][C1.TEXT], d["dev_cal"][C1.TEXT]]).tolist()
    res, logits = {}, {}
    for dev_, prec in (("cpu", "fp32"), ("cuda", "fp32"), ("cuda", "bf16")):
        sc = V.NeuralScorer(bdir, dev_, prec)
        (sb, sm), secs = V.timed(sc.logits, texts)
        logits[(dev_, prec)] = (sb, sm)
        res[f"{dev_}_{prec}_seconds"] = secs
        del sc
    post = _phase1_post(which)
    ref = post.apply(*logits[("cpu", "fp32")])
    for key in (("cuda", "fp32"), ("cuda", "bf16")):
        o = post.apply(*logits[key])
        dp = np.abs(np.concatenate([o[0] - ref[0], (o[1] - ref[1]).ravel()]))
        res[f"{key[0]}_{key[1]}_vs_cpu_fp32"] = {
            "max_abs_dp": float(dp.max()), "mean_abs_dp": float(dp.mean()),
            "binary_decision_changes": int((o[2] != ref[2]).sum()),
            "label_decision_changes": int((o[3] != ref[3]).sum()), "n_texts": len(texts)}
    g = res["cuda_fp32_vs_cpu_fp32"]
    res["gpu_fp32_allowed_for_development"] = g["max_abs_dp"] <= 1e-4 and g["binary_decision_changes"] == 0 \
        and g["label_decision_changes"] == 0
    res["note"] = "all three precisions are passed through the same frozen calibrator/thresholds of the named bundle"
    _save_json(res, C.METRICS / f"precision_comparison_{which}.json")
    return res


def _bundle_dir(which):
    rb = C.MODELS / which
    if (rb / "WEIGHTS_REFERENCE.txt").exists():          # recalibrated phase2 bundle -> its source weights
        return C.ROOT / json.loads((rb / "model_config.json").read_text(encoding="utf-8"))["source_bundle"]
    if which == "F4":
        return F4_DIR
    if which == "F5":
        return F5_DIR
    return C.MODELS / which


def _phase1_post(which):
    b = C.MODELS / which if (C.MODELS / which / "WEIGHTS_REFERENCE.txt").exists() else _bundle_dir(which)
    if (b / "calibration.json").exists():
        return V.Post({"calibrator": json.loads((b / "calibration.json").read_text(encoding="utf-8")),
                       "thresholds": json.loads((b / "thresholds.json").read_text(encoding="utf-8"))})
    # a Prompt 2 run has no calibrator yet: fit one on DEV_CAL GPU-bf16 logits only for the comparison
    d = _data()
    sc = V.NeuralScorer(b, "cuda", "bf16")
    return V.Post.fit(sc, d["dev_cal"])


def stage_recalibrate(which, out_name):
    """CPU-fp32 temperature + thresholds on DEV_CAL (4 cross-fit parts) -> versioned bundle in phase2/models.
    Weights are NOT duplicated here: the bundle references the source weights by path + SHA-256 (the export copies)."""
    d = _data()
    src = _bundle_dir(which)
    sc = V.NeuralScorer(src, "cpu", "fp32")
    post = V.Post.fit(sc, d["dev_cal"])
    ds = d["dev_sel"]
    m = V.metrics(ds, V.predict(sc, post, ds[C1.TEXT]))
    out = C.MODELS / out_name
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "model_config.json").read_text(encoding="utf-8"))
    cfg.update({"model_version": out_name, "score_type": "logit", "calibration_precision": "cpu_fp32",
                "calibration_data": "DEV_CAL (717), temperature scaling, thresholds chosen on DEV_CAL, 4 group-disjoint cross-fit parts",
                "source_bundle": str(src.relative_to(C.ROOT)), "weights_sha256": sha256_file(src / "model.safetensors")})
    _save_json(cfg, out / "model_config.json")
    _save_json(post.res["calibrator"], out / "calibration.json")
    _save_json(post.res["thresholds"], out / "thresholds.json")
    _save_json({k: v for k, v in post.res.items() if k not in ("calibrator", "thresholds")}, out / "postproc_estimates.json")
    for sub in ("encoder_config", "tokenizer"):
        if not (out / sub).exists():
            shutil.copytree(src / sub, out / sub)
    (out / "WEIGHTS_REFERENCE.txt").write_text(
        f"model.safetensors is not duplicated. Source: {cfg['source_bundle']}/model.safetensors\nSHA-256: {cfg['weights_sha256']}\n",
        encoding="utf-8")
    row = {"bundle": out_name, "source": which, "dev_sel_binary_macro_f1": m["binary_macro_f1"],
           "dev_sel_ml_macro_f1": m["ml_macro_f1"], "dev_sel_binary_ece": m["binary_ece"],
           "dev_sel_ml_macro_ece": m["ml_macro_ece"],
           "dev_cal_cf_tuned_ml_macro_f1": post.res["development_estimates"]["crossfit_tuned_ml_macro_f1"],
           "dev_cal_cf_binary_ece": post.res["development_estimates"]["crossfit_calibrated"]["binary_ece"],
           "t_binary": post.res["calibrator"]["t_binary"], "t_multilabel": post.res["calibrator"]["t_multilabel_shared"]}
    _save_json(row, C.METRICS / f"recalibration_{out_name}.json")
    return row


def load_neural(bundle_name, device="cuda", precision="fp32"):
    """Recalibrated phase2 bundle: weights from the referenced source bundle, calibrator from phase2."""
    b = C.MODELS / bundle_name
    cfg = json.loads((b / "model_config.json").read_text(encoding="utf-8"))
    src = C.ROOT / cfg["source_bundle"]
    assert sha256_file(src / "model.safetensors") == cfg["weights_sha256"]
    sc = V.NeuralScorer(src, device, precision)
    post = V.Post({"calibrator": json.loads((b / "calibration.json").read_text(encoding="utf-8")),
                   "thresholds": json.loads((b / "thresholds.json").read_text(encoding="utf-8"))})
    sc.name = bundle_name
    return sc, post


# ===================================================================== classical development models
def b2b_fit(d, texts_fit=None, texts_cal=None, name="B2b_fit", spec=V.B2B_SPEC):
    sc = V.ClassicalScorer.fit(d["fit"], spec, name, texts_fit)
    post = V.Post.fit(sc, d["dev_cal"], texts_cal)
    return sc, post


def _hash_df(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:16]


# ===================================================================== DEV_SEL robustness (A/B/C/D)
def _pert_frames():
    g = pd.read_csv(C.PERTURBATIONS / "dev_sel_perturbations.csv", keep_default_na=False)
    u = pd.read_csv(C.PERTURBATIONS / "dev_sel_unicode_variants.csv", keep_default_na=False)
    f = pd.read_csv(C.PERTURBATIONS / "dev_sel_fmt_variants.csv", keep_default_na=False)
    return g, u, f


def _model(d, name, device="cuda"):
    if name == "B2b_fit":
        return b2b_fit(d)
    if name == "B3_fit":
        return b2b_fit(d, name="B3_fit", spec=V.B3_SPEC)
    return load_neural(name, device, "fp32")


def stage_dev_robust(name, device="cuda"):
    d = _data()
    ds = d["dev_sel"]
    sd = build_dicts(d)["fit"]
    sc, post = _model(d, name, device)
    norms = {"N1": lambda ts: sd.normalise_many(ts, "N1"), "N2": lambda ts: sd.normalise_many(ts, "N2")}
    g, u, f = _pert_frames()
    t0 = time.time()
    tab, _ = V.robustness_table(name, sc, post, ds, g, norms)
    tu, _ = V.robustness_table(name, sc, post, ds, pd.concat([u, f], ignore_index=True))
    clean = V.metrics(ds, V.predict(sc, post, ds[C1.TEXT]))
    out = pd.concat([tab, tu], ignore_index=True)
    _csv(out, C.METRICS / f"dev_robustness__{name}.csv")
    _save_json(clean, C.METRICS / f"dev_clean__{name}.json")
    return {"model": name, "seconds": round(time.time() - t0, 1), "clean_ml": clean["ml_macro_f1"],
            "clean_bin": clean["binary_macro_f1"],
            "key": out[out.condition.isin(["SYN-S2", "TYP-S2", "NAT-S2", "U-NFD", "U-PRECOMPOSED"])][
                ["condition", "normaliser", "n_eligible", "ml_absolute_degradation", "ml_normalisation_recovery",
                 "ml_clean_text_cost"]].round(4).to_dict("records")}


# ===================================================================== classical experiments E (B2b_N) and F (B2b_aug)
def augment(df, sd, salt="aug"):
    """One seeded SYN-or-TYP S2 variant per eligible comment (group alternates by a hash of pair_id)."""
    pert = P.Perturber(sd.counts, sd.clusters)
    rows = []
    for _, r in df.iterrows():
        grp = "SYN" if int(hashlib.sha256(f"{r.pair_id}|{salt}".encode()).hexdigest(), 16) % 2 == 0 else "TYP"
        rec = pert.perturb(r[C1.TEXT], f"{r.pair_id}|{salt}", grp, "S2")
        if rec["status"] != "unchanged":
            rows.append(r.to_dict() | {C1.TEXT: rec["perturbed"], "pair_id": f"{r.pair_id}__aug", "aug_group": grp})
    return pd.DataFrame(rows)


def _fit_score(tr_df, va_texts, spec=V.B2B_SPEC):
    sc = V.ClassicalScorer.fit(tr_df, spec, "tmp")
    return sc.logits(va_texts)


def oof(train, variant, mode="N2"):
    """Group 5-fold OOF raw scores for variant in {base, E, F}; dictionaries/augmentation fitted inside each fold."""
    from ... import baselines as bsA
    folds = bsA.cv_folds(train)
    sb = np.zeros(len(train))
    sm = np.zeros((len(train), len(C1.LABELS)))
    audit = []
    for k in range(5):
        tr, va = train[folds != k].reset_index(drop=True), train[folds == k].reset_index(drop=True)
        va_t = list(va[C1.TEXT])
        if variant in ("E", "F"):
            sd = S.build(tr[C1.TEXT], tr[C1.PAIR_TEXT])
        if variant == "E":
            tr = tr.assign(**{C1.TEXT: sd.normalise_many(list(tr[C1.TEXT]), mode)})
            va_t = sd.normalise_many(va_t, mode)
        elif variant == "F":
            aug = augment(tr, sd)
            dup = set(aug[C1.TEXT]) & set(va[C1.TEXT])
            audit.append({"fold": k, "n_train": len(tr), "n_aug": len(aug), "aug_equal_to_val_fold_text": len(dup)})
            tr = pd.concat([tr, aug[tr.columns]], ignore_index=True)
        b, m = _fit_score(tr, va_t)
        idx = np.flatnonzero(folds == k)
        sb[idx], sm[idx] = b, m
    res = pp.assess_and_fit(sb, train[C1.BINARY].values, sm, train[C1.LABELS].values, folds, "platt", "log_odds")
    est = res["development_estimates"]
    return {"variant": variant, "mode": mode if variant == "E" else None,
            "oof_cf_tuned_ml_macro_f1": est["crossfit_tuned_ml_macro_f1"],
            "oof_cf_tuned_binary_macro_f1": est["crossfit_tuned_binary_macro_f1"], "fold_audit": audit}


def stage_classical_ef():
    d = _data()
    train, ds = d["train"], d["dev_sel"]
    sd_fit = build_dicts(d)["fit"]
    rob = pd.read_csv(C.METRICS / "dev_robustness__B2b_fit.csv")
    base = rob[rob.normaliser == "none"].set_index("condition")
    trig = {c: float(base.loc[c, "ml_absolute_degradation"]) for c in ("SYN-S2", "TYP-S2")}
    run_f = any(v >= C.MARGIN_MEANINGFUL for v in trig.values())
    decision({"id": "MB2-DEC-F-trigger", "rule": "DEV_PROTOCOL s10 F trigger (B2b_fit degradation >= 0.010 on SYN-S2 or TYP-S2)",
              "inputs": trig, "decision": "run F" if run_f else "do not run F"})
    t0 = time.time()
    oofs = [oof(train, "base"), oof(train, "E", "N1"), oof(train, "E", "N2")] + ([oof(train, "F")] if run_f else [])
    b0 = oofs[0]
    for o in oofs:
        o["oof_clean_cost_ml"] = b0["oof_cf_tuned_ml_macro_f1"] - o["oof_cf_tuned_ml_macro_f1"]
        o["oof_clean_cost_bin"] = b0["oof_cf_tuned_binary_macro_f1"] - o["oof_cf_tuned_binary_macro_f1"]
    # ---- DEV_SEL robustness: FIT-trained variants, DEV_CAL calibration, DEV_SEL perturbations
    g, _, _ = _pert_frames()
    lab = ds.set_index("pair_id")
    sc0, post0 = b2b_fit(d)
    models = {}
    for mode in ("N1", "N2"):
        fn = (lambda m: (lambda ts: sd_fit.normalise_many(list(ts), m)))(mode)
        sc = V.ClassicalScorer.fit(d["fit"], V.B2B_SPEC, f"B2b_{mode}", fn(d["fit"][C1.TEXT]))
        post = V.Post.fit(sc, d["dev_cal"], fn(d["dev_cal"][C1.TEXT]))
        models[f"E_{mode}"] = (sc, post, fn)
    aug_meta = None
    if run_f:
        aug = augment(d["fit"], sd_fit)
        fit_aug = pd.concat([d["fit"], aug[d["fit"].columns]], ignore_index=True)
        aug_meta = {"n_fit": len(d["fit"]), "n_aug": len(aug), "aug_groups": aug.aug_group.value_counts().to_dict(),
                    "label_prevalence_fit": d["fit"][C1.LABELS].mean().round(4).to_dict(),
                    "label_prevalence_aug": aug[C1.LABELS].mean().round(4).to_dict(),
                    "aug_text_equal_to_dev_text": int(len(set(aug[C1.TEXT]) & set(ds[C1.TEXT]) | set(aug[C1.TEXT]) & set(d["dev_cal"][C1.TEXT])))}
        sc = V.ClassicalScorer.fit(fit_aug, V.B2B_SPEC, "B2b_aug")
        models["F"] = (sc, V.Post.fit(sc, d["dev_cal"]), lambda ts: list(ts))
    rows = []
    for cond in ("SYN-S1", "SYN-S2", "SYN-S3", "TYP-S1", "TYP-S2", "TYP-S3", "NAT-S2"):
        gg = g[(g.condition == cond) & (g.status != "unchanged")]
        if len(gg) < 30:
            rows.append({"condition": cond, "n_eligible": len(gg), "estimable": False})
            continue
        sub = lab.loc[gg.pair_id].reset_index()
        fA = V.metrics(sub, V.predict(sc0, post0, gg.original))["ml_macro_f1"]
        fB = V.metrics(sub, V.predict(sc0, post0, gg.perturbed))["ml_macro_f1"]
        r = {"condition": cond, "n_eligible": len(gg), "estimable": True, "B2b_fit_clean_ml": fA, "B2b_fit_pert_ml": fB}
        for k, (sc, post, fn) in models.items():
            ca = V.metrics(sub, V.predict(sc, post, fn(gg.original)))["ml_macro_f1"]
            cb = V.metrics(sub, V.predict(sc, post, fn(gg.perturbed)))["ml_macro_f1"]
            r.update({f"{k}_clean_ml": ca, f"{k}_pert_ml": cb, f"{k}_gain_vs_B2b_fit_pert": cb - fB,
                      f"{k}_devsel_clean_cost": fA - ca})
        rows.append(r)
    tab = pd.DataFrame(rows)
    _csv(tab, C.METRICS / "classical_EF_dev_sel.csv")
    _csv(pd.DataFrame([{k: v for k, v in o.items() if k != "fold_audit"} for o in oofs]), C.METRICS / "classical_EF_oof.csv")
    t2 = tab.set_index("condition")
    adopt = {}
    for k, o in (("E_N1", oofs[1]), ("E_N2", oofs[2])) + ((("F", oofs[3]),) if run_f else ()):
        gain = max(t2.loc["SYN-S2", f"{k}_gain_vs_B2b_fit_pert"], t2.loc["TYP-S2", f"{k}_gain_vs_B2b_fit_pert"])
        adopt[k] = {"max_gain_syn_typ_s2": float(gain), "oof_clean_cost_ml": float(o["oof_clean_cost_ml"]),
                    "adopted_as_validation_candidate": bool(gain >= C.MARGIN_MEANINGFUL and o["oof_clean_cost_ml"] <= C.MARGIN_NEGLIGIBLE)}
    decision({"id": "MB2-DEC-EF", "rule": "DEV_PROTOCOL s10 adoption (gain >= 0.010 on SYN-S2 or TYP-S2 AND OOF clean cost <= 0.005)",
              "inputs": adopt, "decision": {k: v["adopted_as_validation_candidate"] for k, v in adopt.items()},
              "disclosure": "SYN gains of E_N2 and F are generator-matched (optimistic); NAT not estimable (n<30)"})
    out = {"trigger": trig, "oof": oofs, "adopt": adopt, "aug": aug_meta, "seconds": round(time.time() - t0, 1)}
    _save_json(out, C.METRICS / "classical_EF_summary.json")
    return out


# ===================================================================== external overlap audit (no scoring)
def stage_external_overlap():
    from . import external as X
    d = _data()
    internal = list(d["train"][C1.TEXT].astype(str)) + list(d["val"][C1.TEXT].astype(str))   # texts only, no labels
    out = {}
    for name, ext in (("boc", X.load_boc()), ("karim", X.load_karim())):
        ov = X.overlap(ext, internal)
        _csv(ov, C.EXTERNAL / f"overlap_{name}.csv")
        rate = float(ov.any_overlap.mean())
        out[name] = {"n": len(ext), "exact": int(ov.exact_overlap.sum()), "normalised": int(ov.normalised_overlap.sum()),
                     "near_duplicate": int(ov.near_duplicate.sum()), "any": int(ov.any_overlap.sum()),
                     "any_rate": rate, "decision": "defer_to_coordinated_evaluation" if rate > 0.01 else "score_now_after_removing_overlap",
                     "cosine_p99": float(np.percentile(ov.max_char_tfidf_cosine, 99))}
    out["internal_texts"] = "shared-split train (7,092) + validation (1,532) text_bangla; test never read"
    _save_json(out, C.EXTERNAL / "overlap_audit.json")
    decision({"id": "MB2-DEC-ext-overlap", "rule": "DEV_PROTOCOL s13 (defer if > 1% overlap)",
              "inputs": {k: v["any_rate"] for k, v in out.items() if isinstance(v, dict)},
              "decision": {k: v["decision"] for k, v in out.items() if isinstance(v, dict)}})
    return out


# ===================================================================== human-review sheets + fresh-data templates
def stage_sheets():
    from . import sheets as SH
    d = _data()
    g, _, _ = _pert_frames()
    C.REVIEW.mkdir(parents=True, exist_ok=True)
    C.FRESH.mkdir(parents=True, exist_ok=True)
    ps = SH.perturbation_sheet(g)
    ls_ = SH.label_sheet(d["dev_sel"])
    cf = pd.read_csv(C1.DIAGNOSTICS / "counterfactual_set_bangla.csv", keep_default_na=False)
    cs = SH.counterfactual_sheet(cf)
    for df, n in ((ps, "perturbation_review_sheet.csv"), (ls_, "troll_loathe_insult_sheet.csv"),
                  (cs, "counterfactual_review_sheet.csv")):
        df.to_csv(C.REVIEW / n, index=False, encoding="utf-8-sig")
    (C.REVIEW / "REVIEW_INSTRUCTIONS.md").write_text(SH.INSTRUCTIONS, encoding="utf-8")
    com, ann = SH.fresh_templates()
    com.to_csv(C.FRESH / "fresh_comments_template.csv", index=False, encoding="utf-8-sig")
    ann.to_csv(C.FRESH / "fresh_annotations_template.csv", index=False, encoding="utf-8-sig")
    (C.FRESH / "README.md").write_text(SH.FRESH_README, encoding="utf-8")
    return {"perturbation_pairs": len(ps), "by_condition": ps.condition.value_counts().to_dict(),
            "troll_loathe_insult": len(ls_), "counterfactual": len(cs), "status": "pending_human_review"}
