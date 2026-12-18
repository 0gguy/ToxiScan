"""Prompt 2 validation batch: final classical bundle, freeze, ONE scoring batch under a new append-only ledger,
group bootstrap (2,000) + 21-block sensitivity, Holm-corrected primary comparisons P1-P6. Never touches test."""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd

from ...phase2 import postproc as pp
from ...phase3 import robust as R
from ...utils import sha256_file
from .. import mb_config as C1
from . import cfg as C
from . import dev as V
from . import devstages as DS
from . import pert_bn as P
from . import spelldict as S
from .declog import decision

LEDGER = C.LOGS / "validation_ledger_prompt2.jsonl"
FREEZE = C.CONFIGS / "validation_batch_freeze.json"
PRIMARY = {"R9c": "neural", "F4c": "neural", "F5c": "neural", "F1_B2bcal": "classical", "B2b_aug": "classical"}
DIAGNOSTIC = {"B3cal": "classical", "B4cal": "classical"}


# ============================================================================ final B2b_aug (full train)
def stage_b2b_aug_final():
    from ... import baselines as bsA
    d = DS._data()
    train = d["train"]
    folds = bsA.cv_folds(train)
    sb = np.zeros(len(train))
    sm = np.zeros((len(train), len(C1.LABELS)))
    for k in range(5):
        tr, va = train[folds != k].reset_index(drop=True), train[folds == k].reset_index(drop=True)
        sd = S.build(tr[C1.TEXT], tr[C1.PAIR_TEXT])
        aug = DS.augment(tr, sd)
        b, m = DS._fit_score(pd.concat([tr, aug[tr.columns]], ignore_index=True), list(va[C1.TEXT]))
        sb[folds == k], sm[folds == k] = b, m
    res = pp.assess_and_fit(sb, train[C1.BINARY].values, sm, train[C1.LABELS].values, folds, "platt", "log_odds")
    sd_full = S.build(train[C1.TEXT], train[C1.PAIR_TEXT])
    aug = DS.augment(train, sd_full)
    full = pd.concat([train, aug[train.columns]], ignore_index=True)
    sc = V.ClassicalScorer.fit(full, V.B2B_SPEC, "B2b_aug")
    out = C.MODELS / "B2b_aug"
    out.mkdir(parents=True, exist_ok=True)
    for t, p in sc.pipes.items():
        joblib.dump(p, out / f"{t}.joblib", compress=3)
    DS._save_json(res["calibrator"], out / "calibration.json")
    DS._save_json(res["thresholds"], out / "thresholds.json")
    DS._save_json({"arch": "classical", "family": "B2b", "description": "char 2-5 TF-IDF + LR, trained on training + one seeded SYN/TYP variant per comment",
                   "score_type": "log_odds", "labels": C1.LABELS, "binary_target": C1.BINARY, "text_input": C1.TEXT,
                   "preprocessing": "P1", "emoji": "E2", "hyperparameters": {"binary": V.B2B_SPEC["binary"], "multilabel": V.B2B_SPEC["multilabel"]},
                   "fitting_data": f"training partition (7,092) + {len(aug)} augmented variants (full-train dictionary for the collision rule)",
                   "calibration_data": "out-of-fold scores, 5 group folds, augmentation generated inside each fold",
                   "generator_version": P.VERSION, "model_version": "modelB-B2b_aug", "split_fingerprint": C1.SPLIT_FINGERPRINT},
                  out / "model_config.json")
    est = res["development_estimates"]
    return {"n_aug": len(aug), "oof_cf_tuned_ml_macro_f1": est["crossfit_tuned_ml_macro_f1"],
            "oof_cf_tuned_binary_macro_f1": est["crossfit_tuned_binary_macro_f1"]}


# ============================================================================ loading candidates
def _classical(bdir):
    cfg = json.loads((bdir / "model_config.json").read_text(encoding="utf-8"))
    pipes = {t: joblib.load(bdir / f"{t}.joblib") for t in ("binary", "multilabel")}
    spec = {"family": cfg["family"], "prep": cfg["preprocessing"], "emoji": cfg["emoji"]}
    sc = V.ClassicalScorer(pipes, spec, bdir.name)
    sc.score_type = cfg.get("score_type", "log_odds")
    post = V.Post({"calibrator": json.loads((bdir / "calibration.json").read_text(encoding="utf-8")),
                   "thresholds": json.loads((bdir / "thresholds.json").read_text(encoding="utf-8"))})
    return sc, post


CAND_DIRS = {"R9c": C.MODELS / "R9c", "F4c": C.MODELS / "F4c", "F5c": C.MODELS / "F5c",
             "F1_B2bcal": C1.MODELS / "modelB_B2bcal", "B2b_aug": C.MODELS / "B2b_aug",
             "B3cal": C1.MODELS / "modelB_B3cal", "B4cal": C1.MODELS / "modelB_B4cal"}


def load(name, device="cuda"):
    if name in ("R9c", "F4c", "F5c"):
        return DS.load_neural(name, device, "fp32")
    return _classical(CAND_DIRS[name])


def _bundle_hashes(name):
    b = CAND_DIRS[name]
    h = {p.relative_to(b).as_posix(): sha256_file(p) for p in sorted(b.rglob("*")) if p.is_file() and p.suffix in (".json", ".joblib", ".safetensors", ".txt")}
    if (b / "WEIGHTS_REFERENCE.txt").exists():
        h["referenced_weights_sha256"] = json.loads((b / "model_config.json").read_text(encoding="utf-8"))["weights_sha256"]
    return h


# ============================================================================ freeze
def stage_validation_freeze():
    if LEDGER.exists():
        raise SystemExit("validation ledger exists: the Prompt 2 batch has already been run")
    d = DS._data()
    sd_full = S.build(d["train"][C1.TEXT], d["train"][C1.PAIR_TEXT])
    dj = json.dumps({"mapping": sd_full.mapping, "clusters": sd_full.clusters}, sort_keys=True, ensure_ascii=False)
    import hashlib
    frz = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "primary_candidates": PRIMARY, "diagnostics": DIAGNOSTIC,
           "bundles": {n: _bundle_hashes(n) for n in {**PRIMARY, **DIAGNOSTIC}},
           "perturbation_rules": DS.rule_hashes(), "full_train_dictionary_sha256": hashlib.sha256(dj.encode()).hexdigest(),
           "selected_normaliser": "N1 (advisory)", "conditions": "clean; U-NFD/U-PRECOMPOSED/U-NFC; FMT x5; NAT/SYN/TYP x S1-S3; each family at S2; N1-normalised C/D for SYN-S2 and TYP-S2",
           "primary_comparisons": {
               "P1": "relative SYN-S2 ML degradation R9c vs F1_B2bcal", "P2": "relative SYN-S2 ML degradation R9c vs F5c",
               "P3": "R9c N1 recovery on SYN-S2", "P4": "F1_B2bcal N1 recovery on SYN-S2",
               "P5": "B2b_aug - F1_B2bcal ML F1 on SYN-S2 perturbed", "P6": "clean ML F1 R9c - F4c"},
           "bootstrap": {"n_boot": C.N_BOOT, "seed": C.SEED, "cluster": "group_id", "block_sensitivity": "source_row // 500"},
           "neural_precision": "GPU fp32 (allowed: max |dp| <= 2.1e-5, 0 decision changes vs CPU fp32 on DEV)",
           "split_fingerprint": C1.SPLIT_FINGERPRINT}
    DS._save_json(frz, FREEZE)
    return {"frozen": True, "n_bundles": len(frz["bundles"])}


# ============================================================================ the one batch
def _check_freeze():
    frz = json.loads(FREEZE.read_text(encoding="utf-8"))
    for n, h in frz["bundles"].items():
        assert _bundle_hashes(n) == h, f"bundle {n} changed after freeze"
    assert DS.rule_hashes() == frz["perturbation_rules"], "perturbation rules changed after freeze"
    return frz


def _ledger(rec):
    prev = LEDGER.read_text(encoding="utf-8").splitlines() if LEDGER.exists() else []
    import hashlib
    rec["prev_sha256"] = hashlib.sha256(prev[-1].encode()).hexdigest() if prev else None
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def stage_validation_batch():
    if LEDGER.exists():
        raise SystemExit("REFUSED: the Prompt 2 validation batch has already been run (ledger exists)")
    frz = _check_freeze()
    d = DS._data()
    val = d["val"].reset_index(drop=True)
    _ledger({"event": "start", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "n_val": len(val),
             "freeze_sha256": sha256_file(FREEZE)})
    sd = S.build(d["train"][C1.TEXT], d["train"][C1.PAIR_TEXT])
    g = P.generate(val, P.Perturber(sd.counts, sd.clusters))
    u = P.unicode_variants(val)
    f = pd.DataFrame([P.fmt_variant(t, pid, fam) for pid, t in zip(val.pair_id, val[C1.TEXT]) for fam in P.FMT_FAMILIES])
    pert = pd.concat([g, u, f], ignore_index=True)
    DS._csv(pert, C.PERTURBATIONS / "validation_perturbations.csv")
    n1 = lambda ts: sd.normalise_many(list(ts), "N1")  # noqa: E731
    preds = {}
    t0 = time.time()
    for name in list(PRIMARY) + list(DIAGNOSTIC):
        sc, post = load(name)
        preds[(name, "clean")] = V.predict(sc, post, val[C1.TEXT])
        if name in DIAGNOSTIC:
            conds = ["SYN-S2", "TYP-S2"]
        else:
            conds = list(pert.condition.unique())
        for cond in conds:
            gg = pert[(pert.condition == cond) & (pert.status != "unchanged")]
            if len(gg) == 0:
                continue
            preds[(name, cond, "A")] = (list(gg.pair_id), V.predict(sc, post, gg.original))
            preds[(name, cond, "B")] = (list(gg.pair_id), V.predict(sc, post, gg.perturbed))
            if cond in ("SYN-S2", "TYP-S2") and name in PRIMARY:
                preds[(name, cond, "C")] = (list(gg.pair_id), V.predict(sc, post, n1(gg.original)))
                preds[(name, cond, "D")] = (list(gg.pair_id), V.predict(sc, post, n1(gg.perturbed)))
        del sc
    secs = time.time() - t0
    joblib.dump(preds, C.PREDICTIONS / "validation_batch_predictions.joblib", compress=3)
    _ledger({"event": "scored", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(secs, 1),
             "n_prediction_sets": len(preds)})
    out = analyse(val, pert, preds, frz)
    _ledger({"event": "complete", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
    return out


# ============================================================================ analysis (pure function of stored predictions)
def analyse(val, pert, preds, frz=None):
    lab = val.set_index("pair_id")
    yb, Y = val[C1.BINARY].values, val[C1.LABELS].values
    rows = []
    names = sorted({k[0] for k in preds})
    for n in names:
        m = V.metrics(val, preds[(n, "clean")])
        rows.append({"model": n, "role": "primary" if n in PRIMARY else "diagnostic", **m})
    clean = pd.DataFrame(rows)
    DS._csv(clean, C.METRICS / "validation_clean_metrics.csv")
    rrows = []
    for (n, cond, part), (pids, o) in [(k, v) for k, v in preds.items() if len(k) == 3 and k[2] == "A"]:
        pidsB, oB = preds[(n, cond, "B")]
        sub = lab.loc[pids].reset_index()
        fa, fb = V.metrics(sub, o), V.metrics(sub, oB)
        r = {"model": n, "condition": cond, "n_eligible": len(pids), "A_ml_macro_f1": fa["ml_macro_f1"], "B_ml_macro_f1": fb["ml_macro_f1"],
             "A_binary_macro_f1": fa["binary_macro_f1"], "B_binary_macro_f1": fb["binary_macro_f1"], **V._rob(fa, fb),
             **R.change_metrics(sub[C1.BINARY].values, o[0], oB[0], o[2], oB[2], o[3], oB[3], sub[C1.LABELS].values)}
        if (n, cond, "D") in preds:
            fc, fd = V.metrics(sub, preds[(n, cond, "C")][1]), V.metrics(sub, preds[(n, cond, "D")][1])
            r.update({"C_ml_macro_f1": fc["ml_macro_f1"], "D_ml_macro_f1": fd["ml_macro_f1"],
                      **{f"N1_{k}": v for k, v in V._rob(fa, fb, fc, fd).items()}})
        rrows.append(r)
    rob = pd.DataFrame(rrows)
    DS._csv(rob, C.METRICS / "validation_robustness.csv")
    # ---- bootstrap (group clusters) + 21-block sensitivity for the primary comparisons
    cmp_ = primary_comparisons(val, preds)
    DS._csv(cmp_, C.METRICS / "validation_primary_comparisons.csv")
    cis = model_cis(val, preds)
    DS._csv(cis, C.METRICS / "validation_bootstrap_cis.csv")
    return {"clean": clean[["model", "binary_macro_f1", "ml_macro_f1", "binary_ece", "ml_macro_ece"]].round(4).to_dict("records"),
            "primary": cmp_[["id", "estimate", "ci_low", "ci_high", "p_two_sided", "p_holm"]].round(4).to_dict("records")}


def _cohort(val, pids):
    idx = pd.Index(val.pair_id).get_indexer(pids)
    assert (idx >= 0).all()
    return idx


def _boot_rel_deg(W, Y, Da, Db):
    fa, fb = R.boot_ml_macro_f1(W, Y, Da), R.boot_ml_macro_f1(W, Y, Db)
    return (fa - fb) / np.where(fa > 0, fa, 1)


def primary_comparisons(val, preds):
    Yall = val[C1.LABELS].values
    groups, blocks = val.group_id.values, val.source_row.values // 500
    specs = []

    def syn(n, part):
        pids, o = preds[(n, "SYN-S2", part)]
        return _cohort(val, pids), o[3]

    # P1/P2: relative degradation differences (candidate minus comparator), on the shared SYN-S2 cohort
    for pid_, other in (("P1", "F1_B2bcal"), ("P2", "F5c")):
        ia, Da = syn("R9c", "A")
        _, Db = syn("R9c", "B")
        ib, Oa = syn(other, "A")
        _, Ob = syn(other, "B")
        assert (ia == ib).all()
        specs.append((pid_, ia, lambda W, Y, Da=Da, Db=Db, Oa=Oa, Ob=Ob: _boot_rel_deg(W, Y, Da, Db) - _boot_rel_deg(W, Y, Oa, Ob)))
    for pid_, n in (("P3", "R9c"), ("P4", "F1_B2bcal")):
        i, Db = syn(n, "B")
        _, Dd = syn(n, "D")
        specs.append((pid_, i, lambda W, Y, Db=Db, Dd=Dd: R.boot_ml_macro_f1(W, Y, Dd) - R.boot_ml_macro_f1(W, Y, Db)))
    i, Aug = syn("B2b_aug", "B")
    _, Bas = syn("F1_B2bcal", "B")
    specs.append(("P5", i, lambda W, Y, Aug=Aug, Bas=Bas: R.boot_ml_macro_f1(W, Y, Aug) - R.boot_ml_macro_f1(W, Y, Bas)))
    allidx = np.arange(len(val))
    Rc, Fc = preds[("R9c", "clean")][3], preds[("F4c", "clean")][3]
    specs.append(("P6", allidx, lambda W, Y, Rc=Rc, Fc=Fc: R.boot_ml_macro_f1(W, Y, Rc) - R.boot_ml_macro_f1(W, Y, Fc)))
    rows = []
    for pid_, idx, fn in specs:
        Y = Yall[idx]
        one = np.ones((1, len(idx)))
        est = float(fn(one, Y)[0])
        W = R.boot_weights(len(idx), C.N_BOOT, C.SEED, clusters=groups[idx])
        dist = fn(W, Y)
        Wb = R.boot_weights(len(idx), C.N_BOOT, C.SEED, clusters=blocks[idx])
        distb = fn(Wb, Y)
        lo, hi = R.ci(dist)
        blo, bhi = R.ci(distb)
        rows.append({"id": pid_, "n": len(idx), "n_groups": int(len(set(groups[idx]))), "estimate": est, "ci_low": lo, "ci_high": hi,
                     "p_two_sided": float(min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean()))),
                     "block_ci_low": blo, "block_ci_high": bhi, "n_blocks": int(len(set(blocks[idx])))})
    df = pd.DataFrame(rows)
    df["p_holm"] = df.id.map(R.holm(dict(zip(df.id, df.p_two_sided))))
    return df


def model_cis(val, preds):
    yb, Y = val[C1.BINARY].values, val[C1.LABELS].values
    W = R.boot_weights(len(val), C.N_BOOT, C.SEED, clusters=val.group_id.values)
    rows = []
    for (n, *rest), v in preds.items():
        if rest != ["clean"]:
            continue
        b = R.boot_binary_macro_f1(W, yb, v[2])
        m = R.boot_ml_macro_f1(W, Y, v[3])
        rows.append({"model": n, "binary_macro_f1_ci_low": R.ci(b)[0], "binary_macro_f1_ci_high": R.ci(b)[1],
                     "ml_macro_f1_ci_low": R.ci(m)[0], "ml_macro_f1_ci_high": R.ci(m)[1]})
    return pd.DataFrame(rows)


__all__ = ["stage_b2b_aug_final", "stage_validation_freeze", "stage_validation_batch", "decision"]
