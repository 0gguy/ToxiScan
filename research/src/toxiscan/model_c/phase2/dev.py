"""Development experiments on DEV_SEL with FIT-only classical references (protocol section 10).

REF      C3 recipe (Prompt 1 vectoriser/classifier/hyper-parameters) fitted on FIT raw text; Platt + thresholds on DEV_CAL.
REF+N1i  REF with script-aware N1 applied at inference only (calibration from raw DEV_CAL).
E        C3 recipe fitted on N1-normalised FIT text (FIT dictionaries), calibrated on N1 DEV_CAL, N1 at inference.
F        FIT + at most one seeded SYN/TYP S1/S2 variant per eligible FIT instance (both scripts).
F_dup    FIT + the same instances duplicated verbatim (matched-exposure control; imperfect for TF-IDF).
All evaluated on DEV_SEL clean and on every perturbation cohort (eligible pairs only, per script).
No validation or test data are touched. FIT-only references are DIAGNOSTIC (not deployment candidates).
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pandas as pd

from ...model_b.phase2 import pert_bn as PB
from ...phase3 import dictionary as DA
from ...phase3 import perturb as PA
from .. import data as D
from .. import postcal as PC
from ..metrics import fast_macro_f1
from ..scoring import ClassicalScorer, Post
from . import cfg as C
from . import declog as L
from . import norm as NZ
from .io import csv, save_json
from .pert import load as load_pert

SALT = "mc2-aug"


def c3_spec() -> dict:
    sel = json.loads((C.P1 / "configs" / "classical_selection.json").read_text(encoding="utf-8"))
    return {"family": "C3", "hp": {t: tuple(sel["selected"]["C3"][t]) for t in ("binary", "multilabel")},
            "prep": sel["prep"][0], "emoji": sel["prep"][1]}


def fit_scorer(df: pd.DataFrame, texts=None, spec=None):
    spec = spec or c3_spec()
    texts = df.text.tolist() if texts is None else texts
    return ClassicalScorer.fit(texts, df[C.BINARY].values, df[C.LABELS].values, spec["family"], spec["hp"], spec["prep"], spec["emoji"])


def calibrate(sc, dcal: pd.DataFrame, texts, d) -> Post:
    sb, sm, _ = sc.logits(texts)
    parts = PC.dev_cal_parts(d).loc[dcal.pair_id].values
    res = PC.fit_post(sb, dcal[C.BINARY].values, sm, dcal[C.LABELS].values, parts, "platt", sc.score_type, dcal.script.values, unified=True)
    return Post(res), res


def augment(df: pd.DataFrame, a_clusters, b_sd, salt=SALT) -> pd.DataFrame:
    """One seeded SYN-or-TYP, S1-or-S2 variant per eligible instance (group/severity by hash; unchanged -> no row)."""
    pa, pb = PA.Perturber(a_clusters), PB.Perturber(b_sd.counts, b_sd.clusters)
    rows = []
    for r in df.to_dict("records"):
        h = int(hashlib.sha256(f"{r['instance_id']}|{salt}".encode()).hexdigest(), 16)
        grp, sev = ("SYN" if h % 2 == 0 else "TYP"), ("S1" if (h >> 1) % 2 == 0 else "S2")
        rec = (pa if r["script"] == "banglish" else pb).perturb(r["text"], f"{r['pair_id']}|{salt}", grp, sev)
        if rec["status"] != "unchanged":
            rows.append({**r, "text": rec["perturbed"], "instance_id": f"{r['instance_id']}__aug", "aug_group": grp, "aug_severity": sev})
    return pd.DataFrame(rows)


def evaluate(sc, post, dsel: pd.DataFrame, pert: pd.DataFrame, transform=None) -> pd.DataFrame:
    """Rows: (script, condition, n_pairs, clean/perturbed ML and binary macro-F1 on the same eligible pairs)."""
    tf = transform or (lambda xs: list(xs))
    sb, sm, _ = sc.logits(tf(dsel.text.tolist()))
    _, _, db, Dm = post.apply(sb, sm)
    clean = dsel.assign(_db=list(db), _Dm=list(Dm)).set_index("instance_id")
    ch = pert[pert.changed].reset_index(drop=True)
    sbp, smp, _ = sc.logits(tf(ch.perturbed.tolist()))
    _, _, dbp, Dmp = post.apply(sbp, smp)
    rows = []
    for s in C.SCRIPTS:
        m = clean.script == s
        cl = clean[m]
        rows.append({"script": s, "condition": "CLEAN", "n_pairs": int(m.sum()),
                     "ml_f1_clean": fast_macro_f1(cl[C.LABELS].values, np.stack(cl._Dm.values)),
                     "bin_f1_clean": fast_macro_f1(cl[C.BINARY].values, cl._db.values.astype(int))})
        for cond, g in ch[ch.script == s].groupby("condition"):
            idx = g.index.values
            base = clean.loc[g.instance_id]
            Y, yb = base[C.LABELS].values, base[C.BINARY].values
            rows.append({"script": s, "condition": cond, "n_pairs": len(g),
                         "ml_f1_clean": fast_macro_f1(Y, np.stack(base._Dm.values)), "ml_f1_pert": fast_macro_f1(Y, Dmp[idx]),
                         "bin_f1_clean": fast_macro_f1(yb, base._db.values.astype(int)), "bin_f1_pert": fast_macro_f1(yb, dbp[idx]),
                         "binary_flip_rate": float(np.mean(base._db.values != dbp[idx]))})
    out = pd.DataFrame(rows)
    out["ml_degradation"] = out.ml_f1_clean - out.ml_f1_pert
    return out


def summarise(ev: pd.DataFrame) -> dict:
    g = ev.set_index(["script", "condition"])
    clean = {s: g.loc[(s, "CLEAN"), "ml_f1_clean"] for s in C.SCRIPTS}
    cells = [(s, c) for s in C.SCRIPTS for c in ("SYN-S2", "TYP-S2")]
    return {"clean_balanced": float(np.mean(list(clean.values()))), "clean_worst": float(min(clean.values())),
            **{f"clean_{s}": float(v) for s, v in clean.items()},
            "R_bal": float(np.mean([g.loc[k, "ml_f1_pert"] for k in cells])),
            "D_bal": float(np.mean([g.loc[k, "ml_degradation"] for k in cells])),
            **{f"deg_{s}_{c}": float(g.loc[(s, c), "ml_degradation"]) for s, c in cells},
            **{f"deg_{s}_NAT-S2": float(g.loc[(s, "NAT-S2"), "ml_degradation"]) for s in C.SCRIPTS if (s, "NAT-S2") in g.index}}


def stage_dev_ef():
    t0 = time.time()
    d = D.load()
    fit, dsel, dcal = d["fit"], d["dev_sel"], d["dev_cal"]
    pert = load_pert("dev_sel")
    nz = NZ.make("fit", "N1", d)
    res, evs, info = {}, [], {}
    # ---- REF and inference-only N1
    sc = fit_scorer(fit)
    post, _ = calibrate(sc, dcal, dcal.text.tolist(), d)
    for name, tf in (("REF", None), ("REF+N1i", nz.many)):
        ev = evaluate(sc, post, dsel, pert, tf)
        evs.append(ev.assign(config=name))
        res[name] = summarise(ev)
    # ---- triggers (frozen rules)
    ref, n1i = res["REF"], res["REF+N1i"]
    q = pd.read_csv(C.DICTIONARIES / "normaliser_quality_dev_sel.csv")
    q1 = q[q["mode"] == "N1"].set_index("script")
    e_cov = {s: float(q1.loc[s, "share_texts_modified"]) for s in C.SCRIPTS}
    e_rec = {f"{s}_{c}": res["REF"].get(f"deg_{s}_{c}", np.nan) - res["REF+N1i"].get(f"deg_{s}_{c}", np.nan)
             for s in C.SCRIPTS for c in ("SYN-S2", "NAT-S2")}
    e_trig = any(v >= 0.05 for v in e_cov.values()) or any((v >= 0.005) for v in e_rec.values() if pd.notna(v))
    f_trig = any(ref[f"deg_{s}_{c}"] >= 0.010 for s in C.SCRIPTS for c in ("SYN-S2", "TYP-S2"))
    info["triggers"] = {"E": {"coverage_share_texts_modified": e_cov, "inference_recovery": e_rec, "triggered": bool(e_trig)},
                        "F": {"degradations": {k: v for k, v in ref.items() if k.startswith("deg_")}, "triggered": bool(f_trig)}}
    L.decision("MC2-DEC-TRIGGERS", "E/F triggers evaluated on DEV_SEL with FIT-only C3 reference", **info["triggers"])
    # ---- E
    if e_trig:
        fit_n = nz.many(fit.text.tolist())
        scE = fit_scorer(fit, fit_n)
        postE, _ = calibrate(scE, dcal, nz.many(dcal.text.tolist()), d)
        ev = evaluate(scE, postE, dsel, pert, nz.many)
        evs.append(ev.assign(config="E"))
        res["E"] = summarise(ev)
    # ---- F and F_dup
    if f_trig:
        aug = augment(fit, DA.clusters_from(NZ.banglish_dict("fit")), nz.b)
        fitF = pd.concat([fit, aug[fit.columns]], ignore_index=True)
        dup = fit[fit.instance_id.isin(set(aug.instance_id.str.replace("__aug", "", regex=False)))]
        fitD = pd.concat([fit, dup], ignore_index=True)
        dev_texts = set(dsel.text) | set(dcal.text)
        info["augmentation_audit"] = {
            "n_fit_instances": len(fit), "n_aug_instances": len(aug), "n_fit_pairs": int(fit.pair_id.nunique()),
            "n_aug_source_pairs": int(aug.pair_id.nunique()), "aug_by_script": aug.script.value_counts().to_dict(),
            "aug_by_group": aug.aug_group.value_counts().to_dict(), "aug_by_severity": aug.aug_severity.value_counts().to_dict(),
            "script_coverage": {s: float((aug.script == s).sum() / (fit.script == s).sum()) for s in C.SCRIPTS},
            "label_prevalence_fit": fit[[C.BINARY, *C.LABELS]].mean().round(4).to_dict(),
            "label_prevalence_aug": aug[[C.BINARY, *C.LABELS]].mean().round(4).to_dict(),
            "aug_text_equal_to_dev_text": int(len(set(aug.text) & dev_texts)),
            "aug_text_equal_to_other_fit_text": int(len(set(aug.text) & set(fit.text))),
            "aug_pairs_outside_fit": int(len(set(aug.pair_id) - set(fit.pair_id))), "n_dup_instances": len(dup)}
        for name, df in (("F", fitF), ("F_dup", fitD)):
            s_ = fit_scorer(df)
            p_, _ = calibrate(s_, dcal, dcal.text.tolist(), d)
            ev = evaluate(s_, p_, dsel, pert)
            evs.append(ev.assign(config=name))
            res[name] = summarise(ev)
    # ---- adoption rule (frozen)
    adopt = {}
    for k in ("E", "F"):
        if k in res:
            r = res[k]
            gain, cost = r["R_bal"] - ref["R_bal"], ref["clean_balanced"] - r["clean_balanced"]
            wdrop = ref["clean_worst"] - r["clean_worst"]
            adopt[k] = {"R_bal_gain": gain, "clean_balanced_cost": cost, "worst_script_drop": wdrop,
                        "adopted": bool(gain >= 0.010 and cost <= 0.005 and wdrop <= 0.010)}
    if "F" in res and "F_dup" in res:
        adopt["F_vs_F_dup"] = {"R_bal_diff": res["F"]["R_bal"] - res["F_dup"]["R_bal"],
                               "clean_balanced_diff": res["F"]["clean_balanced"] - res["F_dup"]["clean_balanced"]}
    info["adoption"] = adopt
    L.decision("MC2-DEC-EF-ADOPT", "experiment E/F adoption decided on DEV_SEL by the frozen rule", adoption=adopt)
    ev_all = pd.concat(evs, ignore_index=True)
    csv(ev_all, C.METRICS / "dev_sel_EF_robustness.csv")
    save_json({"summaries": res, **info, "seconds": round(time.time() - t0, 1),
               "note": "FIT-only C3 diagnostic references evaluated on DEV_SEL; N1 dictionaries FIT-only; NAT perturbations are "
                       "dictionary-matched for N1 (NAT variants are swaps inside Model A's dictionary clusters)"},
              C.METRICS / "dev_sel_EF_summary.json")
    return {"summaries": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in res.items()}, **info}
