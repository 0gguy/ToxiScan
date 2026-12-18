"""Provisional selection (protocol s15), external plan freeze and external scoring (protocol s13)."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from ...utils import sha256_file
from . import cfg as C
from . import devstages as DS
from .declog import decision

SIMPLICITY = {"F1_B2bcal": 0, "B2b_aug": 1, "F4c": 2, "R9c": 2, "F5c": 3}     # classical < BanglaBERT < XLM-R
ARCH = {"F1_B2bcal": "classical", "B2b_aug": "classical", "F4c": "banglabert", "R9c": "banglabert", "F5c": "xlmr"}
LICENCE = {"F1_B2bcal": "project code (no third-party weights)", "B2b_aug": "project code (no third-party weights)",
           "F4c": "BanglaBERT CC BY-NC-SA 4.0 (non-commercial academic use authorised)",
           "R9c": "BanglaBERT CC BY-NC-SA 4.0 (non-commercial academic use authorised)", "F5c": "XLM-R MIT"}


def table():
    c = pd.read_csv(C.METRICS / "validation_clean_metrics.csv")
    r = pd.read_csv(C.METRICS / "validation_robustness.csv")
    syn = r[r.condition == "SYN-S2"].set_index("model").B_ml_macro_f1
    rows = []
    for _, x in c[c.role == "primary"].iterrows():
        lat = json.loads((C.METRICS / f"latency__{x.model}.json").read_text(encoding="utf-8"))
        rows.append({"model": x.model, "arch": ARCH[x.model], "binary_macro_f1": x.binary_macro_f1, "ml_macro_f1": x.ml_macro_f1,
                     "binary_ece": x.binary_ece, "ml_macro_ece": x.ml_macro_ece, "syn_s2_ml_macro_f1": float(syn[x.model]),
                     "cpu_median_ms": lat["median_ms"], "rss_mib_delta": lat["rss_mib_delta"], "licence": LICENCE[x.model]})
    return pd.DataFrame(rows)


def eligible(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["ece_ok"] = t.binary_ece <= 0.03
    t["latency_ok"] = t.cpu_median_ms <= 50
    t["licence_ok"] = True
    base = t[t.ece_ok & t.latency_ok & t.licence_ok]
    best = base.binary_macro_f1.max()
    t["binary_within_0.01"] = t.binary_macro_f1 >= best - 0.01
    t["eligible"] = t.ece_ok & t.latency_ok & t.licence_ok & t["binary_within_0.01"]
    return t


def recommend(t: pd.DataFrame) -> tuple[str, list[str]]:
    e = t[t.eligible].set_index("model")
    why = []
    rec = e.ml_macro_f1.idxmax()
    why.append(f"highest clean ML macro-F1 among eligible: {rec} ({e.loc[rec, 'ml_macro_f1']:.4f})")
    for m in e.index:
        if m != rec and e.loc[rec, "ml_macro_f1"] - e.loc[m, "ml_macro_f1"] <= 0.010 \
                and e.loc[m, "syn_s2_ml_macro_f1"] - e.loc[rec, "syn_s2_ml_macro_f1"] >= 0.010:
            why.append(f"robust override: {m} within 0.010 clean and >= 0.010 better on SYN-S2")
            rec = m
    for m in e.index:
        if m != rec and abs(e.loc[rec, "ml_macro_f1"] - e.loc[m, "ml_macro_f1"]) <= 0.005 \
                and abs(e.loc[rec, "syn_s2_ml_macro_f1"] - e.loc[m, "syn_s2_ml_macro_f1"]) <= 0.005 \
                and SIMPLICITY[m] < SIMPLICITY[rec]:
            why.append(f"simplicity rule: {m} within 0.005 on clean and SYN-S2 and simpler than {rec}")
            rec = m
    return rec, why


def best_classical(t):
    e = t[t.eligible & (t.arch == "classical")].set_index("model")
    if e.empty:
        return None, ["no eligible classical candidate"]
    sub = e.assign(eligible=True).reset_index()
    sub["eligible"] = True
    return recommend(sub)


def stage_select():
    out_p = C.CONFIGS / "provisional_model_selection.json"
    if out_p.exists():
        raise SystemExit("provisional selection already frozen")
    t = eligible(table())
    DS._csv(t, C.METRICS / "selection_table.csv")
    rec, why = recommend(t)
    cls, cwhy = best_classical(t)
    e = t[t.eligible]
    sel = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "PROVISIONAL (human linguistic review and fresh native-Bangla data pending)",
           "rules": "DEV_PROTOCOL s15, applied to the single Prompt 2 validation batch (ledger validation_ledger_prompt2.jsonl)",
           "recommended_academic_model": rec, "recommended_reasons": why,
           "best_clean": e.loc[e.ml_macro_f1.idxmax(), "model"], "best_robust_syn_s2": e.loc[e.syn_s2_ml_macro_f1.idxmax(), "model"],
           "best_calibrated_ml_ece": e.loc[e.ml_macro_ece.idxmin(), "model"], "most_efficient": e.loc[e.cpu_median_ms.idxmin(), "model"],
           "lightweight_classical_fallback": cls, "classical_fallback_reasons": cwhy,
           "permissive_neural_fallback": "F5c",
           "permissive_neural_fallback_note": "XLM-R (MIT). NOT eligible under the binary-F1 criterion (%.4f < best - 0.01); offered only for licence reasons" % t.set_index("model").loc["F5c", "binary_macro_f1"]
           if not t.set_index("model").loc["F5c", "eligible"] else "eligible",
           "table": t.round(5).to_dict("records"),
           "licence": "BanglaBERT weights: CC BY-NC-SA 4.0 - non-commercial academic use only; commercial deployment NOT authorised",
           "advisory_only": "outputs support human moderators; no automatic sanctions"}
    DS._save_json(sel, out_p)
    decision({"id": "MB2-DEC-selection", "rule": "DEV_PROTOCOL s15", "inputs": t[["model", "eligible", "binary_macro_f1", "ml_macro_f1", "syn_s2_ml_macro_f1"]].round(4).to_dict("records"),
              "decision": {"recommended": rec, "classical_fallback": cls, "neural_permissive_fallback": "F5c"}})
    plan = {"frozen_at": sel["frozen_at"], "selection_sha256": sha256_file(out_p),
            "score_now": {"BOC": {"models": [rec, cls, "F5c", "F4c"], "binary_mapping": "not bully -> 0; troll/sexual/religious/threat -> 1",
                                  "metrics": ["binary macro-F1", "precision", "recall", "FPR", "FNR", "ECE", "exploratory category recall (4 mapped labels)"],
                                  "overlap_removed": True, "bootstrap": "2,000 row resamples (no group ids exist externally)"}},
            "deferred": {"Karim_v2": "2.2% overlap with internal text > 1% -> deferred to the coordinated B/C evaluation"},
            "rules": ["no retuning, recalibration or model switching based on external results",
                      "thresholds and calibrators are the frozen validation-stage ones",
                      "neural scoring in GPU fp32 (section 7 check passed)"]}
    DS._save_json(plan, C.CONFIGS / "external_plan.json")
    return {"recommended": rec, "why": why, "classical": cls, "cwhy": cwhy}


def stage_external_score():
    from ...phase3 import robust as R
    from . import dev as V
    from . import external as X
    from . import valstages as VS
    led = C.LOGS / "external_ledger.jsonl"
    if led.exists():
        raise SystemExit("external scoring already done")
    plan = json.loads((C.CONFIGS / "external_plan.json").read_text(encoding="utf-8"))
    assert sha256_file(C.CONFIGS / "provisional_model_selection.json") == plan["selection_sha256"]
    b = X.load_boc()
    ov = pd.read_csv(C.EXTERNAL / "overlap_boc.csv")
    b = b[~b.ext_id.isin(ov[ov.any_overlap].ext_id)].reset_index(drop=True)
    with open(led, "a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "start", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "n_boc": len(b)}) + "\n")
    rows, cat = [], []
    W = R.boot_weights(len(b), C.N_BOOT, C.SEED)
    y = b.is_toxic.values
    import sklearn.metrics as skm
    from ...phase2 import calibration as cal
    preds = {}
    for m in plan["score_now"]["BOC"]["models"]:
        sc, post = VS.load(m)
        pb, Pm, db, Dm = V.predict(sc, post, b.text)
        preds[m] = (pb, db, Dm)
        bf = R.boot_binary_macro_f1(W, y, db)
        tn, fp, fn, tp = skm.confusion_matrix(y, db, labels=[0, 1]).ravel()
        rows.append({"model": m, "n": len(b), "n_toxic": int(y.sum()), "binary_macro_f1": skm.f1_score(y, db, average="macro"),
                     "ci_low": R.ci(bf)[0], "ci_high": R.ci(bf)[1], "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                     "fpr": fp / max(fp + tn, 1), "fnr": fn / max(fn + tp, 1), "binary_ece": cal.ece(y, pb),
                     "roc_auc": skm.roc_auc_score(y, pb)})
        for ext_l, ml in X.BOC_CATEGORY_MAP.items():
            mask = (b.boc_label == ext_l).values
            j = VS.C1.LABELS.index(ml)
            cat.append({"model": m, "boc_label": ext_l, "toxiscan_label": ml, "n": int(mask.sum()),
                        "category_recall": float(Dm[mask, j].mean()), "binary_detection_rate": float(db[mask].mean())})
        del sc
    res = pd.DataFrame(rows)
    DS._csv(res, C.METRICS / "external_boc_binary.csv")
    DS._csv(pd.DataFrame(cat), C.METRICS / "external_boc_category_recall.csv")
    import joblib
    joblib.dump({"ext_id": list(b.ext_id), **preds}, C.PREDICTIONS / "external_boc_predictions.joblib", compress=3)
    with open(led, "a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "complete", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    return {"binary": res.round(4).to_dict("records")}
