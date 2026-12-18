"""Classical unified baselines (CPU) and the matched cross-script transfer conditions T1-T4 (+ duplicate controls).

Vectorisers and classifiers are Model B's / Model A's factories (read-only reuse). Every vectoriser is fitted
inside the fitting folds only. CV folds are Model A's pair-level group-aware folds, so both instances of a pair
and every leakage-group member are always on the same side. OOF predictions cover BOTH scripts of the held-out
fold whatever the fitting condition.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, f1_score
from sklearn.multiclass import OneVsRestClassifier

from .. import baselines as bsA
from ..model_b import classical as KB
from . import cfg as C
from . import data as D
from . import declog as L
from . import textprep as TP

FAMILIES = {
    "C1": {"id": "modelC_word_lr", "vec": KB.word_vec, "clf": "lr", "desc": "word 1-2 TF-IDF (Bangla+Latin token pattern) + LR"},
    "C2a": {"id": "modelC_charwb_lr", "vec": KB.charwb_vec, "clf": "lr", "desc": "char_wb 2-5 TF-IDF + LR"},
    "C2b": {"id": "modelC_char_lr", "vec": KB.char_vec, "clf": "lr", "desc": "char 2-5 TF-IDF + LR"},
    "C3": {"id": "modelC_union_lr", "vec": KB.union_vec, "clf": "lr", "desc": "word 1-2 + char_wb 2-5 + LR"},
    "C4": {"id": "modelC_union_svm", "vec": KB.union_vec, "clf": "svm", "desc": "word 1-2 + char_wb 2-5 + LinearSVC"},
}
VEC_KEY = {"C3": "union", "C4": "union"}
GRID = {"lr": [(c, w) for c in (1.0, 4.0, 16.0) for w in (None, "balanced")],
        "svm": [(c, w) for c in (0.1, 0.3, 1.0) for w in (None, "balanced")]}
PREP_SCREEN = [("P0", "E0"), ("P1", "E0"), ("P1", "E2")]


# ============================================================================ metrics
def script_f1(y, dec, script, task) -> dict:
    """Per-script, balanced (mean of the two), pooled (all instances), worst-script and gap macro-F1."""
    y, dec, script = np.asarray(y), np.asarray(dec), np.asarray(script)
    f = lambda m: float(f1_score(y[m], dec[m], average="macro", zero_division=0))
    r = {s: f(script == s) for s in C.SCRIPTS}
    return {**r, "balanced": (r["banglish"] + r["bangla"]) / 2, "pooled": f(np.ones(len(y), bool)),
            "worst": min(r.values()), "gap": abs(r["banglish"] - r["bangla"])}


def script_ap(Y, S, script) -> dict:
    Y, S, script = np.asarray(Y), np.asarray(S), np.asarray(script)
    out = {}
    for s in C.SCRIPTS:
        m = script == s
        if Y.ndim == 1:
            out[s] = float(average_precision_score(Y[m], S[m]))
        else:
            out[s] = float(np.mean([average_precision_score(Y[m, j], S[m, j]) for j in range(Y.shape[1]) if Y[m, j].any()]))
    out["balanced"] = (out["banglish"] + out["bangla"]) / 2
    return out


# ============================================================================ conditions
def t4_assignment(pairs: pd.DataFrame) -> pd.Series:
    """Deterministic script-balanced one-instance-per-pair assignment: within each fold, pairs ordered by
    sha256(pair_id) alternate Banglish / Bangla."""
    h = pairs.pair_id.map(lambda p: hashlib.sha256(p.encode()).hexdigest())
    out = pd.Series(index=pairs.pair_id.values, dtype=object)
    for k, g in pairs.assign(h=h.values).groupby("fold"):
        order = g.sort_values("h").pair_id.values
        out[order] = np.where(np.arange(len(order)) % 2 == 0, "banglish", "bangla")
    return out


def condition_rows(tr: pd.DataFrame, fit_mask: np.ndarray, cond: str, t4=None) -> np.ndarray:
    """Indices of fitting instances for a condition (duplicates allowed for *dup)."""
    idx = np.flatnonzero(fit_mask)
    s = tr.script.values[idx]
    if cond == "T3":
        return idx
    if cond in ("T1", "T1dup"):
        idx = idx[s == "banglish"]
    elif cond in ("T2", "T2dup"):
        idx = idx[s == "bangla"]
    elif cond == "T4":
        keep = tr.pair_id.values[idx]
        idx = idx[t4.loc[keep].values == s]
    else:
        raise ValueError(cond)
    return np.concatenate([idx, idx]) if cond.endswith("dup") else idx


def targets(df, task):
    return df[C.BINARY].values if task == "binary" else df[C.LABELS].values


# ============================================================================ CV engine
def cv_oof(tr: pd.DataFrame, X_all: np.ndarray, fams: list[str], grid: dict | None = None, cond: str = "T3",
           tasks=("binary", "multilabel"), t4=None, log=print) -> tuple[dict, pd.DataFrame]:
    """Returns ({(fam, task, C, cw): OOF scores over all instances}, timing rows)."""
    folds = tr.fold.values
    scores, timing = {}, []
    for k in range(5):
        fit_idx = condition_rows(tr, folds != k, cond, t4)
        va = np.flatnonzero(folds == k)
        cache = {}
        for fam in fams:
            spec = FAMILIES[fam]
            vkey = VEC_KEY.get(fam, fam)
            if vkey not in cache:
                t0 = time.perf_counter()
                v = spec["vec"]()
                cache[vkey] = (v.fit_transform(X_all[fit_idx]), v.transform(X_all[va]), time.perf_counter() - t0)
            Xtr, Xva, vsec = cache[vkey]
            for task in tasks:
                y = targets(tr, task)
                for (Cv, cw) in (grid or {}).get(fam, GRID[spec["clf"]]):
                    t0 = time.perf_counter()
                    clf = bsA.make_classifier(spec["clf"], Cv, cw, task).fit(Xtr, y[fit_idx])
                    s = KB._score(clf, Xva, spec["clf"])
                    key = (fam, task, Cv, str(cw))
                    if key not in scores:
                        scores[key] = np.full((len(tr),) + s.shape[1:], np.nan)
                    scores[key][va] = s
                    timing.append({"cond": cond, "family": fam, "task": task, "C": Cv, "class_weight": str(cw), "fold": k,
                                   "fit_seconds": time.perf_counter() - t0, "vectorise_seconds": vsec,
                                   "n_features": Xtr.shape[1], "n_fit_instances": len(fit_idx)})
        log(f"[{cond}] fold {k} done ({len(fit_idx)} fitting instances)")
    return scores, pd.DataFrame(timing)


def summarise(tr, scores: dict, cond="T3", extra=None) -> pd.DataFrame:
    rows = []
    for (fam, task, Cv, cw), s in scores.items():
        y = targets(tr, task)
        r = script_f1(y, (s >= 0).astype(int), tr.script.values, task)
        ap = script_ap(y, s, tr.script.values)
        rows.append({"cond": cond, "family": fam, "model_id": FAMILIES[fam]["id"], "task": task, "C": Cv, "class_weight": cw,
                     **{f"f1_{k}": v for k, v in r.items()}, **{f"ap_{k}": v for k, v in ap.items()}, **(extra or {})})
    return pd.DataFrame(rows)


def select(summary: pd.DataFrame) -> pd.DataFrame:
    s = summary.copy()
    s["selected"] = False
    for _, g in s.groupby(["cond", "family", "task"] + (["prep"] if "prep" in s else [])):
        s.loc[g.sort_values(["f1_balanced", "C"], ascending=[False, True]).index[0], "selected"] = True
    return s


def dummy_cv(tr) -> pd.DataFrame:
    rows = []
    for strat in ("most_frequent", "stratified"):
        for task in ("binary", "multilabel"):
            y = targets(tr, task)
            dec = np.zeros_like(y)
            for k in range(5):
                f, v = tr.fold.values != k, tr.fold.values == k
                d = DummyClassifier(strategy=strat, random_state=C.SEED)
                d = OneVsRestClassifier(d) if task == "multilabel" else d
                d.fit(np.zeros((f.sum(), 1)), y[f])
                dec[v] = d.predict(np.zeros((v.sum(), 1)))
            r = script_f1(y, dec, tr.script.values, task)
            rows.append({"family": "C0", "model_id": f"modelC_dummy_{strat}", "task": task, **{f"f1_{k}": v for k, v in r.items()}})
    return pd.DataFrame(rows)


def _save_oof(name, tr, sb, sm, extra=None):
    np.savez(C.PREDICTIONS / f"oof__{name}.npz", instance_id=np.asarray(tr.instance_id.values, dtype="U"),
             pair_id=np.asarray(tr.pair_id.values, dtype="U"), script=np.asarray(tr.script.values, dtype="U"),
             fold=tr.fold.values.astype(np.int8), binary=np.asarray(sb, float), multilabel=np.asarray(sm, float),
             **(extra or {}))


# ============================================================================ stages
def stage_classical():
    d = D.load()
    tr = d["train"]
    t0 = time.time()
    out = {}
    dm = dummy_cv(tr)
    dm.to_csv(C.METRICS / "classical_dummy_cv.csv", index=False)
    # --- preprocessing screen (C2b, C3 at C=4, balanced) ------------------------------------
    scr = []
    for prep, emo in PREP_SCREEN:
        X = np.array(TP.preprocess_many(tr.text, prep, emo), dtype=object)
        sc, _ = cv_oof(tr, X, ["C2b", "C3"], grid={"C2b": [(4.0, "balanced")], "C3": [(4.0, "balanced")]})
        scr.append(summarise(tr, sc, extra={"prep": prep, "emoji": emo}))
    scr = pd.concat(scr, ignore_index=True)
    scr.to_csv(C.METRICS / "classical_prep_screen.csv", index=False)
    ml = scr[scr.task == "multilabel"].groupby(["prep", "emoji"]).f1_balanced.mean()
    best = ml.max()
    chosen = next(pe for pe in PREP_SCREEN if ml[pe] >= best - C.MARGIN_SMALL)
    out["prep_screen_ml_balanced"] = {f"{p}{e}": round(float(v), 4) for (p, e), v in ml.items()}
    out["prep_chosen"] = f"{chosen[0]}{chosen[1]}"
    L.decision("MC-DEC-3", f"Classical preprocessing = {out['prep_chosen']} (frozen screen; ties within 0.005 -> simpler)",
               scores=out["prep_screen_ml_balanced"], evidence="metrics/classical_prep_screen.csv")
    # --- full grid ---------------------------------------------------------------------------
    X = np.array(TP.preprocess_many(tr.text, *chosen), dtype=object)
    sc, timing = cv_oof(tr, X, list(FAMILIES))
    timing.to_csv(C.METRICS / "classical_cv_timing.csv", index=False)
    summ = select(summarise(tr, sc, extra={"prep": chosen[0], "emoji": chosen[1]}))
    summ = summ.merge(timing.groupby(["family", "task", "C", "class_weight"]).agg(
        mean_fit_seconds=("fit_seconds", "mean"), n_features=("n_features", "mean")).reset_index(),
        on=["family", "task", "C", "class_weight"], how="left")
    summ.to_csv(C.METRICS / "classical_cv_summary.csv", index=False)
    sel = summ[summ.selected]
    rec = {}
    for fam in FAMILIES:
        b = sel[(sel.family == fam) & (sel.task == "binary")].iloc[0]
        m = sel[(sel.family == fam) & (sel.task == "multilabel")].iloc[0]
        cw = lambda x: None if x == "None" else x
        rec[fam] = {"id": FAMILIES[fam]["id"], "binary": [float(b.C), cw(b.class_weight)], "multilabel": [float(m.C), cw(m.class_weight)],
                    "oof_binary_f1_balanced": float(b.f1_balanced), "oof_ml_f1_balanced": float(m.f1_balanced),
                    "oof_ml_f1_banglish": float(m.f1_banglish), "oof_ml_f1_bangla": float(m.f1_bangla),
                    "oof_ml_f1_pooled": float(m.f1_pooled), "n_features": int(m.n_features)}
        _save_oof(f"{FAMILIES[fam]['id']}", tr, sc[(fam, "binary", float(b.C), b.class_weight)],
                  sc[(fam, "multilabel", float(m.C), m.class_weight)])
    strongest = max(rec, key=lambda f: rec[f]["oof_ml_f1_balanced"])
    lr_best = max([f for f in rec if FAMILIES[f]["clf"] == "lr"], key=lambda f: rec[f]["oof_ml_f1_balanced"])
    out.update({"selected": rec, "strongest_recipe": strongest, "best_lr_family": lr_best, "prep": list(chosen),
                "seconds": round(time.time() - t0, 1)})
    (C.CONFIGS / "classical_selection.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L.decision("MC-DEC-4", f"Strongest classical recipe = {strongest} ({FAMILIES[strongest]['id']}); best LR family = {lr_best}",
               evidence="configs/classical_selection.json")
    return out


def stage_transfer_classical():
    d = D.load()
    tr = d["train"]
    sel = json.loads((C.CONFIGS / "classical_selection.json").read_text(encoding="utf-8"))
    fam = sel["strongest_recipe"]
    prep = tuple(sel["prep"])
    X = np.array(TP.preprocess_many(tr.text, *prep), dtype=object)
    t4 = t4_assignment(d["pairs_train"])
    t4.rename("t4_script").to_csv(C.DATA / "t4_assignment_train.csv", index_label="pair_id")
    matched = {fam: [tuple(sel["selected"][fam]["binary"]), tuple(sel["selected"][fam]["multilabel"])]}
    rows, retune = [], []
    for cond in ("T1", "T2", "T3", "T4", "T1dup", "T2dup"):
        # matched hyperparameters (binary and multilabel use their own selected (C, cw))
        sc = {}
        for task, hp in zip(("binary", "multilabel"), matched[fam]):
            s, tm = cv_oof(tr, X, [fam], grid={fam: [hp]}, cond=cond, tasks=(task,), t4=t4)
            sc.update(s)
        rs = summarise(tr, sc, cond=cond, extra={"hyperparameters": "matched", "n_fit_instances_fold_mean": float(tm.n_fit_instances.mean())})
        rows.append(rs)
        b = [v for k, v in sc.items() if k[1] == "binary"][0]
        m = [v for k, v in sc.items() if k[1] == "multilabel"][0]
        _save_oof(f"transfer_{cond}_{FAMILIES[fam]['id']}", tr, b, m)
        # sensitivity: re-tuned over the family grid
        s2, _ = cv_oof(tr, X, [fam], cond=cond, t4=t4)
        retune.append(select(summarise(tr, s2, cond=cond, extra={"hyperparameters": "retuned"})))
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(C.METRICS / "transfer_classical_matched.csv", index=False)
    rt = pd.concat(retune, ignore_index=True)
    rt.to_csv(C.METRICS / "transfer_classical_retuned_grid.csv", index=False)
    cols = ["cond", "task", "f1_banglish", "f1_bangla", "f1_balanced", "ap_banglish", "ap_bangla"]
    return {"family": fam, "matched": res[cols].round(4).to_dict("records")}
