"""Official-validation analyses of the frozen Model C finalists: statistics (paired cluster bootstrap + Holm),
cross-script consistency, preliminary Model A/B/C comparison. Validation predictions are read from the saved npz files;
Model A/B inputs are their saved VALIDATION artifacts only (no test file is opened).

Resampling unit = leakage group (all pairs of a group and BOTH script instances together); block sensitivity uses
source_row // 500. 3,064 instances are never treated as independent comments.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import config
from . import cfg as C
from . import data as D
from . import metrics as M
from .valstage import FROZEN, load_val_preds

MF = M.fast_macro_f1


def _val():
    d = D.load()
    v = d["val"]
    assert (v.script.values[0::2] == "banglish").all() and (v.script.values[1::2] == "bangla").all()
    assert (v.pair_id.values[0::2] == v.pair_id.values[1::2]).all()
    return v


def frozen_roles() -> dict:
    return {n: f for n, f in json.loads(FROZEN.read_text(encoding="utf-8"))["finalists"].items()}


# ============================================================================ bootstrap engine
class Boot:
    def __init__(self, val: pd.DataFrame, unit: str = "group", n_boot: int = C.N_BOOT, seed: int = 0):
        key = val.group_id.values if unit == "group" else (val.source_row.values // 500)
        uniq, inv = np.unique(key, return_inverse=True)
        self.members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
        rng = np.random.default_rng(seed)
        self.samples = [np.concatenate([self.members[g] for g in rng.integers(0, len(self.members), len(self.members))])
                        for _ in range(n_boot)]
        self.n_clusters = len(uniq)


def metric_fn(val, kind: str, scope: str):
    yb, Ym, sc = val[C.BINARY].values, val[C.LABELS].values, val.script.values

    def f(p, idx):
        y, dec = (yb, p["decision_toxic"]) if kind == "binary" else (Ym, p["decision_labels"])
        if scope in C.SCRIPTS:
            m = idx[sc[idx] == scope]
            return MF(y[m], dec[m])
        if scope == "pooled":
            return MF(y[idx], dec[idx])
        a = [MF(y[idx[sc[idx] == s]], dec[idx[sc[idx] == s]]) for s in C.SCRIPTS]
        return min(a) if scope == "worst" else float(np.mean(a))
    return f


def ci(fn, p, boot: Boot):
    full = np.arange(len(p["decision_toxic"]))
    vals = np.array([fn(p, s) for s in boot.samples])
    return fn(p, full), float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def paired(fn, pa, pb, boot: Boot):
    full = np.arange(len(pa["decision_toxic"]))
    diffs = np.array([fn(pa, s) - fn(pb, s) for s in boot.samples])
    est = fn(pa, full) - fn(pb, full)
    p_two = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"diff": est, "ci_low": float(np.quantile(diffs, .025)), "ci_high": float(np.quantile(diffs, .975)),
            "p_two_sided_boot": float(p_two)}


def holm(p: dict) -> dict:
    items = sorted(p.items(), key=lambda kv: kv[1])
    out, run = {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * v))
        out[k] = run
    return out


def primary_family(roles: dict) -> dict:
    names = list(roles)
    strong = next(n for n, f in roles.items() if f["arch"] == "classical" and f["condition"] == "T3" and "strongest" in f["role"])
    t1 = next(n for n, f in roles.items() if f["arch"] == "classical" and f["condition"] == "T1")
    t2 = next(n for n, f in roles.items() if f["arch"] == "classical" and f["condition"] == "T2")
    from .classical import FAMILIES
    sel = json.loads((C.CONFIGS / "classical_selection.json").read_text(encoding="utf-8"))
    fam_of = {v["id"]: k for k, v in FAMILIES.items()}
    best_cls = max([n for n, f in roles.items() if f["arch"] == "classical" and f["condition"] == "T3"],
                   key=lambda n: sel["selected"][fam_of[n]]["oof_ml_f1_balanced"])
    principal = "mc_xlmr_T3_s42"
    dec = [json.loads(l) for l in (C.LOGS / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    r8 = [x for x in dec if x["id"] == "MC-DEC-R8"]
    if r8 and "R7" in r8[-1]["decision"].split("=")[1][:12]:
        principal = next(n for n, f in roles.items() if f["role"].startswith("R7"))
    fam = {"P1": ("banglish", "ml", strong, t1), "P2": ("bangla", "ml", strong, t2),
           "P3": ("banglish", "ml", "mc_xlmr_T3_s42", "mc_xlmr_T1_s42"), "P4": ("bangla", "ml", "mc_xlmr_T3_s42", "mc_xlmr_T2_s42"),
           "P5": ("balanced", "ml", principal, best_cls), "P6": ("balanced", "ml", "mc_xlmr_T3_s42", "mc_xlmr_T4_s42")}
    return {k: v for k, v in fam.items() if v[2] in names and v[3] in names}


def stage_stats():
    val = _val()
    roles = frozen_roles()
    preds = {n: load_val_preds(n) for n in roles}
    for p in preds.values():
        assert (p["instance_id"] == val.instance_id.values.astype("U")).all()
    bg, bb = Boot(val, "group"), Boot(val, "block")
    rows = []
    for n, p in preds.items():
        for kind in ("ml", "binary"):
            for scope in ("balanced", "banglish", "bangla", "pooled", "worst"):
                fn = metric_fn(val, kind, scope)
                e, lo, hi = ci(fn, p, bg)
                _, blo, bhi = ci(fn, p, bb)
                rows.append({"model": n, "metric": f"{kind}_macro_f1", "scope": scope, "estimate": e, "ci_low": lo, "ci_high": hi,
                             "block_ci_low": blo, "block_ci_high": bhi, "n_groups": bg.n_clusters, "n_blocks": bb.n_clusters,
                             "n_pairs": 1532, "n_instances": 3064})
    cis = pd.DataFrame(rows)
    cis.to_csv(C.METRICS / "validation_bootstrap_cis.csv", index=False)
    fam = primary_family(roles)
    prim, pv = [], {}
    for pid, (scope, kind, a, b) in fam.items():
        r = paired(metric_fn(val, kind, scope), preds[a], preds[b], bg)
        rb = paired(metric_fn(val, kind, scope), preds[a], preds[b], bb)
        pv[pid] = r["p_two_sided_boot"]
        prim.append({"id": pid, "scope": scope, "metric": f"{kind}_macro_f1", "model_a": a, "model_b": b, **r,
                     "block_ci_low": rb["ci_low"], "block_ci_high": rb["ci_high"],
                     "practical": "meaningful (>=0.010)" if abs(r["diff"]) >= C.MARGIN_MEANINGFUL else
                                  ("small (0.005-0.010)" if abs(r["diff"]) >= C.MARGIN_SMALL else "negligible (<0.005)")})
    h = holm(pv)
    prim = pd.DataFrame(prim)
    prim["p_holm"] = prim.id.map(h)
    prim["significant_holm_0.05"] = prim.p_holm < 0.05
    prim.to_csv(C.METRICS / "validation_primary_comparisons.csv", index=False)
    # secondary (not in the Holm family): binary versions of P1-P6 and R2 vs CharCNN / seed repeat
    sec = []
    for pid, (scope, kind, a, b) in fam.items():
        r = paired(metric_fn(val, "binary", scope), preds[a], preds[b], bg)
        sec.append({"id": pid + "_binary", "scope": scope, "model_a": a, "model_b": b, **r})
    for a, b in (("mc_xlmr_T3_s42", "mc_xlmr_T3_s17"), ("mc_xlmr_T3_s42", "mc_charcnn_T3_pw-sqrt_s42")):
        if a in preds and b in preds:
            for scope in ("balanced", "banglish", "bangla"):
                sec.append({"id": f"{a}_vs_{b}", "scope": scope, "model_a": a, "model_b": b,
                            **paired(metric_fn(val, "ml", scope), preds[a], preds[b], bg)})
    pd.DataFrame(sec).to_csv(C.METRICS / "validation_secondary_comparisons.csv", index=False)
    return prim[["id", "scope", "model_a", "model_b", "diff", "ci_low", "ci_high", "p_holm", "practical"]].round(4).to_dict("records")


# ============================================================================ cross-script consistency
def _pairs(arr):
    a = np.asarray(arr)
    return a[0::2], a[1::2]


def consistency(val, p, label="") -> tuple[dict, pd.DataFrame]:
    yb = val[C.BINARY].values[0::2]
    Ym = val[C.LABELS].values[0::2]
    db_l, db_n = _pairs(p["decision_toxic"])
    pb_l, pb_n = _pairs(p["p_toxic"])
    Dm_l, Dm_n = _pairs(p["decision_labels"])
    Pm_l, Pm_n = _pairs(p["p_labels"])
    dp = np.abs(pb_l - pb_n)
    inter, union = (Dm_l & Dm_n).sum(1), (Dm_l | Dm_n).sum(1)
    jac = np.where(union == 0, 1.0, inter / np.maximum(union, 1))           # both empty = perfect agreement (explicit)
    ok_l, ok_n = db_l == yb, db_n == yb
    set_l, set_n = (Dm_l == Ym).all(1), (Dm_n == Ym).all(1)
    tox = yb == 1
    r = {"model": label, "n_pairs": len(yb), "binary_agreement": float((db_l == db_n).mean()),
         "binary_agreement_toxic": float((db_l == db_n)[tox].mean()), "binary_agreement_nontoxic": float((db_l == db_n)[~tox].mean()),
         "mean_abs_dp": float(dp.mean()), "median_abs_dp": float(np.median(dp)), "p95_abs_dp": float(np.quantile(dp, .95)),
         "category_agreement_mean": float((Dm_l == Dm_n).mean()), "jaccard_mean_empty_is_1": float(jac.mean()),
         "jaccard_mean_nonempty_pairs": float(jac[union > 0].mean()) if (union > 0).any() else np.nan,
         "exact_category_set_agreement": float((Dm_l == Dm_n).all(1).mean()),
         "category_mean_abs_dp": float(np.abs(Pm_l - Pm_n).mean()),
         "binary_both_correct": float((ok_l & ok_n).mean()), "binary_only_banglish_correct": float((ok_l & ~ok_n).mean()),
         "binary_only_bangla_correct": float((~ok_l & ok_n).mean()), "binary_both_wrong": float((~ok_l & ~ok_n).mean()),
         "set_both_correct": float((set_l & set_n).mean()), "set_only_banglish_correct": float((set_l & ~set_n).mean()),
         "set_only_bangla_correct": float((~set_l & set_n).mean()), "set_both_wrong": float((~set_l & ~set_n).mean())}
    for j, lab in enumerate(C.LABELS):
        r[f"agree__{lab}"] = float((Dm_l[:, j] == Dm_n[:, j]).mean())
        r[f"mean_abs_dp__{lab}"] = float(np.abs(Pm_l[:, j] - Pm_n[:, j]).mean())
    per_pair = pd.DataFrame({"pair_id": val.pair_id.values[0::2], "abs_dp_binary": dp, "binary_agree": db_l == db_n,
                             "jaccard": jac, "y_toxic": yb})
    return r, per_pair


def specialist_system(val, a: dict, b: dict) -> dict:
    """Banglish rows from system a, Bangla rows from system b (each dict has instance-aligned arrays)."""
    out = {}
    sc = val.script.values
    for k in ("p_toxic", "decision_toxic", "p_labels", "decision_labels"):
        x = np.array(a[k], copy=True)
        x[sc == "bangla"] = np.asarray(b[k])[sc == "bangla"]
        out[k] = x
    return out


def model_a_b_validation(val) -> dict:
    """Model A B4cal (Phase 2 frozen VALIDATION csv; equal to the exported Model A on validation per its Phase 3 report)
    and Model B R9c (Prompt 2 validation batch, clean condition). Returned in Model C instance order."""
    pa = config.ARTIFACTS / "phase2" / "predictions" / "validation__classical_B4cal.csv"
    pbp = config.ARTIFACTS / "model_b" / "phase2" / "predictions" / "validation_batch_predictions.joblib"
    assert "test" not in pa.name and "test" not in pbp.name
    A = pd.read_csv(pa, encoding="utf-8-sig").set_index("pair_id").loc[val.pair_id.values[0::2]]
    import joblib
    rb = joblib.load(pbp)[("R9c", "clean")]
    mbv = D.DB.load_all()["val"]
    Bdf = pd.DataFrame({"pair_id": mbv.pair_id.values}).assign(i=np.arange(len(mbv))).set_index("pair_id").loc[val.pair_id.values[0::2]]
    bi = Bdf.i.values
    n = len(val)
    out = {"A": {k: np.zeros(n) for k in ("p_toxic", "decision_toxic")}, "B": {k: np.zeros(n) for k in ("p_toxic", "decision_toxic")}}
    for sysk in ("A", "B"):
        out[sysk]["p_labels"] = np.zeros((n, 9))
        out[sysk]["decision_labels"] = np.zeros((n, 9), int)
    for idx in (slice(0, None, 2), slice(1, None, 2)):     # each system gives one prediction per pair; mirrored for convenience
        out["A"]["p_toxic"][idx] = A.p_toxic.values
        out["A"]["decision_toxic"][idx] = A.decision_toxic.values
        out["A"]["p_labels"][idx] = A[[f"p__{l}" for l in C.LABELS]].values
        out["A"]["decision_labels"][idx] = A[[f"dec__{l}" for l in C.LABELS]].values
        out["B"]["p_toxic"][idx] = rb[0][bi]
        out["B"]["decision_toxic"][idx] = rb[2][bi]
        out["B"]["p_labels"][idx] = rb[1][bi]
        out["B"]["decision_labels"][idx] = rb[3][bi]
    for s in out.values():
        s["decision_toxic"] = s["decision_toxic"].astype(int)
    return out


def stage_consistency():
    val = _val()
    roles = frozen_roles()
    preds = {n: load_val_preds(n) for n in roles}
    rows, perpair = [], {}
    for n, p in preds.items():
        r, pp_ = consistency(val, p, n)
        rows.append({**r, "kind": "unified model" if roles[n]["condition"] in ("T3", "T4") else "single specialist (cross-script use)"})
        perpair[n] = pp_
    ab = model_a_b_validation(val)
    systems = {"specialists: Model A B4cal (Banglish) + Model B R9c (Bangla)": specialist_system(val, ab["A"], ab["B"]),
               "specialists: XLM-R R4 (Banglish) + R5 (Bangla)": specialist_system(val, preds.get("mc_xlmr_T1_s42", {}), preds.get("mc_xlmr_T2_s42", {}))
               if "mc_xlmr_T1_s42" in preds else None}
    cls_t1 = next((n for n in roles if roles[n]["condition"] == "T1" and roles[n]["arch"] == "classical"), None)
    cls_t2 = next((n for n in roles if roles[n]["condition"] == "T2" and roles[n]["arch"] == "classical"), None)
    if cls_t1 and cls_t2:
        systems[f"specialists: {cls_t1} + {cls_t2}"] = specialist_system(val, preds[cls_t1], preds[cls_t2])
    sysp = {}
    for k, s in systems.items():
        if s is None:
            continue
        r, pp_ = consistency(val, s, k)
        rows.append({**r, "kind": "specialist system (analytical reference)"})
        sysp[k] = s
    tab = pd.DataFrame(rows)
    tab.to_csv(C.DIAGNOSTICS / "cross_script_consistency_validation.csv", index=False)
    # matched paired comparisons of agreement (group bootstrap over pairs)
    bg = Boot(val, "group")

    def agree(p, idx):
        idx = np.sort(idx)
        pairs_idx = idx[val.script.values[idx] == "banglish"]
        return float((p["decision_toxic"][pairs_idx] == p["decision_toxic"][pairs_idx + 1]).mean())
    comp = []
    for a, bname in (("mc_xlmr_T3_s42", "specialists: XLM-R R4 (Banglish) + R5 (Bangla)"),
                     ("mc_xlmr_T3_s42", "specialists: Model A B4cal (Banglish) + Model B R9c (Bangla)"),
                     ("mc_xlmr_T3_s42", "mc_xlmr_T4_s42")):
        pa_ = preds.get(a)
        pb_ = sysp.get(bname, preds.get(bname))
        if pa_ is not None and pb_ is not None:
            comp.append({"a": a, "b": bname, "metric": "binary decision agreement", **paired(agree, pa_, pb_, bg)})
    for k, s in sysp.items():
        if "XLM-R" not in k:
            strong = next((n for n in roles if roles[n]["arch"] == "classical" and roles[n]["condition"] == "T3"
                           and "strongest" in roles[n]["role"]), None)
            if strong and "modelC" in k:
                comp.append({"a": strong, "b": k, "metric": "binary decision agreement", **paired(agree, preds[strong], s, bg)})
    pd.DataFrame(comp).to_csv(C.DIAGNOSTICS / "consistency_paired_comparisons.csv", index=False)
    # subgroup consistency for the principal model
    if "mc_xlmr_T3_s42" in perpair:
        sg = _consistency_subgroups(val, perpair["mc_xlmr_T3_s42"])
        sg.to_csv(C.DIAGNOSTICS / "consistency_subgroups_R2.csv", index=False)
    np.savez(C.DIAGNOSTICS / "pair_abs_dp_binary.npz", pair_id=np.asarray(val.pair_id.values[0::2], dtype="U"),
             **{n.replace(".", "_"): v.abs_dp_binary.values for n, v in perpair.items()})
    return tab[["model", "kind", "binary_agreement", "mean_abs_dp", "jaccard_mean_empty_is_1", "binary_both_wrong"]].round(4).to_dict("records")


def _consistency_subgroups(val, pp_: pd.DataFrame) -> pd.DataFrame:
    from ..model_b import unicode_prep as U
    bl = val[val.script == "banglish"].reset_index(drop=True)
    bn = val[val.script == "bangla"].reset_index(drop=True)
    L_ = bl.text.str.len()
    feats = {"toxic": bl[C.BINARY].values == 1, "non_toxic": bl[C.BINARY].values == 0,
             "short (<=25% length)": (L_ <= L_.quantile(.25)).values, "long (>=75% length)": (L_ >= L_.quantile(.75)).values,
             "has_emoji": bl.text.map(U.has_emoji).values, "alignment_suspect": bl.flag_alignment_suspect.values,
             "word_count_mismatch": (bl.text.str.split().map(len) != bn.text.str.split().map(len)).values}
    for lab in C.LABELS:
        feats[f"label: {lab}"] = bl[lab].values == 1
    rows = []
    for k, m in feats.items():
        m = np.asarray(m, bool)
        if m.sum() == 0:
            continue
        rows.append({"subgroup": k, "n_pairs": int(m.sum()), "binary_agreement": float(pp_.binary_agree.values[m].mean()),
                     "mean_abs_dp": float(pp_.abs_dp_binary.values[m].mean()), "jaccard": float(pp_.jaccard.values[m].mean())})
    return pd.DataFrame(rows)


# ============================================================================ preliminary A/B/C comparison
def stage_abc():
    val = _val()
    roles = frozen_roles()
    preds = {n: load_val_preds(n) for n in roles}
    ab = model_a_b_validation(val)
    sc = val.script.values
    yb, Ym = val[C.BINARY].values, val[C.LABELS].values
    rows = []

    def row(name, kind, p, scripts):
        r = {"system": name, "kind": kind}
        for s in C.SCRIPTS:
            if s in scripts:
                m = sc == s
                r[f"{s}_ml_macro_f1"] = MF(Ym[m], p["decision_labels"][m])
                r[f"{s}_binary_macro_f1"] = MF(yb[m], p["decision_toxic"][m])
        if len(scripts) == 2:
            r["balanced_ml_macro_f1"] = (r["banglish_ml_macro_f1"] + r["bangla_ml_macro_f1"]) / 2
            r["worst_ml_macro_f1"] = min(r["banglish_ml_macro_f1"], r["bangla_ml_macro_f1"])
            r["pooled_ml_macro_f1"] = MF(Ym, p["decision_labels"])
            r["balanced_binary_macro_f1"] = (r["banglish_binary_macro_f1"] + r["bangla_binary_macro_f1"]) / 2
        rows.append(r)
    row("Model A B4cal (Banglish specialist)", "saved Model A validation predictions", ab["A"], ["banglish"])
    row("Model B R9c (Bangla specialist)", "saved Model B validation predictions", ab["B"], ["bangla"])
    row("Specialist system A(Banglish)+B(Bangla)", "analytical reference, not a router", specialist_system(val, ab["A"], ab["B"]), C.SCRIPTS)
    for n, p in preds.items():
        cond = roles[n]["condition"]
        row(n, f"Model C {roles[n]['arch']} ({cond})", p, C.SCRIPTS)
    t = pd.DataFrame(rows)
    # Verify the saved Model A/B values against their own reports
    t.to_csv(C.DIAGNOSTICS / "model_abc_preliminary_validation.csv", index=False)
    chk = {"model_a_b4cal_banglish_binary_macro_f1": float(t.iloc[0].banglish_binary_macro_f1),
           "model_a_b4cal_banglish_ml_macro_f1": float(t.iloc[0].banglish_ml_macro_f1),
           "model_b_r9c_bangla_binary_macro_f1": float(t.iloc[1].bangla_binary_macro_f1),
           "model_b_r9c_bangla_ml_macro_f1": float(t.iloc[1].bangla_ml_macro_f1)}
    (C.DIAGNOSTICS / "model_ab_reference_values_check.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
    return {"check": chk, "table": t.round(4).to_dict("records")}
