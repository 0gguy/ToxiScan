"""Validation-batch analyses (read saved predictions only; nothing is rescored).

clean metrics, dual-script robustness by group/severity/family/category, Unicode/formatting invariance, N1/N2 recovery and
clean-text cost, calibration under noise, cross-script consistency under noise (conditions A-E on the intersection of eligible
pairs), corrected mixed-script diagnostic, matched-cohort comparisons with saved Model A (B4cal, Banglish) and Model B (R9c,
Bangla) VALIDATION predictions, and the frozen primary statistical family (pair/group cluster bootstrap + Holm).
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from ...phase2 import calibration as cal
from .. import data as D
from .. import metrics as M
from . import cfg as C
from . import norm as NZ
from .io import csv, load_json, read_csv, save_json
from .pert import load as load_pert
from .val import FREEZE, VALP, clean_preds, tid

MF = M.fast_macro_f1
A_BENCH = C.ROOT / "artifacts/phase3/predictions/dev_validation"
A_THR = C.ROOT / "artifacts/phase2/models/classical_B4cal/thresholds.json"
B_PREDS = C.ROOT / "artifacts/model_b/phase2/predictions/validation_batch_predictions.joblib"
COND_ORDER = ["NAT-S1", "NAT-S2", "NAT-S3", "SYN-S1", "SYN-S2", "SYN-S3", "TYP-S1", "TYP-S2", "TYP-S3"]


class Ctx:
    def __init__(self):
        self.d = D.load()
        self.val = self.d["val"]
        self.fr = load_json(FREEZE)
        self.cands = self.fr["candidates"]
        pert = load_pert("validation")
        self.ch = pert[pert.changed].reset_index(drop=True)
        self.allpert = pert
        self.pool = read_csv(C.PREDICTIONS / "validation_batch_texts.csv", encoding="utf-8-sig")
        self.nz1, self.nz2 = NZ.make("full", "N1", self.d), NZ.make("full", "N2", self.d)
        self._cache, self._n1, self._n2 = {}, {}, {}
        self.vidx = {iid: i for i, iid in enumerate(self.val.instance_id)}
        self.group_of_pair = dict(zip(self.d["pairs_val"].pair_id, self.d["pairs_val"].group_id))
        self.block_of_pair = dict(zip(self.d["pairs_val"].pair_id, self.d["pairs_val"].source_row // 500))

    def preds(self, k):
        if k not in self._cache:
            z = np.load(VALP / f"pool__{k}.npz", allow_pickle=False)
            ix = {t: i for i, t in enumerate(z["text_id"])}
            self._cache[k] = (ix, {f: z[f] for f in ("p_toxic", "p_labels", "decision_toxic", "decision_labels", "n_windows")})
        return self._cache[k]

    def get(self, k, texts):
        ix, z = self.preds(k)
        i = np.array([ix[tid(t)] for t in texts])
        return z["p_toxic"][i], z["p_labels"][i], z["decision_toxic"][i].astype(int), z["decision_labels"][i].astype(int)

    def n1(self, t):
        if t not in self._n1:
            self._n1[t] = self.nz1(t)
        return self._n1[t]

    def n2(self, t):
        if t not in self._n2:
            self._n2[t] = self.nz2(t)
        return self._n2[t]


# ============================================================================== clean
def clean_metrics(cx: Ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, per = [], []
    val = cx.val
    for k in cx.cands:
        p = clean_preds(k)
        if p is None:                                      # classical new candidate: clean texts are in the pool (CPU fp32)
            pb, Pm, db, Dm = cx.get(k, val.text.tolist())
            src = "validation batch pool (CPU fp32)"
        else:
            assert (p["instance_id"] == val.instance_id.values.astype("U")).all()
            pb, Pm, db, Dm = p["p_toxic"], p["p_labels"], p["decision_toxic"].astype(int), p["decision_labels"].astype(int)
            src = "Prompt 1 saved CPU-fp32 predictions (reused, bundle unchanged)" if k in ("C3", "C4", "R2") else "Prompt 2 CPU fp32"
        r, pl = M.by_script(val, pb, Pm, db, Dm)
        rows.append({"model": k, "bundle": cx.fr["models"][k]["bundle"], "source": src, **r})
        per += [{"model": k, **x} for x in pl]
    return pd.DataFrame(rows), pd.DataFrame(per)


def precision_on_validation(cx: Ctx) -> list[dict]:
    """GPU-fp32 pool predictions vs CPU-fp32 clean predictions on the same 3,064 validation texts (neural)."""
    out = []
    for k in cx.cands:
        m = cx.fr["models"][k]
        if m["arch"] != "transformer":
            continue
        p = clean_preds(k)
        pb, Pm, db, Dm = cx.get(k, cx.val.text.tolist())
        out.append({"model": k, "pool_device": cx.fr["precision_policy"]["dev_cal_checks"].get(k, {}).get("allowed") and "cuda" or "cpu",
                    "max_abs_dp_binary": float(np.abs(pb - p["p_toxic"]).max()), "max_abs_dp_category": float(np.abs(Pm - p["p_labels"]).max()),
                    "binary_decision_changes": int((db != p["decision_toxic"]).sum()),
                    "category_decision_changes": int((Dm != p["decision_labels"]).sum()), "n": len(pb)})
    return out


# ============================================================================== robustness
def _metrics_pair(y, Y, a, b):
    """a, b = (pb, Pm, db, Dm) for original and modified versions on the same rows."""
    out = {"ml_f1_a": MF(Y, a[3]), "ml_f1_b": MF(Y, b[3]), "bin_f1_a": MF(y, a[2]), "bin_f1_b": MF(y, b[2])}
    out["flip_rate"] = float(np.mean(a[2] != b[2]))
    out["flip_toxic_to_nontoxic"] = int(((a[2] == 1) & (b[2] == 0)).sum())
    out["flip_nontoxic_to_toxic"] = int(((a[2] == 0) & (b[2] == 1)).sum())
    dp = np.abs(a[0] - b[0])
    out["mean_abs_dp"], out["p95_abs_dp"] = float(dp.mean()), float(np.quantile(dp, .95))
    out["category_change_share"] = float((a[3] != b[3]).any(1).mean())
    neg, pos = y == 0, y == 1
    for tag, v in (("a", a), ("b", b)):
        out[f"fpr_{tag}"] = float(v[2][neg].mean()) if neg.any() else np.nan
        out[f"fnr_{tag}"] = float(1 - v[2][pos].mean()) if pos.any() else np.nan
        out[f"ece_{tag}"] = cal.ece(y, v[0])
        out[f"disagree_{tag}"] = float((v[2].astype(bool) != v[3].any(1)).mean())
    return out


def robustness(cx: Ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, cat = [], []
    val = cx.val.set_index("instance_id")
    for k in cx.cands:
        classical = cx.fr["models"][k]["arch"] == "classical"
        for (s, cond), g in cx.ch.groupby(["script", "condition"]):
            base = val.loc[g.instance_id]
            y, Y = base[C.BINARY].values, base[C.LABELS].values
            o_txt, p_txt = base.text.tolist(), g.perturbed.tolist()
            a, b = cx.get(k, o_txt), cx.get(k, p_txt)
            r = {"model": k, "script": s, "condition": cond, "group": g.group.iloc[0], "severity": g.severity.iloc[0],
                 "n_pairs": len(g), "n_toxic": int(y.sum()), **_metrics_pair(y, Y, a, b)}
            r["ml_abs_degradation"] = r["ml_f1_a"] - r["ml_f1_b"]
            r["ml_rel_degradation"] = r["ml_abs_degradation"] / r["ml_f1_a"] if r["ml_f1_a"] else np.nan
            r["bin_abs_degradation"] = r["bin_f1_a"] - r["bin_f1_b"]
            for nm, fn in (("N1", cx.n1), ("N2", cx.n2)):
                if nm == "N2" and not classical:
                    continue
                c_, d_ = cx.get(k, [fn(t) for t in o_txt]), cx.get(k, [fn(t) for t in p_txt])
                r[f"{nm}_ml_f1_norm_clean"], r[f"{nm}_ml_f1_norm_pert"] = MF(Y, c_[3]), MF(Y, d_[3])
                r[f"{nm}_ml_recovery"] = r[f"{nm}_ml_f1_norm_pert"] - r["ml_f1_b"]
                r[f"{nm}_ml_clean_cost"] = r["ml_f1_a"] - r[f"{nm}_ml_f1_norm_clean"]
                r[f"{nm}_ml_recovery_fraction"] = r[f"{nm}_ml_recovery"] / r["ml_abs_degradation"] if r["ml_abs_degradation"] > 0 else np.nan
                r[f"{nm}_bin_recovery"] = MF(y, d_[2]) - r["bin_f1_b"]
                r[f"{nm}_bin_clean_cost"] = r["bin_f1_a"] - MF(y, c_[2])
            rows.append(r)
            if cond.endswith("S2") and not cond.startswith("FAM") or cond.startswith("U-") or cond.startswith("FMT"):
                for j, lab in enumerate(C.LABELS):
                    if Y[:, j].sum() == 0:
                        continue
                    cat.append({"model": k, "script": s, "condition": cond, "label": lab, "support": int(Y[:, j].sum()),
                                "f1_clean": MF(Y[:, j], a[3][:, j]), "f1_pert": MF(Y[:, j], b[3][:, j]),
                                "fn_change": int(((b[3][:, j] == 0) & (Y[:, j] == 1)).sum() - ((a[3][:, j] == 0) & (Y[:, j] == 1)).sum()),
                                "fp_change": int(((b[3][:, j] == 1) & (Y[:, j] == 0)).sum() - ((a[3][:, j] == 1) & (Y[:, j] == 0)).sum())})
    t = pd.DataFrame(rows)
    c = pd.DataFrame(cat)
    c["f1_drop"] = c.f1_clean - c.f1_pert
    return t, c


def r_bal(rob: pd.DataFrame) -> pd.DataFrame:
    x = rob[rob.condition.isin(["SYN-S2", "TYP-S2"])]
    return x.groupby("model").agg(R_bal=("ml_f1_b", "mean"), D_bal=("ml_abs_degradation", "mean")).reset_index()


# ============================================================================== cross-script consistency under noise
def _consistency(y, Y, L_, N_):
    """L_, N_ = (pb, Pm, db, Dm) for Banglish / Bangla of the same pairs."""
    dp = np.abs(L_[0] - N_[0])
    inter, union = (L_[3] & N_[3]).sum(1), (L_[3] | N_[3]).sum(1)
    jac = np.where(union == 0, 1.0, inter / np.maximum(union, 1))
    okl, okn = L_[2] == y, N_[2] == y
    return {"binary_agreement": float((L_[2] == N_[2]).mean()), "mean_abs_dp": float(dp.mean()), "p95_abs_dp": float(np.quantile(dp, .95)),
            "category_agreement": float((L_[3] == N_[3]).mean()), "jaccard_empty_is_1": float(jac.mean()),
            "category_mean_abs_dp": float(np.abs(L_[1] - N_[1]).mean()),
            "both_correct": float((okl & okn).mean()), "only_banglish_correct": float((okl & ~okn).mean()),
            "only_bangla_correct": float((~okl & okn).mean()), "both_wrong": float((~okl & ~okn).mean())}


def consistency_under_noise(cx: Ctx, extra_systems: dict | None = None) -> pd.DataFrame:
    rows = []
    pv = cx.d["pairs_val"].set_index("pair_id")
    for cond in ("SYN-S2", "TYP-S2", "SYN-S1", "TYP-S1", "SYN-S3", "TYP-S3"):
        g = cx.ch[cx.ch.condition == cond]
        both = sorted(set(g[g.script == "banglish"].pair_id) & set(g[g.script == "bangla"].pair_id))
        gl = g[g.script == "banglish"].set_index("pair_id").loc[both]
        gn = g[g.script == "bangla"].set_index("pair_id").loc[both]
        y, Y = pv.loc[both, C.BINARY].values, pv.loc[both, C.LABELS].values
        ol, on = pv.loc[both, "text_banglish"].astype(str).tolist(), pv.loc[both, "text_bangla"].astype(str).tolist()
        tl, tn = gl.perturbed.tolist(), gn.perturbed.tolist()
        for k in cx.cands:
            o_l, o_n, p_l, p_n = cx.get(k, ol), cx.get(k, on), cx.get(k, tl), cx.get(k, tn)
            e_l, e_n = cx.get(k, [cx.n1(t) for t in tl]), cx.get(k, [cx.n1(t) for t in tn])
            for lab, (L_, N_) in {"A_both_original": (o_l, o_n), "B_pert_banglish_orig_bangla": (p_l, o_n),
                                  "C_orig_banglish_pert_bangla": (o_l, p_n), "D_both_perturbed": (p_l, p_n),
                                  "E_both_perturbed_N1": (e_l, e_n)}.items():
                rows.append({"system": k, "noise": cond, "condition": lab, "n_pairs": len(both), **_consistency(y, Y, L_, N_)})
            # which script's probabilities move more under its own noise (paired, same pairs)
            rows[-1]["shift_banglish_mean_abs_dp"] = float(np.abs(p_l[0] - o_l[0]).mean())
            rows[-1]["shift_bangla_mean_abs_dp"] = float(np.abs(p_n[0] - o_n[0]).mean())
        if extra_systems:
            for name, fn in extra_systems.items():
                res = fn(cond, both)
                if res is None:
                    continue
                for lab, (L_, N_) in res.items():
                    rows.append({"system": name, "noise": cond, "condition": lab, "n_pairs": len(both), **_consistency(y, Y, L_, N_)})
    return pd.DataFrame(rows)


# ============================================================================== Model A / Model B saved validation predictions
class Specialists:
    """Model A B4cal (Banglish) and Model B R9c (Bangla) saved VALIDATION predictions on the SAME variant files."""

    def __init__(self, cx: Ctx):
        self.cx = cx
        thr = load_json(A_THR)
        self.a_tb = float(thr["binary_threshold"])
        self.a_tm = np.array([thr["multilabel_thresholds"][l] for l in C.LABELS])
        za = np.load(A_BENCH / "B4cal__base.npz", allow_pickle=False)
        zb = np.load(A_BENCH / "B4cal__bench.npz", allow_pickle=False)
        self.a_base = {"pair": za["pair_id"], **{k: za[k] for k in za.files}}
        self.a_bench = {"pair": zb["pair_id"], **{k: zb[k] for k in zb.files}}
        ab = read_csv(C.ROOT / "artifacts/phase3/perturbations/validation_perturbations.csv", encoding="utf-8-sig")
        assert (ab.pair_id.values == zb["pair_id"]).all()
        self.a_rows = ab[["condition", "pair_id", "status"]]
        self.b = joblib.load(B_PREDS)

    def _a(self, pb, pm):
        return pb.astype(float), pm.astype(float), (pb >= self.a_tb).astype(int), (pm >= self.a_tm[None, :]).astype(int)

    def a_clean(self, pairs, ver="orig"):
        ix = pd.Series(np.arange(len(self.a_base["pair"])), index=self.a_base["pair"]).loc[pairs].values
        return self._a(self.a_base[f"{ver}__pb"][ix], self.a_base[f"{ver}__pm"][ix])

    def a_pert(self, cond, pairs, ver="pert"):
        r = self.a_rows[(self.a_rows.condition == cond)]
        ix = pd.Series(r.index.values, index=r.pair_id.values).loc[pairs].values
        return self._a(self.a_bench[f"{ver}__pb"][ix], self.a_bench[f"{ver}__pm"][ix])

    def b_get(self, cond, pairs, ver):
        """ver in A (original) / B (perturbed) / C (N1 original) / D (N1 perturbed); 'clean' for full clean set."""
        if cond == "clean":
            pb, Pm, db, Dm = self.b[("R9c", "clean")]
            mbv = D.DB.load_all()["val"]
            ix = pd.Series(np.arange(len(mbv)), index=mbv.pair_id.values).loc[pairs].values
        else:
            key = ("R9c", cond, ver)
            if key not in self.b:
                return None
            ids, (pb, Pm, db, Dm) = self.b[key]
            ix = pd.Series(np.arange(len(ids)), index=ids).loc[pairs].values
        return np.asarray(pb)[ix], np.asarray(Pm)[ix], np.asarray(db)[ix].astype(int), np.asarray(Dm)[ix].astype(int)


def specialist_comparison(cx: Ctx, sp: Specialists, rob: pd.DataFrame) -> pd.DataFrame:
    """Matched-cohort clean / perturbed / N1 ML F1 for the specialist and every Model C candidate (same pairs, same variants)."""
    rows = []
    pv = cx.d["pairs_val"].set_index("pair_id")
    for (s, cond), g in cx.ch.groupby(["script", "condition"]):
        pairs = g.pair_id.tolist()
        Y = pv.loc[pairs, C.LABELS].values
        y = pv.loc[pairs, C.BINARY].values
        if s == "banglish":
            a, b = sp.a_clean(pairs), sp.a_pert(cond, pairs)
            n1 = sp.a_pert(cond, pairs, "pert_N1")
            spec = "Model A B4cal"
        else:
            a, b, n1 = sp.b_get(cond, pairs, "A"), sp.b_get(cond, pairs, "B"), sp.b_get(cond, pairs, "D")
            spec = "Model B R9c"
            if a is None:
                continue
        rows.append({"system": spec, "script": s, "condition": cond, "n_pairs": len(pairs), "ml_f1_clean": MF(Y, a[3]), "ml_f1_pert": MF(Y, b[3]),
                     "bin_f1_clean": MF(y, a[2]), "bin_f1_pert": MF(y, b[2]), "flip_rate": float(np.mean(a[2] != b[2])),
                     "ml_f1_N1_pert": MF(Y, n1[3]) if n1 is not None else np.nan})
    t = pd.DataFrame(rows)
    t["ml_abs_degradation"] = t.ml_f1_clean - t.ml_f1_pert
    mc = rob[["model", "script", "condition", "n_pairs", "ml_f1_a", "ml_f1_b", "bin_f1_a", "bin_f1_b", "flip_rate", "ml_abs_degradation",
              "N1_ml_f1_norm_pert"]].rename(columns={"model": "system", "ml_f1_a": "ml_f1_clean", "ml_f1_b": "ml_f1_pert",
                                                     "bin_f1_a": "bin_f1_clean", "bin_f1_b": "bin_f1_pert", "N1_ml_f1_norm_pert": "ml_f1_N1_pert"})
    return pd.concat([t, mc], ignore_index=True)


def specialist_system_noise(cx: Ctx, sp: Specialists):
    def fn(cond, both):
        a_o, a_p, a_e = sp.a_clean(both), sp.a_pert(cond, both), sp.a_pert(cond, both, "pert_N1")
        b_o, b_p, b_e = sp.b_get(cond, both, "A"), sp.b_get(cond, both, "B"), sp.b_get(cond, both, "D")
        if b_o is None or b_p is None:
            return None
        out = {"A_both_original": (a_o, b_o), "B_pert_banglish_orig_bangla": (a_p, b_o), "C_orig_banglish_pert_bangla": (a_o, b_p),
               "D_both_perturbed": (a_p, b_p)}
        if b_e is not None:
            out["E_both_perturbed_N1"] = (a_e, b_e)
        return out
    return {"A+B specialists (B4cal + R9c)": fn}


# ============================================================================== mixed-script v2
def mixed_v2(cx: Ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    it = read_csv(C.DIAGNOSTICS / "mixed_script_items_v2.csv", encoding="utf-8-sig")
    y, Y = it[C.BINARY].astype(int).values, it[C.LABELS].astype(int).values
    models = list(cx.fr["models"])
    rows, per = [], []
    rng = np.random.default_rng(C.SEED)
    boots = [rng.integers(0, len(it), len(it)) for _ in range(C.N_BOOT)]
    for k in models:
        m_, l_, n_ = (cx.get(k, it[c].tolist()) for c in ("mixed_text", "text_banglish_source", "text_bangla_source"))
        for scope, mask in [("ALL", np.ones(len(it), bool))] + [(f"rule {r}", (it.rule == r).values) for r in sorted(it.rule.unique())] \
                + [(f"detected {s}", (it.detected_script == s).values) for s in sorted(it.detected_script.unique())]:
            yy, YY = y[mask], Y[mask]
            neg, pos = yy == 0, yy == 1
            r = {"model": k, "scope": scope, "n": int(mask.sum()), "n_toxic": int(pos.sum())}
            for tag, v in (("mixed", m_), ("banglish", l_), ("bangla", n_)):
                db, Dm = v[2][mask], v[3][mask]
                r[f"bin_acc_{tag}"] = float((db == yy).mean())
                r[f"bin_macro_f1_{tag}"] = MF(yy, db)
                r[f"fpr_{tag}"] = float(db[neg].mean()) if neg.any() else np.nan
                r[f"fnr_{tag}"] = float(1 - db[pos].mean()) if pos.any() else np.nan
                r[f"ml_macro_f1_{tag}_descriptive"] = MF(YY, Dm)
            r["decision_differs_from_banglish"] = float((m_[2][mask] != l_[2][mask]).mean())
            r["decision_differs_from_bangla"] = float((m_[2][mask] != n_[2][mask]).mean())
            r["decision_differs_from_both"] = float(((m_[2][mask] != l_[2][mask]) & (m_[2][mask] != n_[2][mask])).mean())
            r["mean_abs_dp_vs_banglish"] = float(np.abs(m_[0][mask] - l_[0][mask]).mean())
            r["mean_abs_dp_vs_bangla"] = float(np.abs(m_[0][mask] - n_[0][mask]).mean())
            r["binary_category_disagreement_mixed"] = float((m_[2][mask].astype(bool) != m_[3][mask].any(1)).mean())
            r["category_set_differs_from_both"] = float(((m_[3][mask] != l_[3][mask]).any(1) & (m_[3][mask] != n_[3][mask]).any(1)).mean())
            if scope == "ALL":
                acc = np.array([(m_[2][b] == y[b]).mean() for b in boots])
                f1 = np.array([MF(y[b], m_[2][b]) for b in boots])
                r["bin_acc_mixed_ci"] = [float(np.quantile(acc, .025)), float(np.quantile(acc, .975))]
                r["bin_macro_f1_mixed_ci"] = [float(np.quantile(f1, .025)), float(np.quantile(f1, .975))]
                dacc = np.array([(m_[2][b] == y[b]).mean() - max((l_[2][b] == y[b]).mean(), (n_[2][b] == y[b]).mean()) for b in boots])
                r["acc_mixed_minus_best_pure_ci"] = [float(np.quantile(dacc, .025)), float(np.quantile(dacc, .975))]
            rows.append(r)
        per.append(pd.DataFrame({"model": k, "item_id": it.item_id, "rule": it.rule, "detected_script": it.detected_script, "y_toxic": y,
                                 "p_mixed": m_[0], "p_banglish": l_[0], "p_bangla": n_[0], "dec_mixed": m_[2], "dec_banglish": l_[2],
                                 "dec_bangla": n_[2], "cats_mixed": ["|".join(l for j, l in enumerate(C.LABELS) if m_[3][i, j]) for i in range(len(it))]}))
    return pd.DataFrame(rows), pd.concat(per, ignore_index=True)


# ============================================================================== statistics (primary family)
class PairBoot:
    """Cluster bootstrap over validation leakage groups (or source blocks); returns per-pair multiplicities."""

    def __init__(self, cx: Ctx, unit="group", n_boot=C.N_BOOT, seed=C.SEED):
        pairs = cx.d["pairs_val"].pair_id.values
        key = np.array([cx.group_of_pair[p] if unit == "group" else cx.block_of_pair[p] for p in pairs])
        uniq, inv = np.unique(key, return_inverse=True)
        rng = np.random.default_rng(seed)
        cnt = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(n_boot)])
        self.mult = cnt[:, inv]                                       # (n_boot, n_pairs)
        self.pidx = {p: i for i, p in enumerate(pairs)}
        self.n_clusters = len(uniq)

    def rows(self, b, pair_ids):
        m = self.mult[b, [self.pidx[p] for p in pair_ids]]
        return np.repeat(np.arange(len(pair_ids)), m)


def _cohort(cx, k, s, cond, version="pert"):
    g = cx.ch[(cx.ch.script == s) & (cx.ch.condition == cond)]
    base = cx.val.set_index("instance_id").loc[g.instance_id]
    Y = base[C.LABELS].values
    o, p = base.text.tolist(), g.perturbed.tolist()
    out = {"pairs": g.pair_id.tolist(), "Y": Y, "orig": cx.get(k, o)[3], "pert": cx.get(k, p)[3]}
    if version == "N1":
        out["n1pert"] = cx.get(k, [cx.n1(t) for t in p])[3]
    return out


def primary_family(cx: Ctx) -> pd.DataFrame:
    bg, bb = PairBoot(cx, "group"), PairBoot(cx, "block")
    val = cx.val
    pairs_all = cx.d["pairs_val"].pair_id.tolist()
    res = {}

    def run(fn, label, desc):
        est = fn(None)
        out = {"id": label, "comparison": desc, "estimate": est}
        for tag, B in (("group", bg), ("block", bb)):
            v = np.array([fn((B, b)) for b in range(C.N_BOOT)])
            out[f"{tag}_ci_low"], out[f"{tag}_ci_high"] = float(np.quantile(v, .025)), float(np.quantile(v, .975))
            if tag == "group":
                out["p_two_sided_boot"] = float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))
        out["n_group_clusters"], out["n_block_clusters"] = bg.n_clusters, bb.n_clusters
        res[label] = out

    # Q1: R9 - R2 clean balanced ML F1 (instance level; both scripts of a pair move together)
    if "R9" in cx.cands:
        p9, p2 = clean_preds("R9"), clean_preds("R2")
        Yv, sc, pid = val[C.LABELS].values, val.script.values, val.pair_id.values
        idx_by_pair = {}
        for i, p in enumerate(pid):
            idx_by_pair.setdefault(p, []).append(i)

        def bal(D_, rows):
            return float(np.mean([MF(Yv[rows][sc[rows] == s], D_[rows][sc[rows] == s]) for s in C.SCRIPTS]))

        def q1(bs):
            if bs is None:
                rows = np.arange(len(val))
            else:
                B, b = bs
                pr = B.rows(b, pairs_all)
                rows = np.concatenate([idx_by_pair[pairs_all[i]] for i in pr])
            return bal(p9["decision_labels"], rows) - bal(p2["decision_labels"], rows)
        run(q1, "Q1", "R9 - R2: validation clean balanced ML macro-F1")
    # Q2/Q3: C3 degradation - R2 degradation on SYN-S2 (matched cohort)
    for qid, s in (("Q2", "banglish"), ("Q3", "bangla")):
        c3, r2 = _cohort(cx, "C3", s, "SYN-S2"), _cohort(cx, "R2", s, "SYN-S2")

        def q(bs, c3=c3, r2=r2):
            rows = np.arange(len(c3["pairs"])) if bs is None else bs[0].rows(bs[1], c3["pairs"])
            dc = MF(c3["Y"][rows], c3["orig"][rows]) - MF(c3["Y"][rows], c3["pert"][rows])
            dr = MF(r2["Y"][rows], r2["orig"][rows]) - MF(r2["Y"][rows], r2["pert"][rows])
            return dc - dr
        run(q, qid, f"C3 minus R2 ML macro-F1 degradation, {s} SYN-S2 (positive = C3 degrades more)")
    # Q4/Q5: N1 recovery for C3 on SYN-S2
    for qid, s in (("Q4", "banglish"), ("Q5", "bangla")):
        c = _cohort(cx, "C3", s, "SYN-S2", "N1")

        def q(bs, c=c):
            rows = np.arange(len(c["pairs"])) if bs is None else bs[0].rows(bs[1], c["pairs"])
            return MF(c["Y"][rows], c["n1pert"][rows]) - MF(c["Y"][rows], c["pert"][rows])
        run(q, qid, f"C3 N1 recovery on {s} SYN-S2 (F1 N1-perturbed - F1 perturbed)")
    # Q6: C3aug - C3 on R_bal
    if "C3aug" in cx.cands:
        cells = [(s, c) for s in C.SCRIPTS for c in ("SYN-S2", "TYP-S2")]
        co = {(k, s, c): _cohort(cx, k, s, c) for k in ("C3aug", "C3") for s, c in cells}

        def q6(bs):
            v = {}
            for k in ("C3aug", "C3"):
                f = []
                for s, c in cells:
                    x = co[(k, s, c)]
                    rows = np.arange(len(x["pairs"])) if bs is None else bs[0].rows(bs[1], x["pairs"])
                    f.append(MF(x["Y"][rows], x["pert"][rows]))
                v[k] = np.mean(f)
            return v["C3aug"] - v["C3"]
        run(q6, "Q6", "C3aug - C3 on R_bal (mean perturbed ML F1 over {Banglish,Bangla} x {SYN-S2,TYP-S2})")
    t = pd.DataFrame(res.values())
    from .stats_util import holm
    h = holm(dict(zip(t.id, t.p_two_sided_boot)))
    t["p_holm"] = t.id.map(h)
    t["family_size"] = len(t)
    return t


def stage_validation_analysis():
    cx = Ctx()
    out = {}
    cm, per = clean_metrics(cx)
    csv(cm, C.METRICS / "validation_clean_metrics.csv")
    csv(per, C.METRICS / "validation_clean_per_label.csv")
    out["precision_on_validation"] = precision_on_validation(cx)
    rob, cat = robustness(cx)
    csv(rob, C.METRICS / "validation_robustness.csv")
    csv(cat, C.METRICS / "validation_robustness_per_category.csv")
    rb = r_bal(rob)
    csv(rb, C.METRICS / "validation_R_bal.csv")
    sp = Specialists(cx)
    cons = consistency_under_noise(cx, specialist_system_noise(cx, sp))
    csv(cons, C.METRICS / "validation_consistency_under_noise.csv")
    spc = specialist_comparison(cx, sp, rob)
    csv(spc, C.METRICS / "validation_specialist_matched_comparison.csv")
    mx, mxi = mixed_v2(cx)
    csv(mx, C.DIAGNOSTICS / "mixed_script_v2_summary.csv")
    csv(mxi, C.DIAGNOSTICS / "mixed_script_v2_predictions.csv", encoding="utf-8-sig")
    pf = primary_family(cx)
    csv(pf, C.METRICS / "validation_primary_family.csv")
    save_json(out, C.METRICS / "validation_precision_check.json")
    key = cm[["model", "balanced__ml_macro_f1", "banglish__ml_macro_f1", "bangla__ml_macro_f1", "worst__ml_macro_f1",
              "balanced__binary_macro_f1", "banglish__binary_macro_f1", "bangla__binary_macro_f1",
              "banglish__cal_binary_ece", "bangla__cal_binary_ece"]]
    return {"clean": key.round(4).to_dict("records"), "R_bal": rb.round(4).to_dict("records"),
            "primary": pf[["id", "estimate", "group_ci_low", "group_ci_high", "p_two_sided_boot", "p_holm"]].round(4).to_dict("records"),
            "precision": out["precision_on_validation"]}
