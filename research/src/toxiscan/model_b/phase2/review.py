"""Evidence for reports/MODEL_B_PHASE_1_REVIEW_ADDENDUM.md (read-only on every Prompt 1 artifact)."""
from __future__ import annotations

import json
import unicodedata

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from .. import data as D
from .. import mb_config as C1
from . import cfg as C


def npz_check(d=None) -> pd.DataFrame:
    """The three files re-saved under MB-DEV-1: dtype, ID order, shapes, finiteness and logged-metric agreement."""
    d = d or D.load_all()
    rows = []
    z = np.load(C1.PREDICTIONS / "classical_oof_scores.npz", allow_pickle=False)
    tr = d["train"]
    Y = tr[C.LABELS].values
    summ = pd.read_csv(C1.METRICS / "classical_oof_calibrated_summary.csv").set_index("family")
    ids_ok = z["pair_id"].dtype.kind == "U" and list(z["pair_id"]) == list(tr.pair_id.astype(str))
    for fam in ("B1", "B2a", "B2b", "B3", "B4"):
        b, m = z[f"{fam}__binary"], z[f"{fam}__multilabel"]
        rec = {"file": "classical_oof_scores.npz", "array": fam, "id_dtype": str(z["pair_id"].dtype), "ids_match_expected_order": ids_ok,
               "shape_binary": b.shape, "shape_multilabel": m.shape, "all_finite": bool(np.isfinite(b).all() and np.isfinite(m).all())}
        logged = summ.loc[fam, "oof_raw_default_ml_macro_f1"]
        if pd.notna(logged):
            rec["recomputed_raw_default_ml_macro_f1"] = f1_score(Y, (m > 0).astype(int), average="macro", zero_division=0)
            rec["logged_value"] = float(logged)
            rec["abs_diff"] = abs(rec["recomputed_raw_default_ml_macro_f1"] - rec["logged_value"])
        rows.append(rec)
    pj = json.loads((C1.METRICS / "matched_B3_postproc.json").read_text(encoding="utf-8"))
    for split, frame in (("dev_sel", d["dev_sel"]), ("dev_cal", d["dev_cal"])):
        z = np.load(C1.PREDICTIONS / "modelB_B3_matched" / f"{split}_logits.npz", allow_pickle=False)
        b, m = z["binary"], z["multilabel"]
        Ys, yb = frame[C.LABELS].values, frame[C.BINARY].values
        rec = {"file": f"modelB_B3_matched/{split}_logits.npz", "array": "binary+multilabel", "id_dtype": str(z["pair_id"].dtype),
               "ids_match_expected_order": list(z["pair_id"]) == list(frame.pair_id.astype(str)),
               "shape_binary": b.shape, "shape_multilabel": m.shape, "all_finite": bool(np.isfinite(b).all() and np.isfinite(m).all())}
        bin_f1 = f1_score(yb, (b > 0).astype(int), average="macro")
        ml_f1 = f1_score(Ys, (m > 0).astype(int), average="macro", zero_division=0)
        if split == "dev_sel":
            ref = pj["dev_sel_raw"]
            ap = float(np.mean([average_precision_score(Ys[:, j], m[:, j]) for j in range(9)]))
            per = {f"f1_{l}": f1_score(Ys[:, j], (m[:, j] > 0).astype(int), zero_division=0) for j, l in enumerate(C.LABELS)}
            diffs = [abs(bin_f1 - ref["binary_macro_f1"]), abs(ml_f1 - ref["ml_macro_f1"]), abs(ap - ref["ml_macro_ap"])]
            diffs += [abs(per[k] - ref[k]) for k in per if k in ref]
            rec.update({"recomputed_binary_macro_f1": bin_f1, "recomputed_ml_macro_f1": ml_f1, "recomputed_ml_macro_ap": ap,
                        "n_logged_values_compared": len(diffs), "abs_diff": max(diffs), "label_order_check": "per-label F1 vs logged (order-sensitive)"})
        else:
            est = pj["development_estimates"]
            diffs = [abs(bin_f1 - est["raw_default_binary_macro_f1"]), abs(ml_f1 - est["raw_default_ml_macro_f1"])]
            rec.update({"recomputed_binary_macro_f1": bin_f1, "recomputed_ml_macro_f1": ml_f1, "n_logged_values_compared": 2, "abs_diff": max(diffs)})
        rows.append(rec)
    out = pd.DataFrame(rows)
    out["original_object_dtype_arrays_available"] = False
    return out


def binary_error_breakdown() -> dict:
    """Model A B4cal vs Model B F2 (B4cal) on validation, from SAVED predictions only."""
    a = pd.read_csv(C1.ROOT / "artifacts/phase2/predictions/validation__classical_B4cal.csv", encoding="utf-8-sig", dtype={"pair_id": str})
    z = np.load(C1.PREDICTIONS / "validation__F2.npz", allow_pickle=False)
    b = pd.DataFrame({"pair_id": z["pair_id"], "db": z["decision_toxic"]})
    m = a.merge(b, on="pair_id", validate="one_to_one")
    y, da, db = m.y_toxic.values, m.decision_toxic.values.astype(int), m.db.values.astype(int)
    ea, eb = da != y, db != y
    n = len(y)
    return {"n": n, "model_a_errors": int(ea.sum()), "model_b_errors": int(eb.sum()), "model_a_error_rate": ea.mean(), "model_b_error_rate": eb.mean(),
            "shared_errors": int((ea & eb).sum()), "only_a_errors": int((ea & ~eb).sum()), "only_b_errors": int((eb & ~ea).sum()),
            "decision_disagreement": int((da != db).sum()), "decision_disagreement_rate": float((da != db).mean()),
            "binary_macro_f1_a": f1_score(y, da, average="macro"), "binary_macro_f1_b": f1_score(y, db, average="macro"),
            "fp_a": int(((da == 1) & (y == 0)).sum()), "fn_a": int(((da == 0) & (y == 1)).sum()),
            "fp_b": int(((db == 1) & (y == 0)).sum()), "fn_b": int(((db == 0) & (y == 1)).sum())}


NUKTA_DECOMP = {"ড়": "ড়", "ঢ়": "ঢ়", "য়": "য়"}


def nfc_rate(d=None) -> dict:
    d = d or D.load_all()
    t = d["train"][C.TEXT].astype(str)
    changed = t.map(lambda s: unicodedata.normalize("NFC", s) != s)
    pre = t.map(lambda s: any(ch in s for ch in NUKTA_DECOMP))
    only_nukta = t.map(lambda s: unicodedata.normalize("NFC", s) == unicodedata.normalize("NFC", "".join(NUKTA_DECOMP.get(c, c) for c in s))
                       and unicodedata.normalize("NFC", s) != s and all(ch in "ড়ঢ়য়" for ch in
                       {c for c in s if unicodedata.normalize("NFC", c) != c}))
    return {"n_train": int(len(t)), "nfc_changes_comment_share": float(changed.mean()), "n_changed": int(changed.sum()),
            "comments_with_precomposed_nukta": int(pre.sum()),
            "changed_only_by_precomposed_nukta_share_of_changed": float(only_nukta[changed].mean()),
            "explanation": "U+09DC/09DD/09DF are Unicode composition exclusions: NFC DECOMPOSES them to consonant + U+09BC. "
                           "The two forms are canonically equivalent (same NFD), i.e. a representation difference, not a spelling error."}


def curves() -> pd.DataFrame:
    rows = []
    for f in sorted(C1.METRICS.glob("history__*.csv")):
        h = pd.read_csv(f)
        run = f.stem.split("__", 1)[1]
        rj = json.loads((C1.METRICS / f"run__{run}.json").read_text(encoding="utf-8"))
        s = h["dev_sel_ml_macro_f1_bestglobal"].values
        rows.append({"run": run, "max_epochs": rj["config"]["max_epochs"], "patience": rj["config"]["patience"], "epochs_run": len(h),
                     "best_epoch": rj["best_epoch"], "best_at_or_within_1_of_limit": rj["best_epoch"] >= rj["config"]["max_epochs"] - 1,
                     "dev_sel_best": float(s.max()), "gain_last_2_epochs": float(s[-1] - s[-3]) if len(s) >= 3 else np.nan,
                     "dev_sel_loss_last": float(h["dev_sel_loss"].iloc[-1]), "dev_sel_loss_min": float(h["dev_sel_loss"].min()),
                     "dev_sel_loss_min_epoch": int(h["dev_sel_loss"].idxmin() + 1),
                     "fit_ml_f1_last": float(h["fit_ml_macro_f1"].iloc[-1])})
    return pd.DataFrame(rows)
