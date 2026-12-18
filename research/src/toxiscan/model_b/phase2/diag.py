"""Prompt 2 diagnostics (protocol s12): validation subgroups (from the stored single-batch predictions, no
re-scoring of validation), counterfactual set (constructed, not human-validated), block-held-out vs group-random
for B2b_aug, and a preliminary Model A / Model B comparison from DEVELOPMENT/VALIDATION artifacts only."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from ...phase2 import diagnostics as dgA
from .. import diagnostics as DG
from .. import mb_config as C1
from .. import unicode_prep as U
from . import cfg as C
from . import devstages as DS
from . import spelldict as S

PRONOUN = {"tui": "তুই", "tumi": "তুমি", "apni": "আপনি"}


def _masks(val, train_texts):
    m = DG.subgroup_masks(val, train_texts)
    p1 = val[C1.TEXT].astype(str).map(U.p1)
    for k, w in PRONOUN.items():
        m[f"pronoun_{k}"] = p1.map(lambda t, w=w: w in t.split()).values
    for l in ("Troll-based", "Loathe-based", "Insult-based", "Threat-based"):
        m[f"label_{l}"] = val[l].values.astype(bool)
    m["transliteration_artifact_suspect"] = val.flag_alignment_suspect.values.astype(bool) | m["latin_script_present"]
    return m


def stage_diagnostics():
    d = DS._data()
    val = d["val"].reset_index(drop=True)
    preds = joblib.load(C.PREDICTIONS / "validation_batch_predictions.joblib")
    masks = _masks(val, d["train"][C1.TEXT])
    rows = []
    for name in ("R9c", "F4c", "F1_B2bcal", "B2b_aug", "F5c"):
        pb, Pm, db, Dm = preds[(name, "clean")]
        sg = DG.subgroup_errors(val, db, Dm, masks).assign(model=name)
        pids, A = preds[(name, "SYN-S2", "A")]
        _, B = preds[(name, "SYN-S2", "B")]
        idx = pd.Index(val.pair_id).get_indexer(pids)
        flip = np.zeros(len(val), dtype=float) * np.nan
        dp = np.zeros(len(val), dtype=float) * np.nan
        flip[idx] = (A[2] != B[2]).astype(float)
        dp[idx] = np.abs(A[0] - B[0])
        sg["syn_s2_flip_rate"] = [np.nanmean(flip[m]) if m.any() else np.nan for m in masks.values()]
        sg["syn_s2_mean_abs_dp"] = [np.nanmean(dp[m]) if m.any() else np.nan for m in masks.values()]
        rows.append(sg)
    sub = pd.concat(rows, ignore_index=True)
    DS._csv(sub, C.DIAGNOSTICS / "validation_subgroups.csv")
    # ---- counterfactuals (constructed set; no validation data)
    from . import valstages as VS
    from . import dev as V
    cf = pd.read_csv(C1.DIAGNOSTICS / "counterfactual_set_bangla.csv", keep_default_na=False)
    cf["valid"] = cf["valid"].astype(str).eq("True")
    cf["is_reference"] = cf["is_reference"].astype(str).eq("True")
    cf["expected_toxic"] = cf["expected_toxic"].astype(int)
    summ = []
    for name in ("R9c", "B2b_aug", "F1_B2bcal"):
        sc, post = VS.load(name)
        pb, Pm, db, Dm = V.predict(sc, post, cf.text)
        items, s = DG.evaluate_counterfactual(cf.copy(), pb, db, name, Dm)
        DS._csv(items, C.DIAGNOSTICS / f"counterfactual_items__{name}.csv")
        summ.append(s.assign(model=name))
    DS._csv(pd.concat(summ, ignore_index=True), C.DIAGNOSTICS / "counterfactual_summary.csv")
    # ---- block-held-out vs group-random (B2b_aug; transformations fitted inside each region)
    blk = block_vs_random_aug(d["train"])
    DS._csv(blk, C.DIAGNOSTICS / "block_vs_random_B2b_aug.csv")
    return {"subgroups": len(sub), "counterfactual_models": 3,
            "block_pooled": blk[blk.region == "ALL (pooled)"][["scheme", "binary_macro_f1", "ml_macro_f1"]].round(4).to_dict("records")}


def block_vs_random_aug(train):
    from ... import baselines as bsA
    reg, _ = dgA.block_folds(train)
    n, L = len(train), len(C1.LABELS)
    blk_b, blk_m = np.zeros(n), np.zeros((n, L))
    for region in dgA.REGIONS:
        fm, tm = dgA.fit_mask(train, reg, region)
        tr = train[fm].reset_index(drop=True)
        sd = S.build(tr[C1.TEXT], tr[C1.PAIR_TEXT])
        aug = DS.augment(tr, sd)
        b, m = DS._fit_score(pd.concat([tr, aug[tr.columns]], ignore_index=True), list(train[tm][C1.TEXT]))
        blk_b[tm], blk_m[tm] = b, m
    folds = bsA.cv_folds(train)
    rnd_b, rnd_m = np.zeros(n), np.zeros((n, L))
    for k in range(5):
        tr = train[folds != k].reset_index(drop=True)
        sd = S.build(tr[C1.TEXT], tr[C1.PAIR_TEXT])
        aug = DS.augment(tr, sd)
        b, m = DS._fit_score(pd.concat([tr, aug[tr.columns]], ignore_index=True), list(train[folds == k][C1.TEXT]))
        rnd_b[folds == k], rnd_m[folds == k] = b, m
    return dgA.compare_schemes(train, "B2b_aug", (blk_b, blk_m), (rnd_b, rnd_m))


# ------------------------------------------------------------------ preliminary Model A / Model B comparison
def stage_ab_compare():
    """PRELIMINARY Model A / Model B comparison. Model A: Phase 3 frozen DEVELOPMENT-VALIDATION files only
    (dev_validation_*__frozen.csv; no test file is opened). Model B: the Prompt 2 validation batch.
    Same 1,532 validation comments, but different input text (Banglish vs Bangla script) and different,
    script-specific perturbation generators -> robustness numbers are NOT like-for-like."""
    A = C.ROOT / "artifacts" / "phase3" / "metrics"
    srcs = [A / "dev_validation_metrics_long__frozen.csv", A / "dev_validation_robustness__frozen.csv"]
    assert all("test" not in p.name for p in srcs)
    am = pd.read_csv(srcs[0])
    ar = pd.read_csv(srcs[1])
    bm = pd.read_csv(C.METRICS / "validation_clean_metrics.csv")
    br = pd.read_csv(C.METRICS / "validation_robustness.csv")
    rows = []
    for m in ("B4cal", "XLMR", "B3o"):
        c = am[(am.model == m) & (am.condition == "CLEAN_ALL") & (am.version == "orig")].iloc[0]
        r = ar[(ar.model == m) & (ar.task.str.startswith("multi"))].set_index("condition")
        rows.append({"model_family": "A (Banglish)", "model": m, "binary_macro_f1": c.binary_macro_f1, "ml_macro_f1": c.ml_macro_f1,
                     "binary_ece": c.binary_ece, "ml_macro_ece": c.ml_macro_ece,
                     "syn_s2_relative_degradation_ml": r.loc["SYN-S2", "relative_degradation"] if "SYN-S2" in r.index else np.nan,
                     "typ_s2_relative_degradation_ml": r.loc["TYP-S2", "relative_degradation"] if "TYP-S2" in r.index else np.nan,
                     "source": srcs[0].name})
    for m in ("R9c", "F4c", "B2b_aug", "F1_B2bcal", "F5c"):
        c = bm[bm.model == m].iloc[0]
        r = br[br.model == m].set_index("condition")
        rows.append({"model_family": "B (Bangla script)", "model": m, "binary_macro_f1": c.binary_macro_f1, "ml_macro_f1": c.ml_macro_f1,
                     "binary_ece": c.binary_ece, "ml_macro_ece": c.ml_macro_ece,
                     "syn_s2_relative_degradation_ml": r.loc["SYN-S2", "ml_relative_degradation"],
                     "typ_s2_relative_degradation_ml": r.loc["TYP-S2", "ml_relative_degradation"],
                     "source": "validation_clean_metrics.csv / validation_robustness.csv"})
    t = pd.DataFrame(rows)
    DS._csv(t, C.DIAGNOSTICS / "model_a_vs_b_preliminary.csv")
    return t.round(4).to_dict("records")
