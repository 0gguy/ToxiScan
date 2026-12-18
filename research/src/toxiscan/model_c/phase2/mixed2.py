"""Corrected out-of-fitting-sample mixed-script diagnostic (protocol section 8; replaces the invalid Prompt 1 classical rows).

110 constructed items from OFFICIAL VALIDATION pairs (never in any evaluated classifier's fitting data). Deterministic sampling
(sha256 rank, 11 toxic + 11 non-toxic per rule, round-robin over length terciles); no predictions consulted. Construction rules
M1-M5 reuse Prompt 1's definitions (``model_c.mixed``). Items are constructed, reused-validation DEVELOPMENT diagnostics - not
genuine mixed-script comments, not independent; labels are the source pair's (assumed preserved; human review pending).
"""
from __future__ import annotations

import hashlib
import unicodedata

import numpy as np
import pandas as pd

from ...model_b import unicode_prep as U
from .. import data as D
from .. import mixed as M1
from .. import textprep as TP
from . import cfg as C
from .io import csv, save_json

PER_RULE, PER_CLASS = 22, 11


def _key(t: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(t)).lower().split())


def _construct(rule, bl, bn, pid, h):
    pos = []
    if rule in ("M1", "M4", "M2"):
        base, other = (bn, bl) if rule != "M2" else (bl, bn)
        k = max(1, int(round(0.3 * len(base))))
        pos = sorted(M1._rng(pid, rule).choice(len(base), size=k, replace=False).tolist())
        toks = [other[i] if i in pos else base[i] for i in range(len(base))]
    elif rule == "M3":
        hh = len(bn) // 2
        toks, pos = bn[:hh] + bl[hh:], list(range(hh, len(bl)))
    else:
        toks, pos = [M1.FILLERS[int(h, 16) % len(M1.FILLERS)]] + bn, [0]
    return " ".join(toks), pos


def build() -> tuple[pd.DataFrame, dict]:
    d = D.load()
    val, tr = d["pairs_val"].copy(), d["pairs_train"]
    val = val[~val.flag_alignment_suspect.astype(bool)].copy()
    val["bl_tok"] = val.text_banglish.map(lambda t: U.p1(t).split())
    val["bn_tok"] = val.text_bangla.map(lambda t: U.p1(t).split())
    val["n_tok"] = val.bl_tok.map(len)
    val = val[(val.n_tok == val.bn_tok.map(len)) & val.n_tok.between(3, 30)].copy()
    q = np.quantile(val.n_tok, [1 / 3, 2 / 3])
    val["tercile"] = np.digitize(val.n_tok, q, right=True)
    val["h"] = val.pair_id.map(lambda p: hashlib.sha256(f"mc2-mixed|{p}".encode()).hexdigest())
    val["emo"] = val.text_banglish.map(U.has_emoji)
    used, items = set(), []
    for rule in M1.RULES:
        pool = val[(val.emo if rule == "M4" else ~val.emo) & ~val.pair_id.isin(used)].sort_values("h")
        for tox in (1, 0):
            sub = pool[pool[C.BINARY] == tox]
            queues = {t: list(sub[sub.tercile == t].index) for t in range(3)}
            picked, t = [], 0
            while len(picked) < PER_CLASS and any(queues.values()):
                if queues[t % 3]:
                    picked.append(queues[t % 3].pop(0))
                t += 1
            for ix in picked:
                r = val.loc[ix]
                used.add(r.pair_id)
                txt, pos = _construct(rule, r.bl_tok, r.bn_tok, r.pair_id, r.h)
                si = TP.script_info(txt)
                items.append({"item_id": f"MC2X{len(items):03d}", "rule": rule, "rule_description": M1.RULES[rule],
                              "source_pair_id": r.pair_id, "source_group_id": r.group_id, "length_tercile": int(r.tercile),
                              "n_tokens": int(r.n_tok), "text_banglish_source": U.p1(r.text_banglish), "text_bangla_source": U.p1(r.text_bangla),
                              "mixed_text": txt, "replaced_token_positions": "|".join(map(str, pos)),
                              "bengali_letter_share": si["bengali_share"], "detected_script": si["script"],
                              "intended_category": "mixed (constructed)", C.BINARY: int(r[C.BINARY]), **{l: int(r[l]) for l in C.LABELS},
                              "label_source": "source pair labels (assumed preserved)", "semantic_review_status": "pending",
                              "provenance": "constructed deterministically by the AI assistant from official validation pairs; not collected"})
    it = pd.DataFrame(items)
    train_keys = set(map(_key, tr.text_banglish)) | set(map(_key, tr.text_bangla))
    train_exact = set(tr.text_banglish) | set(tr.text_bangla)
    checks = {"n_items": len(it), "by_rule": it.rule.value_counts().to_dict(), "toxic_by_rule": it.groupby("rule")[C.BINARY].sum().to_dict(),
              "source_pairs_in_training": int(it.source_pair_id.isin(set(tr.pair_id)).sum()),
              "source_groups_in_training": int(it.source_group_id.isin(set(tr.group_id)).sum()),
              "exact_duplicate_in_training_text": int(it.mixed_text.isin(train_exact).sum()),
              "normalised_duplicate_in_training_text": int(it.mixed_text.map(_key).isin(train_keys).sum()),
              "unique_source_pairs": int(it.source_pair_id.nunique()),
              "detected_script_vs_intended": it.groupby(["rule", "detected_script"]).size().unstack(fill_value=0).to_dict("index"),
              "category_support": {l: int(it[l].sum()) for l in C.LABELS},
              "length_tercile_counts": it.length_tercile.value_counts().sort_index().to_dict(),
              "fitting_data_of_evaluated_models": "C3/C4/C3aug: official training partition; XLM-R R2/R9/R4/R5: FIT folds 0-3 only; "
                                                  "validation pairs are in none of them"}
    checks["all_out_of_fitting_sample"] = checks["source_pairs_in_training"] == 0 and checks["source_groups_in_training"] == 0 \
        and checks["exact_duplicate_in_training_text"] == 0 and checks["normalised_duplicate_in_training_text"] == 0
    return it, checks


def stage_mixed_build():
    C.ensure_dirs()
    it, checks = build()
    assert checks["all_out_of_fitting_sample"], checks
    csv(it, C.DIAGNOSTICS / "mixed_script_items_v2.csv", encoding="utf-8-sig")
    save_json(checks, C.DIAGNOSTICS / "mixed_script_items_v2_checks.json")
    return checks


def stage_mixed_secondary_fit_only():
    """Secondary matched-fitting comparison (protocol section 8): FIT-only C3 reference (fitted on folds 0-3, Platt on DEV_CAL)
    scored on Prompt 1's DEV-derived items. Out-of-fitting-sample for THIS refit only (DEV_CAL pairs informed its calibration);
    it never replaces testing the full-training deployment candidates (main v2 diagnostic)."""
    from .dev import calibrate, fit_scorer
    from ..metrics import fast_macro_f1 as MF
    d = D.load()
    it = pd.read_csv(C.P1 / "diagnostics/mixed_script_items.csv", encoding="utf-8-sig", keep_default_na=False)
    assert not set(it.source_pair_id) & set(d["pairs_fit"].pair_id)
    sc = fit_scorer(d["fit"])
    post, _ = calibrate(sc, d["dev_cal"], d["dev_cal"].text.tolist(), d)
    y, Y = it[C.BINARY].astype(int).values, it[C.LABELS].astype(int).values
    out = {}
    for col in ("mixed_text", "text_banglish_source", "text_bangla_source"):
        sb, sm, _ = sc.logits(it[col].tolist())
        pb, Pm, db, Dm = post.apply(sb, sm)
        out[col] = (pb, db, Dm)
    rows = []
    for scope, m in [("ALL", np.ones(len(it), bool))] + [(f"rule {r}", (it.rule == r).values) for r in sorted(it.rule.unique())]:
        rows.append({"model": "C3 FIT-only reference", "scope": scope, "n": int(m.sum()),
                     **{f"bin_acc_{t}": float((out[c][1][m] == y[m]).mean()) for t, c in
                        (("mixed", "mixed_text"), ("banglish", "text_banglish_source"), ("bangla", "text_bangla_source"))},
                     "ml_macro_f1_mixed_descriptive": MF(Y[m], out["mixed_text"][2][m]),
                     "mean_abs_dp_vs_bangla": float(np.abs(out["mixed_text"][0][m] - out["text_bangla_source"][0][m]).mean())})
    t = pd.DataFrame(rows)
    csv(t, C.DIAGNOSTICS / "mixed_script_p1_items_fit_only_C3.csv")
    return t.round(3).to_dict("records")
