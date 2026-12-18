"""Leakage-safe classical/neural probability ensemble (protocol sections 2 and 8).

P = alpha * P(classical_B3_matched) + (1 - alpha) * P(XLM-R), alpha in {0, .25, .5, .75, 1}.
Both members were fitted on FIT only, so DEV_CAL is held out for both. Full-training B3o is NOT used:
its DEV_CAL predictions would be in-sample.

Selection: 4-part group cross-fit on DEV_CAL. In each fold the members' Platt / temperature calibrators
and the ensemble thresholds are re-fitted on the other three parts; the held-out part is scored. Binary
alpha maximises cross-fit binary macro-F1; the shared label alpha maximises cross-fit multi-label macro-F1.
Ties within 0.003 go to the larger alpha (more classical = cheaper).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from ..phase2 import postproc as pp
from ..phase2 import thresholds as th
from . import p3config as C

GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
TIE = 0.003


def _blend(a, x, y):
    return a * x + (1 - a) * y


def select(raw_c: tuple, raw_n: tuple, yb, Ym, parts, method_c="platt", method_n="temperature") -> dict:
    sbc, Smc = raw_c
    sbn, Smn = raw_n
    n = len(yb)
    cf = {a: {"pb": np.zeros(n), "Pm": np.zeros((n, Ym.shape[1])), "db": np.zeros(n, int),
              "Dm": np.zeros((n, Ym.shape[1]), int)} for a in GRID}
    for k in np.unique(parts):
        tr, te = parts != k, parts == k
        cc = pp.fit_calibrator(method_c, sbc[tr], yb[tr], Smc[tr], Ym[tr])
        cn = pp.fit_calibrator(method_n, sbn[tr], yb[tr], Smn[tr], Ym[tr])
        pc, Pc = pp.apply_calibrator(cc, sbc, Smc)
        pn, Pn = pp.apply_calibrator(cn, sbn, Smn)
        for a in GRID:
            pb, Pm = _blend(a, pc, pn), _blend(a, Pc, Pn)
            t = th.fit_thresholds(yb[tr], pb[tr], Ym[tr], Pm[tr], parts[tr])
            cf[a]["pb"][te], cf[a]["Pm"][te] = pb[te], Pm[te]
            cf[a]["db"][te] = (pb[te] >= t["binary_threshold"]).astype(int)
            cf[a]["Dm"][te] = th.apply(Pm[te], [t["multilabel_thresholds"][l] for l in C.LABELS])
    scores = {a: {"binary_macro_f1": float(f1_score(yb, cf[a]["db"], average="macro")),
                  "ml_macro_f1": float(f1_score(Ym, cf[a]["Dm"], average="macro", zero_division=0))} for a in GRID}

    def pick(key):
        best = max(s[key] for s in scores.values())
        return max(a for a in GRID if scores[a][key] >= best - TIE)

    return {"alpha_binary": pick("binary_macro_f1"), "alpha_multilabel": pick("ml_macro_f1"),
            "crossfit_scores": {str(a): s for a, s in scores.items()}, "grid": GRID, "tie_margin": TIE}


def final_config(sel: dict, pc, Pc, pn, Pn, yb, Ym, parts) -> dict:
    """Thresholds for the chosen alphas on all DEV_CAL rows (members' frozen calibrators)."""
    pb = _blend(sel["alpha_binary"], pc, pn)
    Pm = _blend(sel["alpha_multilabel"], Pc, Pn)
    t = th.fit_thresholds(yb, pb, Ym, Pm, parts)
    return {**sel, "thresholds": t, "members": {"classical": "classical_B3_matched", "neural": "xlmr_E0_pw-sqrt_s42"},
            "member_calibration": "each member's frozen Phase 2 calibrator (fitted on DEV_CAL)",
            "xlmr_precision": "float32"}
