"""Phase 1 review corrections (findings A and B). Read-only with respect to Phase 1 artifacts."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .. import config
from . import gboot
from . import p2config as C

BASELINES = ["B1_word_LR", "B2a_charwb_LR", "B2b_char_LR", "B3_word+charwb_LR", "B4_word+charwb_SVM"]


def notebook_counts() -> dict:
    nb = json.loads(config.ORIGINAL_NOTEBOOK.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    ec = [c.get("execution_count") for c in code]
    nn = [e for e in ec if e is not None]
    return {"total_cells": len(nb["cells"]), "code_cells": len(code),
            "markdown_cells": sum(c["cell_type"] == "markdown" for c in nb["cells"]),
            "code_cells_with_execution_count": len(nn), "code_cells_without_execution_count": len(code) - len(nn),
            "min_execution_count": min(nn), "max_execution_count": max(nn),
            "missing_counts_between_min_and_max": sorted(set(range(min(nn), max(nn) + 1)) - set(nn)),
            "saved_error_outputs": sum(1 for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"),
            "execution_counts_monotonic": all(b > a for a, b in zip(nn, nn[1:]))}


def _load_pred(task, model):
    p = pd.read_csv(config.METRICS_DIR / "validation_predictions" / f"{task}__{model}.csv", encoding="utf-8-sig",
                    keep_default_na=False)
    return p


def group_bootstrap_phase1(val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-computes Phase 1 validation CIs with group resampling (+ source-block cluster sensitivity)."""
    v = val.set_index("pair_id")
    rows, pairs = [], []
    preds = {}
    for task in ("binary", "multilabel"):
        for m in BASELINES:
            p = _load_pred(task, m)
            if task == "binary":
                ids = p["pair_id"].values
                y, yhat = p["y_true"].values.astype(int), p["pred"].values.astype(int)
                fn = lambda a, b: f1_score(a, b, average="macro", zero_division=0)
            else:
                ids = p["pair_id"].values
                y = v.loc[ids, C.LABELS].values.astype(int)
                yhat = p[[f"pred__{l}" for l in C.LABELS]].values.astype(int)
                fn = lambda a, b: f1_score(a, b, average="macro", zero_division=0)
            groups = v.loc[ids, "group_id"].values
            blocks = (v.loc[ids, "source_row"].values // 500)
            preds[(task, m)] = (ids, y, yhat, groups, blocks, fn)
            g = gboot.group_bootstrap(fn, [y, yhat], groups, C.N_BOOT, seed=0)
            b = gboot.group_bootstrap(fn, [y, yhat], blocks, C.N_BOOT, seed=0)
            rows.append({"task": task, "model": m, "macro_f1": g["estimate"],
                         "group_ci_low": g["ci_low"], "group_ci_high": g["ci_high"], "n_groups": g["n_clusters"],
                         "block_ci_low": b["ci_low"], "block_ci_high": b["ci_high"], "n_blocks": b["n_clusters"]})
    for task, a, bm in [("binary", "B3_word+charwb_LR", "B4_word+charwb_SVM"),
                        ("binary", "B3_word+charwb_LR", "B2a_charwb_LR"),
                        ("multilabel", "B4_word+charwb_SVM", "B2a_charwb_LR"),
                        ("multilabel", "B4_word+charwb_SVM", "B3_word+charwb_LR"),
                        ("multilabel", "B2a_charwb_LR", "B3_word+charwb_LR")]:
        ids, y, ya, groups, blocks, fn = preds[(task, a)]
        ids_b, _, yb_, _, _, _ = preds[(task, bm)]
        assert (ids == ids_b).all()
        r = gboot.paired_group_bootstrap(fn, y, ya, yb_, groups, C.N_BOOT, seed=1)
        pairs.append({"task": task, "model_a": a, "model_b": bm, **r})
    return pd.DataFrame(rows), pd.DataFrame(pairs)
