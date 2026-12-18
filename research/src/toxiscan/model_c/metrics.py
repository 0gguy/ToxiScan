"""Model C metric definitions (consistent with Models A/B): every metric for Banglish, Bangla and pooled instances,
plus the balanced-script mean, worst script and gap. Source-PAIR counts and text-INSTANCE counts are both reported.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from .. import evaluation as ev
from ..phase2 import calibration as cal
from . import cfg as C


def full(yb, Ym, pb, Pm, db, Dm) -> tuple[dict, list]:
    b = ev.binary_metrics(yb, db, pb)
    b["fpr"] = b["fp"] / max(1, b["fp"] + b["tn"])
    b["fnr"] = b["fn"] / max(1, b["fn"] + b["tp"])
    m, per = ev.multilabel_metrics(Ym, Dm, Pm, C.LABELS)
    m["sample_f1"] = float(f1_score(Ym, Dm, average="samples", zero_division=0))
    m["true_cardinality"] = float(Ym.sum(1).mean())
    m["pred_cardinality"] = float(Dm.sum(1).mean())
    tox = yb == 1
    mt, _ = ev.multilabel_metrics(Ym[tox], Dm[tox], Pm[tox], C.LABELS)
    cs = cal.calibration_summary(yb, pb, Ym, Pm)
    row = {f"binary_{k}": v for k, v in b.items()}
    row.update({f"ml_{k}": v for k, v in m.items()})
    row.update({f"ml_toxic_only_{k}": mt[k] for k in ("macro_f1", "micro_f1", "macro_precision", "macro_recall")})
    row.update({f"cal_{k}": v for k, v in cs.items() if k != "per_label"})
    per = per.assign(ece=[cs["per_label"][l]["ece"] for l in per.label])
    return row, per.to_dict("records")


def by_script(df, pb, Pm, db, Dm) -> tuple[dict, list]:
    """Rows for banglish / bangla / pooled + derived balanced, worst, gap (keys prefixed by scope)."""
    yb, Ym = df[C.BINARY].values, df[C.LABELS].values
    script = df.script.values
    out, per_rows = {}, []
    for scope in ("banglish", "bangla", "pooled"):
        m = np.ones(len(df), bool) if scope == "pooled" else script == scope
        r, per = full(yb[m], Ym[m], pb[m], Pm[m], db[m], Dm[m])
        r["n_instances"], r["n_pairs"] = int(m.sum()), int(df.pair_id[m].nunique())
        out.update({f"{scope}__{k}": v for k, v in r.items()})
        per_rows += [{"scope": scope, **p} for p in per]
    for k in ("ml_macro_f1", "binary_macro_f1", "ml_micro_f1", "cal_binary_ece", "cal_ml_macro_ece", "ml_macro_average_precision"):
        a, b = out[f"banglish__{k}"], out[f"bangla__{k}"]
        out[f"balanced__{k}"] = (a + b) / 2
        out[f"worst__{k}"] = min(a, b) if "ece" not in k else max(a, b)
        out[f"gap__{k}"] = abs(a - b)
    return out, per_rows


def fast_macro_f1(y, d) -> float:
    """sklearn f1_score(average='macro', zero_division=0), vectorised for the bootstrap (binary 1-D or multilabel 2-D)."""
    y, d = np.asarray(y), np.asarray(d)
    if y.ndim == 1:
        y, d = np.column_stack([1 - y, y]), np.column_stack([1 - d, d])
        present = (y.sum(0) + d.sum(0)) > 0
    else:
        present = np.ones(y.shape[1], bool)
    tp = (y * d).sum(0); fp = ((1 - y) * d).sum(0); fn = (y * (1 - d)).sum(0)
    den = 2 * tp + fp + fn
    f = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return float(f[present].mean())
