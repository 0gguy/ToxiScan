"""Frozen-finalist evaluation on the OFFICIAL VALIDATION partition (Model B, one controlled comparison).

Order enforced by ``evaluate_finalists``:
 1. ``freeze`` writes configs/finalists_frozen.json with SHA-256 of every bundle file, the configuration,
    the data roles and the selection reason;
 2. a ledger entry is appended to logs/validation_ledger.jsonl (refuses a second scoring of the same
    frozen record);
 3. only then are validation texts scored; frozen hashes are re-checked immediately before scoring.
The validation partition was already used for Model A development: it is a development comparison set.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .. import evaluation as ev
from ..phase2 import calibration as cal
from ..phase2 import gboot
from ..utils import sha256_file
from . import mb_config as C
from .inference import ToxiScanBDevelopmentPredictor

FROZEN = C.CONFIGS / "finalists_frozen.json"
LEDGER = C.LOGS / "validation_ledger.jsonl"


def bundle_hashes(bundle: Path) -> dict:
    return {p.relative_to(bundle).as_posix(): sha256_file(p) for p in sorted(Path(bundle).rglob("*")) if p.is_file()}


def freeze(finalists: dict, reasons: dict, criteria: str) -> dict:
    rec = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "selection_criteria": criteria,
           "finalists": {}}
    for n, b in finalists.items():
        cfgj = json.loads((Path(b) / "model_config.json").read_text(encoding="utf-8"))
        rec["finalists"][n] = {"bundle": Path(b).relative_to(C.ROOT).as_posix(), "role": reasons[n],
                               "model_version": cfgj["model_version"], "arch": cfgj["arch"],
                               "preprocessing": cfgj.get("prep", cfgj.get("preprocessing")), "emoji": cfgj.get("emoji"),
                               "files_sha256": bundle_hashes(Path(b))}
    FROZEN.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def ledger(entry: dict):
    prev = LEDGER.read_bytes() if LEDGER.exists() else b""
    entry = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **entry,
             "previous_ledger_sha256": hashlib.sha256(prev).hexdigest()}
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _metrics(val, pb, Pm, db, Dm, prefix):
    yb, Y = val[C.BINARY].values, val[C.LABELS].values
    b = ev.binary_metrics(yb, db, pb)
    b["false_positive_rate"] = b["fp"] / max(1, b["fp"] + b["tn"])
    b["false_negative_rate"] = b["fn"] / max(1, b["fn"] + b["tp"])
    m, per = ev.multilabel_metrics(Y, Dm, Pm, C.LABELS)
    m["sample_f1"] = float(f1_score(Y, Dm, average="samples", zero_division=0))
    m["true_mean_cardinality"] = float(Y.sum(1).mean())
    m["pred_mean_cardinality"] = float(Dm.sum(1).mean())
    tox = yb == 1
    mt, _ = ev.multilabel_metrics(Y[tox], Dm[tox], Pm[tox], C.LABELS)
    row = {f"{prefix}binary_{k}": v for k, v in b.items()}
    row.update({f"{prefix}ml_{k}": v for k, v in m.items()})
    row.update({f"{prefix}ml_toxic_only_{k}": mt[k] for k in ("macro_f1", "micro_f1", "macro_recall", "macro_precision")})
    return row, per


def evaluate_finalists(finalists: dict, reasons: dict, val: pd.DataFrame, criteria: str, neural_device="cuda") -> dict:
    assert "test" not in set(val.partition) and set(val.partition) == {"validation"}
    if LEDGER.exists() and any(json.loads(l).get("event") == "validation_scoring_started"
                               for l in LEDGER.read_text(encoding="utf-8").splitlines() if l.strip()):
        raise SystemExit("REFUSED: frozen finalists were already scored on validation (see ledger)")
    rec = freeze(finalists, reasons, criteria)
    ledger({"event": "validation_scoring_started", "partition": "official_validation", "n": int(len(val)),
            "finalists": list(finalists), "frozen_record_sha256": sha256_file(FROZEN)})
    rows, per_rows, preds = [], [], {}
    texts = val[C.TEXT].tolist()
    for name, b in finalists.items():
        assert bundle_hashes(Path(b)) == rec["finalists"][name]["files_sha256"], f"{name} changed after freezing"
        arch = rec["finalists"][name]["arch"]
        p = ToxiScanBDevelopmentPredictor(b, device="cpu" if arch == "classical" else neural_device)
        t0 = time.perf_counter()
        sb, sm = p.raw_scores(texts)
        secs = time.perf_counter() - t0
        pb, Pm = apply(p, sb, sm)
        db, Dm = p.decide(pb, Pm)
        stype = p.cfg.get("score_type", "logit")
        d0b, D0m = (sb >= 0).astype(int), (sm >= 0).astype(int)      # default: p=0.5 (logits/log-odds), margin 0 (SVM)
        row = {"model": name, "role": reasons[name], "arch": arch, "score_type": stype, "binary_threshold": p.t_bin,
               "ml_policy": p.thr["multilabel_policy"], "val_scoring_seconds": secs, "device": p.device}
        r_def, per_def = _metrics(val, pb, Pm, d0b, D0m, "default_")
        r_tun, per_tun = _metrics(val, pb, Pm, db, Dm, "tuned_")
        row.update(r_def); row.update(r_tun)
        cs = cal.calibration_summary(val[C.BINARY].values, pb, val[C.LABELS].values, Pm)
        row.update({f"calibrated_{k}": v for k, v in cs.items() if k != "per_label"})
        if stype != "margin":
            rs = cal.calibration_summary(val[C.BINARY].values, cal.sigmoid(sb), val[C.LABELS].values, cal.sigmoid(sm))
            row.update({f"raw_{k}": v for k, v in rs.items() if k != "per_label"})
            for lab, v in rs["per_label"].items():
                per_rows.append({"model": name, "label": lab, "kind": "raw_calibration", **v})
        for lab, v in cs["per_label"].items():
            per_rows.append({"model": name, "label": lab, "kind": "calibrated_calibration", **v})
        for kind, per in (("default_threshold", per_def), ("tuned_threshold", per_tun)):
            for _, pr in per.iterrows():
                per_rows.append({"model": name, "kind": kind, **pr.to_dict()})
        rows.append(row)
        preds[name] = {"sb": sb, "sm": sm, "pb": pb, "Pm": Pm, "db": db, "Dm": Dm, "d0b": d0b, "D0m": D0m}
        np.savez(C.PREDICTIONS / f"validation__{name}.npz", pair_id=np.asarray(val.pair_id.values, dtype="U"),
                 raw_binary=np.asarray(sb, float), raw_multilabel=np.asarray(sm, float), p_toxic=pb, p_labels=Pm,
                 decision_toxic=db, decision_labels=Dm)
        del p
    ledger({"event": "validation_scoring_completed", "finalists": list(finalists),
            "outputs": {f"validation__{n}.npz": sha256_file(C.PREDICTIONS / f"validation__{n}.npz") for n in finalists}})
    return {"summary": pd.DataFrame(rows), "per_label": pd.DataFrame(per_rows), "preds": preds}


def apply(p, sb, sm):
    from ..phase2.postproc import apply_calibrator
    return apply_calibrator(p.calibrator, sb, sm)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def fast_macro_f1(y, d) -> float:
    """Exactly sklearn f1_score(average="macro", zero_division=0) for binary 1-D (both classes) or
    multilabel 2-D indicator input; vectorised for the bootstrap."""
    y, d = np.asarray(y), np.asarray(d)
    if y.ndim == 1:
        y, d = np.column_stack([1 - y, y]), np.column_stack([1 - d, d])
        present = (y.sum(0) + d.sum(0)) > 0          # sklearn: binary macro averages classes present in y or pred
    else:
        present = np.ones(y.shape[1], bool)           # multilabel macro averages every column
    tp = (y * d).sum(0); fp = ((1 - y) * d).sum(0); fn = (y * (1 - d)).sum(0)
    den = 2 * tp + fp + fn
    f = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return float(f[present].mean())


def bootstrap_tables(res: dict, val: pd.DataFrame, primary: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CIs (group bootstrap; block sensitivity) and paired differences. ``primary``: id -> (model_a, model_b)."""
    groups, blocks = val.group_id.values, (val.source_row.values // 500)
    yb, Y = val[C.BINARY].values, val[C.LABELS].values
    mf = fast_macro_f1
    ci = []
    for name, p in res["preds"].items():
        for metric, y, dec in (("binary_macro_f1", yb, p["db"]), ("ml_macro_f1", Y, p["Dm"])):
            g = gboot.group_bootstrap(mf, [y, dec], groups, C.N_BOOT, seed=0)
            bl = gboot.group_bootstrap(mf, [y, dec], blocks, C.N_BOOT, seed=0)
            ci.append({"model": name, "metric": metric, "estimate": g["estimate"], "ci_low": g["ci_low"],
                       "ci_high": g["ci_high"], "block_ci_low": bl["ci_low"], "block_ci_high": bl["ci_high"],
                       "n_groups": g["n_clusters"], "n_blocks": bl["n_clusters"], "n": len(y)})
    names = list(res["preds"])
    pairs = []
    for i, a in enumerate(names):
        for bname in names[i + 1:]:
            for metric, y, key in (("binary_macro_f1", yb, "db"), ("ml_macro_f1", Y, "Dm")):
                r = gboot.paired_group_bootstrap(mf, y, res["preds"][a][key], res["preds"][bname][key], groups, C.N_BOOT, seed=1)
                p_two = 2 * min(r["prop_boot_diff_le_0"], 1 - r["prop_boot_diff_le_0"])
                pairs.append({"metric": metric, "model_a": a, "model_b": bname, **r, "p_two_sided_boot": min(1.0, p_two)})
    pairs = pd.DataFrame(pairs)
    pairs["primary_id"] = ""
    pv = {}
    for pid, (a, b) in primary.items():
        m = (pairs.metric == "ml_macro_f1") & (((pairs.model_a == a) & (pairs.model_b == b)) | ((pairs.model_a == b) & (pairs.model_b == a)))
        if m.any():
            pairs.loc[m, "primary_id"] = pid
            pv[pid] = float(pairs.loc[m, "p_two_sided_boot"].iloc[0])
    hp = holm(pv)
    pairs["p_holm"] = pairs.primary_id.map(hp)
    return pd.DataFrame(ci), pairs
