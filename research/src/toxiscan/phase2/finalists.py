"""Official-validation evaluation of FROZEN finalists.

Order enforced by ``evaluate_finalists``:
  1. ``freeze`` writes configs/finalists_frozen.json with the SHA-256 of every file in each bundle
     (weights, calibrator, thresholds, configuration) and the selection criteria;
  2. a ledger entry is appended to logs/validation_ledger.jsonl;
  3. only then are validation texts scored. The frozen hashes are re-checked before scoring.
The validation partition was already used in Phase 1, so it is a development comparison set,
not an independent confirmation set.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import evaluation as ev
from ..utils import sha256_file
from . import calibration as cal
from . import p2config as C
from .inference import ToxiScanPredictor


def bundle_hashes(bundle: Path) -> dict:
    return {str(p.relative_to(bundle)).replace("\\", "/"): sha256_file(p)
            for p in sorted(bundle.rglob("*")) if p.is_file()}


def freeze(finalists: dict, criteria: str) -> dict:
    rec = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "selection_criteria": criteria,
           "finalists": {n: {"bundle": str(Path(b).relative_to(C.P2.parent.parent)).replace("\\", "/"),
                             "files_sha256": bundle_hashes(Path(b))} for n, b in finalists.items()}}
    (C.CONFIGS / "finalists_frozen.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def ledger(entry: dict):
    entry = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}
    with open(C.LOGS / "validation_ledger.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _metrics(val, pb, Pm, db, Dm, prefix):
    yb, Y = val[C.BINARY].values, val[C.LABELS].values
    b = ev.binary_metrics(yb, db, pb)
    m, per = ev.multilabel_metrics(Y, Dm, Pm, C.LABELS)
    tox = yb == 1
    mt, _ = ev.multilabel_metrics(Y[tox], Dm[tox], Pm[tox], C.LABELS)
    row = {f"{prefix}binary_{k}": v for k, v in b.items()}
    row.update({f"{prefix}ml_{k}": v for k, v in m.items()})
    row.update({f"{prefix}ml_toxic_only_{k}": mt[k] for k in ("macro_f1", "micro_f1", "macro_recall", "macro_precision")})
    return row, per


def evaluate_finalists(finalists: dict, val: pd.DataFrame, criteria: str, device="cuda") -> dict:
    rec = freeze(finalists, criteria)
    ledger({"access": "official_validation", "purpose": "frozen finalist comparison",
            "finalists": list(finalists), "frozen_record": "configs/finalists_frozen.json"})
    rows, per_rows, preds = [], [], {}
    for name, b in finalists.items():
        assert bundle_hashes(Path(b)) == rec["finalists"][name]["files_sha256"], f"{name} changed after freezing"
        p = ToxiScanPredictor(b, device=device if json.loads((Path(b) / "model_config.json").read_text())["arch"] != "classical" else "cpu")
        texts = val[C.TEXT].tolist()
        t0 = time.perf_counter()
        sb, sm = p.raw_scores(texts)
        secs = time.perf_counter() - t0
        pb, Pm = p.predict_proba(texts)
        db, Dm = p.decide(pb, Pm)
        score_type = p.cfg.get("score_type", "logit")
        # "default" decisions: raw score 0 (= probability 0.5 for logits/log-odds, margin 0 for SVM)
        d0b, D0m = (sb >= 0).astype(int), (sm >= 0).astype(int)
        row = {"model": name, "arch": p.arch, "score_type": score_type,
               "binary_threshold": p.t_bin, "ml_policy": p.thr["multilabel_policy"],
               "val_scoring_seconds": secs, "device": p.device}
        r_def, per_def = _metrics(val, pb, Pm, d0b, D0m, "default_")
        r_tun, per_tun = _metrics(val, pb, Pm, db, Dm, "tuned_")
        row.update(r_def); row.update(r_tun)
        cs = cal.calibration_summary(val[C.BINARY].values, pb, val[C.LABELS].values, Pm)
        row.update({f"calibrated_{k}": v for k, v in cs.items() if k != "per_label"})
        if score_type != "margin":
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
        out = pd.DataFrame({"pair_id": val["pair_id"].values, "raw_binary_score": sb, "p_toxic": pb,
                            "decision_toxic": db, "default_decision_toxic": d0b, "y_toxic": val[C.BINARY].values})
        for j, lab in enumerate(C.LABELS):
            out[f"raw__{lab}"] = sm[:, j]; out[f"p__{lab}"] = Pm[:, j]
            out[f"dec__{lab}"] = Dm[:, j]; out[f"y__{lab}"] = val[lab].values
        out.to_csv(C.PREDICTIONS / f"validation__{name}.csv", index=False, encoding="utf-8-sig")
    return {"summary": pd.DataFrame(rows), "per_label": pd.DataFrame(per_rows), "preds": preds}
