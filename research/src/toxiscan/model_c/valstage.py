"""Frozen-finalist freeze and the ONE controlled official-validation comparison (Model C).

Order enforced: (1) ``freeze_finalists`` writes configs/finalists_frozen.json (model ids, architecture, fitting roles,
calibration, thresholds, preprocessing, device/precision, SHA-256 of every bundle file and referenced weights,
selection rationale); (2) ``validation`` refuses to run if logs/validation_ledger.jsonl already has a start event,
appends a hash-chained start record, re-verifies every frozen hash, scores the 3,064 validation instances
(1,532 pairs) on CPU fp32, saves pair-aligned predictions (NumPy Unicode IDs, allow_pickle=False) and appends a
completion record with output hashes. The validation partition was already used by Models A/B (development evidence).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import cfg as C
from . import data as D
from . import declog as L
from . import metrics as M
from .scoring import load_bundle_scorer, sha256
from . import textprep as TP

FROZEN = C.CONFIGS / "finalists_frozen.json"
LEDGER = C.LOGS / "validation_ledger.jsonl"
VALPRED = C.PREDICTIONS / "validation"


def bundle_hashes(b: Path) -> dict:
    h = {p.relative_to(b).as_posix(): sha256(p) for p in sorted(b.rglob("*")) if p.is_file()}
    ref = b / "WEIGHTS_REFERENCE.json"
    if ref.exists():
        r = json.loads(ref.read_text(encoding="utf-8"))
        h["referenced_weights:" + r["weights"]] = sha256(C.ROOT / r["weights"])
    return h


ROLE = {
    "mc_charcnn_T3_pw-sqrt_s42": ("R1", "lightweight neural reference (CharCNN, combined)"),
    "mc_xlmr_T3_s42": ("R2", "principal unified transformer (XLM-R, combined T3)"),
    "mc_xlmr_T1_s42": ("R4", "matched neural control: XLM-R Banglish-only (step-matched)"),
    "mc_xlmr_T2_s42": ("R5", "matched neural control: XLM-R Bangla-only (step-matched)"),
    "mc_xlmr_T4_s42": ("R6", "instance-matched combined control (one representation per pair)"),
    "mc_xlmr_T3_cons0.5_s42": ("R7", "paired-consistency objective (XLM-R combined)"),
    "mc_xlmr_T3_pw-sqrt_s42": ("R7", "class-weighting comparison (XLM-R combined, pos_weight sqrt)"),
    "mc_xlmr_T3_s17": ("R8", "seed-17 stability repeat (never selectable retrospectively)"),
}


def finalists() -> dict:
    from .postcal import classical_finalists
    cf = classical_finalists()
    sel = cf["selection"]
    out = {}
    from .classical import FAMILIES
    for key, spec in cf["finalists"].items():
        fam, cond = spec["family"], spec["cond"]
        name = FAMILIES[fam]["id"] + ("" if cond == "T3" else f"_{cond}_{'banglish' if cond == 'T1' else 'bangla'}_only")
        role = {"T3": ("unified classical (" + ("strongest recipe" if fam == sel["strongest_recipe"] else
                                                ("best LR" if fam == sel["best_lr_family"] else "SVM")) + ")"),
                "T1": "matched classical control: Banglish-only (strongest recipe)",
                "T2": "matched classical control: Bangla-only (strongest recipe)"}[cond]
        if cond == "T3" and fam == sel["best_lr_family"] and fam == sel["strongest_recipe"]:
            role = "unified classical (strongest recipe = best LR)"
        out[name] = {"bundle": C.MODELS / name, "role": role, "condition": cond}
    for e in L.read("neural_runs.jsonl"):
        if e["event"] == "completed":
            rid, role = ROLE[e["name"]]
            out[e["name"]] = {"bundle": C.MODELS / e["name"], "role": f"{rid}: {role}",
                              "condition": json.loads((C.MODELS / e["name"] / "model_config.json").read_text())["condition"]}
    return out


def stage_freeze_finalists():
    if FROZEN.exists():
        raise SystemExit("REFUSED: finalists already frozen")
    rec = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "split_fingerprint": C.SPLIT_FINGERPRINT,
           "selection_rationale": "bounded shortlist fixed by the protocol before validation: best unified LR family, unified SVM, "
                                  "Banglish-only / Bangla-only controls of the strongest classical recipe, and every completed "
                                  "neural run (R1 CharCNN reference, R2 principal XLM-R, R4/R5 matched specialists, R6 "
                                  "instance-matched control, R7 comparison, R8 seed repeat). No exploratory checkpoint is added.",
           "device_precision": "CPU float32 for every model (neural CPU-fp32 calibration); long neural inputs scored with the "
                               "overlapping-window max-logit policy", "finalists": {}}
    for n, f in finalists().items():
        b = f["bundle"]
        cfg = json.loads((b / "model_config.json").read_text(encoding="utf-8"))
        calj = json.loads((b / "calibration.json").read_text(encoding="utf-8"))
        thr = json.loads((b / "thresholds.json").read_text(encoding="utf-8"))
        rec["finalists"][n] = {"bundle": b.relative_to(C.ROOT).as_posix(), "role": f["role"], "arch": cfg["arch"],
                               "condition": f["condition"], "fitting_data": cfg.get("fitting_data"),
                               "calibration_data": cfg.get("calibration_data"), "preprocessing": f"{cfg['prep']}{cfg['emoji']}",
                               "calibration_policy": calj["policy"], "binary_threshold": thr["binary_threshold"],
                               "multilabel_policy": thr["multilabel_policy"], "model_version": cfg["model_version"],
                               "files_sha256": bundle_hashes(b)}
    FROZEN.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    L.decision("MC-DEC-FREEZE", f"{len(rec['finalists'])} finalists frozen before validation scoring",
               finalists=list(rec["finalists"]), frozen_sha256=sha256(FROZEN))
    return {n: v["role"] for n, v in rec["finalists"].items()}


def _ledger(entry: dict):
    prev = LEDGER.read_bytes() if LEDGER.exists() else b""
    entry = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **entry, "previous_ledger_sha256": hashlib.sha256(prev).hexdigest()}
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def ledger_started() -> bool:
    return LEDGER.exists() and any(json.loads(l).get("event") == "validation_scoring_started"
                                   for l in LEDGER.read_text(encoding="utf-8").splitlines() if l.strip())


def stage_validation():
    if ledger_started():
        raise SystemExit("REFUSED: Model C frozen finalists were already scored on validation (see ledger)")
    rec = json.loads(FROZEN.read_text(encoding="utf-8"))
    d = D.load()
    val = d["val"]
    assert set(val.partition) == {"validation"} and len(val) == 3064 and val.pair_id.nunique() == 1532
    _ledger({"event": "validation_scoring_started", "partition": "official_validation", "n_pairs": 1532, "n_instances": 3064,
             "finalists": list(rec["finalists"]), "frozen_record_sha256": sha256(FROZEN)})
    VALPRED.mkdir(parents=True, exist_ok=True)
    route = np.array([TP.script_info(TP.preprocess(t, "P1"))["route_script"] or "banglish" for t in val.text])
    rows, per_rows, outputs = [], [], {}
    for name, f in rec["finalists"].items():
        b = C.ROOT / f["bundle"]
        assert bundle_hashes(b) == f["files_sha256"], f"{name} changed after freezing"
        scorer, post, cfg = load_bundle_scorer(b, "cpu", "fp32")
        t0 = time.perf_counter()
        sb, sm, nw = scorer.logits(val.text.tolist())
        secs = time.perf_counter() - t0
        pb, Pm, db, Dm = post.apply(sb, sm, route)
        p = VALPRED / f"validation__{name}.npz"
        np.savez(p, instance_id=np.asarray(val.instance_id.values, dtype="U"), pair_id=np.asarray(val.pair_id.values, dtype="U"),
                 script=np.asarray(val.script.values, dtype="U"), raw_binary=sb, raw_multilabel=sm, p_toxic=pb, p_labels=Pm,
                 decision_toxic=db, decision_labels=Dm, n_windows=nw)
        outputs[p.name] = sha256(p)
        r, per = M.by_script(val, pb, Pm, db, Dm)
        rows.append({"model": name, "role": f["role"], "arch": f["arch"], "condition": f["condition"],
                     "policy": f["calibration_policy"], "cpu_scoring_seconds": secs, "n_chunked": int((nw > 1).sum()), **r})
        per_rows += [{"model": name, **x} for x in per]
        print(f"validation {name}: balanced ML {r['balanced__ml_macro_f1']:.4f} ({secs:.0f}s)")
        del scorer
    _ledger({"event": "validation_scoring_completed", "finalists": list(rec["finalists"]), "outputs_sha256": outputs})
    res = pd.DataFrame(rows)
    res.to_csv(C.METRICS / "validation_metrics_by_script.csv", index=False)
    pd.DataFrame(per_rows).to_csv(C.METRICS / "validation_per_label.csv", index=False)
    cols = ["model", "arch", "condition", "balanced__ml_macro_f1", "banglish__ml_macro_f1", "bangla__ml_macro_f1",
            "pooled__ml_macro_f1", "worst__ml_macro_f1", "gap__ml_macro_f1", "balanced__binary_macro_f1"]
    return res[cols].sort_values("balanced__ml_macro_f1", ascending=False).round(4).to_dict("records")


def load_val_preds(name: str) -> dict:
    z = np.load(VALPRED / f"validation__{name}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}
