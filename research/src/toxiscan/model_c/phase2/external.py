"""Independent external evaluation of FROZEN Model C candidates (protocol section 13) - binary only, scored once.

TB-OLID (Banglish romanised; AGPL-3.0 data; OLID level-A offensive) and BOC (Bangla script; Mendeley 9xjx8twk8p; 'not bully' vs
troll/sexual/religious/threat) - the copies verified by Models A/B are reused (no new download). Overlap with permitted internal
text (training + validation, both scripts) is re-checked with the specialists' own exact / normalised / char-TF-IDF near-duplicate
functions and overlapping rows are removed. Internal held-out overlap is NOT computed here (test text is never read); complete
independence is therefore not established. Mendeley 58sff5bdxd (shared origin) and Karim v2 (2.2% overlap) stay deferred.
No retuning, recalibration or switching; frozen thresholds/calibrators; separate per-dataset results (no synthetic balanced score).
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from ...model_b.phase2 import external as EB
from ...phase2 import calibration as cal
from ...phase3 import external as EA
from .. import data as D
from ..scoring import load_bundle_scorer
from ..valstage import bundle_hashes
from . import cfg as C
from .io import csv, load_json, save_json, sha

LEDGER = C.LOGS / "external_ledger.jsonl"
SELECTION = C.CONFIGS / "provisional_model_selection.json"


def _ledger(entry):
    prev = LEDGER.read_bytes() if LEDGER.exists() else b""
    entry = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **entry, "previous_ledger_sha256": hashlib.sha256(prev).hexdigest()}
    with open(LEDGER, "ab") as f:
        f.write((json.dumps(entry) + "\n").encode("utf-8"))


def datasets(d) -> tuple[dict, dict]:
    tr_va = pd.concat([d["pairs_train"], d["pairs_val"]], ignore_index=True)
    bl, bn = tr_va.text_banglish.astype(str).tolist(), tr_va.text_bangla.astype(str).tolist()
    audit = {}
    tb = EA.load("tb_olid")
    ov = EA.overlap(tb, bl, "internal_banglish").merge(EA.overlap(tb, bn, "internal_bangla"), on="ext_id")
    dup = EA.internal_duplicates(tb).values
    anyov = (ov.exact_internal_banglish | ov.normalised_internal_banglish | ov.near_internal_banglish
             | ov.exact_internal_bangla | ov.normalised_internal_bangla | ov.near_internal_bangla).values
    audit["tb_olid"] = {"n": len(tb), "exact": int(ov.exact_internal_banglish.sum()), "normalised": int(ov.normalised_internal_banglish.sum()),
                        "near_duplicate": int(ov.near_internal_banglish.sum()), "any_internal_overlap": int(anyov.sum()),
                        "internal_duplicates_or_empty": int(dup.sum()), "excluded": int((anyov | dup).sum()),
                        "licence": "AGPL-3.0 (repository LICENSE)", "label": "offensive_gold O -> 1, N -> 0",
                        "file_sha256": {f: sha(EA.RAW / "tb_olid" / f"{f}.json") for f in ("train", "test")}}
    tb_keep = tb[~(anyov | dup)].reset_index(drop=True)
    boc = EB.load_boc()
    ovb = EB.overlap(boc, bn)
    prev = pd.read_csv(C.ROOT / "artifacts/model_b/phase2/external/overlap_boc.csv")
    audit["boc"] = {"n": len(boc), "exact": int(ovb.exact_overlap.sum()), "normalised": int(ovb.normalised_overlap.sum()),
                    "near_duplicate": int(ovb.near_duplicate.sum()), "any_internal_overlap": int(ovb.any_overlap.sum()),
                    "exact_overlap_with_internal_banglish": int(boc.text.isin(set(bl)).sum()),
                    "same_rows_as_model_b_audit": bool(set(ovb.ext_id[ovb.any_overlap]) == set(prev.ext_id[prev.any_overlap])),
                    "licence": "see Model B external provenance (Mendeley 9xjx8twk8p metadata)", "label": "not bully -> 0, else -> 1",
                    "file_sha256": EB.BOC_SHA}
    boc_keep = boc[~ovb.any_overlap.values].reset_index(drop=True)
    audit["internal_reference"] = "training (7,092) + validation (1,532) pairs, both scripts; held-out test never read (overlap unknown)"
    audit["deferred"] = {"mendeley_58sff5bdxd": "shared origin with the ToxiScan corpus (Model A found 277 exact / 435 near overlaps with "
                                                "development text) -> deferred to the coordinated evaluation",
                         "karim_v2": "2.2% internal overlap (> 1% policy) -> deferred (Model B decision)"}
    return {"tb_olid": tb_keep.rename(columns={"is_toxic_ext": "is_toxic"}), "boc": boc_keep}, audit


def binary_metrics(y, p, db) -> dict:
    tn, fp, fn, tp = skm.confusion_matrix(y, db, labels=[0, 1]).ravel()
    return {"n": len(y), "positive_rate": float(y.mean()), "predicted_toxic_rate": float(db.mean()),
            "binary_macro_f1": float(skm.f1_score(y, db, average="macro")), "precision": float(skm.precision_score(y, db, zero_division=0)),
            "recall": float(skm.recall_score(y, db, zero_division=0)), "fpr": fp / max(fp + tn, 1), "fnr": fn / max(fn + tp, 1),
            "ece": cal.ece(y, p), "brier": cal.brier(y, p), "roc_auc": float(skm.roc_auc_score(y, p)),
            "average_precision": float(skm.average_precision_score(y, p))}


def stage_external_score():
    if LEDGER.exists() and any(json.loads(l).get("event") == "external_scoring_started" for l in LEDGER.read_text(encoding="utf-8").splitlines()):
        raise SystemExit("REFUSED: external evaluation already scored (see logs/external_ledger.jsonl)")
    sel = load_json(SELECTION)
    models = sel["external_models"]
    d = D.load()
    data, audit = datasets(d)
    save_json(audit, C.EXTERNAL / "overlap_audit.json")
    _ledger({"event": "external_scoring_started", "models": list(models), "selection_sha256": sha(SELECTION),
             "n_rows": {k: len(v) for k, v in data.items()}})
    rows, preds = [], {}
    rng = np.random.default_rng(C.SEED)
    for k, m in models.items():
        b = C.ROOT / m["bundle"]
        assert bundle_hashes(b) == m["files_sha256"], f"{k} changed after selection freeze"
        dev = "cuda" if m["arch"] == "transformer" and m.get("gpu_fp32_allowed") and os.environ.get("MC2_FORCE_CPU") != "1" else "cpu"
        sc, post, _ = load_bundle_scorer(b, dev, "fp32")
        for ds, df in data.items():
            t0 = time.perf_counter()
            sb, sm, nw = sc.logits(df.text.tolist())
            pb, Pm, db, Dm = post.apply(sb, sm)
            y = df.is_toxic.values.astype(int)
            r = {"dataset": ds, "model": k, "device": dev, "seconds": time.perf_counter() - t0, **binary_metrics(y, pb, db)}
            boots = [rng.integers(0, len(y), len(y)) for _ in range(C.N_BOOT)]
            f1 = np.array([skm.f1_score(y[i], db[i], average="macro") for i in boots[:1000]])
            r["binary_macro_f1_ci"] = [float(np.quantile(f1, .025)), float(np.quantile(f1, .975))]
            r["n_bootstrap_used_for_ci"] = 1000
            r["n_chunked_inputs"] = int((nw > 1).sum())
            rows.append(r)
            preds[(k, ds)] = (df.ext_id.values.astype("U"), pb.astype(np.float32), db.astype(np.int8))
            print(ds, k, round(r["binary_macro_f1"], 4), flush=True)
        del sc
    t = pd.DataFrame(rows)
    csv(t.drop(columns=["binary_macro_f1_ci"]).assign(ci_low=[c[0] for c in t.binary_macro_f1_ci], ci_high=[c[1] for c in t.binary_macro_f1_ci]),
        C.EXTERNAL / "external_binary_results.csv")
    np.savez(C.EXTERNAL / "external_predictions.npz", **{f"{k}__{ds}__{f}": v[i] for (k, ds), v in preds.items()
                                                         for i, f in enumerate(("ext_id", "p_toxic", "decision"))})
    _ledger({"event": "external_scoring_completed", "outputs_sha256": {"external_binary_results.csv": sha(C.EXTERNAL / "external_binary_results.csv"),
                                                                     "external_predictions.npz": sha(C.EXTERNAL / "external_predictions.npz")}})
    # specialists' previously recorded external results (same datasets) for reference only
    ref = {}
    pa = C.ROOT / "artifacts/phase3/external/results/external_binary_results.csv"
    pbp = C.ROOT / "artifacts/model_b/phase2/metrics/external_boc_binary.csv"
    if pa.exists():
        x = pd.read_csv(pa, encoding="utf-8-sig")
        ref["model_a_tb_olid"] = x[(x.source == "tb_olid") & (x.version == "raw")].round(4).to_dict("records")
    if pbp.exists():
        ref["model_b_boc"] = pd.read_csv(pbp).round(4).to_dict("records")
    save_json(ref, C.EXTERNAL / "specialist_external_reference.json")
    return {"audit": {k: {kk: vv for kk, vv in v.items() if kk not in ("file_sha256",)} for k, v in audit.items() if isinstance(v, dict)},
            "results": t[["dataset", "model", "n", "binary_macro_f1", "precision", "recall", "fpr", "fnr", "ece", "roc_auc"]].round(4).to_dict("records")}
