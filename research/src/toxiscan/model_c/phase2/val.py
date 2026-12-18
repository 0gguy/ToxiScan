"""Prompt 2 frozen validation batch (protocol section 11/16): freeze record, then ONE ledgered scoring pass.

``stage_freeze_validation_batch`` writes configs/validation_batch_freeze.json (candidate/reference bundles + SHA-256 of every file,
reuse verification of Prompt 1 clean predictions, perturbation / mixed-item / dictionary hashes, normaliser version, precision
policy, R9 adoption decision, protocol hashes). ``stage_validation_batch`` refuses to run if logs/validation_ledger_prompt2.jsonl
has a start event; it appends a hash-chained start record, re-verifies every frozen hash, scores ONE deduplicated pool of texts
per model (clean, every perturbed validation variant, N1/N2-normalised versions, corrected mixed items and their pure
counterparts) and appends a completion record with output hashes. Analyses read the saved predictions (no rescoring).
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pandas as pd

from ...model_b import unicode_prep as U
from .. import data as D
from .. import textprep as TP
from ..scoring import load_bundle_scorer
from ..valstage import bundle_hashes
from . import cfg as C
from . import declog as L
from . import norm as NZ
from .io import csv, load_json, read_csv, save_json, sha
from .pert import load as load_pert

FREEZE = C.CONFIGS / "validation_batch_freeze.json"
LEDGER = C.LOGS / "validation_ledger_prompt2.jsonl"
VALP = C.PREDICTIONS / "validation_batch"
FULL_SET = ["C3", "C4", "R2", "C3aug", "R9"]
MIXED_ONLY = {"C3_T1": C.P1 / "models/modelC_union_lr_T1_banglish_only", "C3_T2": C.P1 / "models/modelC_union_lr_T2_bangla_only",
              "R4": C.P1 / "models/mc_xlmr_T1_s42", "R5": C.P1 / "models/mc_xlmr_T2_s42", "R7": C.P1 / "models/mc_xlmr_T3_cons0.5_s42"}
P1_NAME = {"C3": "modelC_union_lr", "C4": "modelC_union_svm", "R2": "mc_xlmr_T3_s42"}


def tid(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]


def r9_decision() -> dict:
    from .train2 import completed, r10_trigger
    if "R9" not in completed():
        return {"R9_completed": False, "R9_adopted": False}
    t = r10_trigger()
    return {"R9_completed": True, "R9_adopted": t["triggered_R10_and_R9_adopted"], "rule": t}


def batch_models() -> dict:
    out = {"C3": C.P1 / "models/modelC_union_lr", "C4": C.P1 / "models/modelC_union_svm", "R2": C.P1 / "models/mc_xlmr_T3_s42"}
    if (C.MODELS / "modelC_union_lr_aug").exists():
        out["C3aug"] = C.MODELS / "modelC_union_lr_aug"
    if (C.MODELS / "mc2_xlmr_T3_ep16_s42").exists():
        out["R9"] = C.MODELS / "mc2_xlmr_T3_ep16_s42"
    return out


def text_pool(d) -> tuple[pd.DataFrame, dict]:
    """Every text to be scored: (text_id, text, uses) - one pool so each model scores each distinct string once."""
    val = d["val"]
    pert = load_pert("validation")
    ch = pert[pert.changed]
    items = read_csv(C.DIAGNOSTICS / "mixed_script_items_v2.csv", encoding="utf-8-sig")
    nz1, nz2 = NZ.make("full", "N1", d), NZ.make("full", "N2", d)
    base = list(val.text) + list(ch.perturbed)
    n1 = nz1.many(base)
    n2 = nz2.many(base)
    groups = {"clean": list(val.text), "perturbed": list(ch.perturbed), "n1": n1, "n2": n2,
              "mixed": list(items.mixed_text) + list(items.text_banglish_source) + list(items.text_bangla_source)}
    rows = {}
    for g, ts in groups.items():
        for t in ts:
            rows.setdefault(t, set()).add(g)
    pool = pd.DataFrame({"text": list(rows), "uses": ["|".join(sorted(v)) for v in rows.values()]})
    pool["text_id"] = pool.text.map(tid)
    assert pool.text_id.is_unique
    meta = {"n_unique_texts": len(pool), "by_use": {g: len(set(ts)) for g, ts in groups.items()},
            "normaliser_versions": {"N1": nz1.version, "N2": nz2.version}}
    return pool, meta


def stage_freeze_validation_batch():
    if FREEZE.exists():
        raise SystemExit("REFUSED: validation batch already frozen")
    from .post import completed  # noqa: F401  (import check)
    d = D.load()
    pool, meta = text_pool(d)
    csv(pool[["text_id", "text", "uses"]], C.PREDICTIONS / "validation_batch_texts.csv", encoding="utf-8-sig")
    p1fr = load_json(C.P1_FROZEN)["finalists"]
    p1_ledger_out = json.loads(C.P1_LEDGER.read_text(encoding="utf-8").splitlines()[-1])["outputs_sha256"]
    models = {}
    for k, b in {**batch_models(), **MIXED_ONLY}.items():
        cfg = load_json(b / "model_config.json")
        cal_ = load_json(b / "calibration.json")
        thr = load_json(b / "thresholds.json")
        rec = {"bundle": b.relative_to(C.ROOT).as_posix(), "arch": cfg["arch"], "condition": cfg.get("condition"),
               "model_version": cfg["model_version"], "calibration_policy": cal_["policy"], "binary_threshold": thr["binary_threshold"],
               "multilabel_policy": thr["multilabel_policy"], "files_sha256": bundle_hashes(b),
               "scope": "full" if k in FULL_SET else "mixed_items_only"}
        if k in P1_NAME:
            nm = P1_NAME[k]
            rec["reuse_prompt1_clean_predictions"] = {
                "file": f"artifacts/model_c/phase1/predictions/validation/validation__{nm}.npz",
                "bundle_unchanged_since_prompt1_freeze": rec["files_sha256"] == p1fr[nm]["files_sha256"],
                "file_sha_matches_prompt1_ledger": sha(C.P1_VALPRED / f"validation__{nm}.npz") == p1_ledger_out[f"validation__{nm}.npz"]}
            assert all(rec["reuse_prompt1_clean_predictions"][x] for x in ("bundle_unchanged_since_prompt1_freeze", "file_sha_matches_prompt1_ledger"))
        models[k] = rec
    post = load_json(C.METRICS / "neural_postproc_prompt2.json") if (C.METRICS / "neural_postproc_prompt2.json").exists() else {}
    p1post = load_json(C.P1 / "metrics/neural_postproc_summary.json")
    precision = {"R2": {"gpu_fp32_dev_cal": p1post["R2"]["precision"]["gpu_fp32"]},
                 **{k: {"gpu_fp32_dev_cal": v["precision"]["gpu_fp32"], "allowed": v["precision"]["gpu_fp32_allowed_for_acceleration"]}
                    for k, v in post.items()}}
    precision["R2"]["allowed"] = bool(precision["R2"]["gpu_fp32_dev_cal"]["max_abs_dp"] <= 1e-3
                                      and precision["R2"]["gpu_fp32_dev_cal"]["binary_decision_changes_at_0.5"] <= 0.005 * 1434)
    pf = L.read("protocol_freeze.jsonl")[0]
    rec = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "split_fingerprint": C.SPLIT_FINGERPRINT,
           "protocol_hashes": {k: pf[k] for k in ("DEV_PROTOCOL.md", "dev_protocol.json")}, "models": models,
           "candidates": [k for k in FULL_SET if k in models], "r9_decision": r9_decision(),
           "neural_candidate": "R9" if r9_decision().get("R9_adopted") else "R2",
           "non_selectable": ["R8", "R10"], "selection_rule": "dev_protocol.json['selection'] (frozen 16:39:12)",
           "precision_policy": {"classical": "CPU fp32", "neural_clean": "CPU fp32 (R2 reuses Prompt 1 CPU-fp32 predictions)",
                                "neural_perturbed_normalised_mixed": "GPU fp32 when allowed on DEV_CAL, else CPU fp32",
                                "dev_cal_checks": precision},
           "inputs": {"perturbations_all.csv": sha(C.PERTURBATIONS / "perturbations_all.csv"),
                      "mixed_script_items_v2.csv": sha(C.DIAGNOSTICS / "mixed_script_items_v2.csv"),
                      "validation_batch_texts.csv": sha(C.PREDICTIONS / "validation_batch_texts.csv"),
                      "scriptnorm_full.json": sha(C.DICTIONARIES / "scriptnorm_full.json"), **meta},
           "conditions": ["clean", "perturbed (every validation variant with status != unchanged; NAT/SYN/TYP S1-S3, FAM-*-S2, "
                          "Bangla U/FMT)", "N1 (full-training dictionaries) on clean and perturbed", "N2 classical only (exploratory)",
                          "mixed v2 items + pure counterparts"],
           "latency_preselection": load_json(C.METRICS / "latency_preselection.json") if (C.METRICS / "latency_preselection.json").exists() else None}
    save_json(rec, FREEZE)
    L.decision("MC2-DEC-VAL-FREEZE", "validation batch frozen", sha256=sha(FREEZE), candidates=rec["candidates"],
               neural_candidate=rec["neural_candidate"])
    return {"candidates": rec["candidates"], "neural_candidate": rec["neural_candidate"], "pool": meta,
            "precision": precision, "r9": rec["r9_decision"]}


def _ledger(entry: dict):
    prev = LEDGER.read_bytes() if LEDGER.exists() else b""
    entry = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **entry, "previous_ledger_sha256": hashlib.sha256(prev).hexdigest()}
    with open(LEDGER, "ab") as f:
        f.write((json.dumps(entry) + "\n").encode("utf-8"))


def ledger_started() -> bool:
    return LEDGER.exists() and any(json.loads(l).get("event") == "validation_batch_started"
                                   for l in LEDGER.read_text(encoding="utf-8").splitlines() if l.strip())


def stage_validation_batch():
    if ledger_started():
        raise SystemExit("REFUSED: the Prompt 2 validation batch was already scored (see logs/validation_ledger_prompt2.jsonl)")
    fr = load_json(FREEZE)
    pool = read_csv(C.PREDICTIONS / "validation_batch_texts.csv", encoding="utf-8-sig")
    assert sha(C.PREDICTIONS / "validation_batch_texts.csv") == fr["inputs"]["validation_batch_texts.csv"]
    d = D.load()
    val = d["val"]
    assert set(val.partition) == {"validation"} and len(val) == 3064
    _ledger({"event": "validation_batch_started", "partition": "official_validation", "models": list(fr["models"]),
             "n_unique_texts": len(pool), "freeze_sha256": sha(FREEZE)})
    VALP.mkdir(parents=True, exist_ok=True)
    outputs, timing = {}, {}
    mixed_mask = pool.uses.str.contains("mixed").values
    n2_only = pool.uses.eq("n2").values
    for k, m in fr["models"].items():
        b = C.ROOT / m["bundle"]
        assert bundle_hashes(b) == m["files_sha256"], f"{k} changed after freezing"
        sel = mixed_mask if m["scope"] == "mixed_items_only" else (~n2_only if m["arch"] == "transformer" else np.ones(len(pool), bool))
        sub = pool[sel].reset_index(drop=True)
        device = "cpu"
        if m["arch"] == "transformer" and m["scope"] == "full":
            pol = fr["precision_policy"]["dev_cal_checks"].get(k, {})
            device = "cuda" if pol.get("allowed") else "cpu"
        t0 = time.perf_counter()
        sc, post, _ = load_bundle_scorer(b, device, "fp32")
        sb, sm, nw = sc.logits(sub.text.tolist())
        route = np.array([TP.script_info(U.p1(t))["route_script"] or "banglish" for t in sub.text])
        pb, Pm, db, Dm = post.apply(sb, sm, route)
        secs = time.perf_counter() - t0
        p = VALP / f"pool__{k}.npz"
        np.savez(p, text_id=np.asarray(sub.text_id.values, dtype="U"), raw_binary=sb, raw_multilabel=sm, p_toxic=pb, p_labels=Pm,
                 decision_toxic=db, decision_labels=Dm, n_windows=nw, device=np.asarray([device]))
        outputs[p.name] = sha(p)
        timing[k] = {"device": device, "n_texts": len(sub), "seconds": secs}
        # clean CPU-fp32 scoring for new neural models (deployment reference); R2 reuses Prompt 1 CPU predictions
        if m["arch"] == "transformer" and m["scope"] == "full" and k not in P1_NAME:
            sc2, post2, _ = load_bundle_scorer(b, "cpu", "fp32")
            t0 = time.perf_counter()
            s1, s2, w = sc2.logits(val.text.tolist())
            r_ = np.array([TP.script_info(U.p1(t))["route_script"] or "banglish" for t in val.text])
            a, B_, c_, D_ = post2.apply(s1, s2, r_)
            pc = VALP / f"clean_cpu__{k}.npz"
            np.savez(pc, instance_id=np.asarray(val.instance_id.values, dtype="U"), pair_id=np.asarray(val.pair_id.values, dtype="U"),
                     script=np.asarray(val.script.values, dtype="U"), raw_binary=s1, raw_multilabel=s2, p_toxic=a, p_labels=B_,
                     decision_toxic=c_, decision_labels=D_, n_windows=w)
            outputs[pc.name] = sha(pc)
            timing[k]["clean_cpu_seconds"] = time.perf_counter() - t0
            del sc2
        if m["arch"] == "classical" and m["scope"] == "full" and k not in P1_NAME:
            pass  # classical scoring is CPU fp32 already (pool contains the clean texts)
        print(f"{k}: {len(sub)} texts on {device} in {secs:.0f}s", flush=True)
        del sc
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    _ledger({"event": "validation_batch_completed", "models": list(fr["models"]), "outputs_sha256": outputs, "timing": timing})
    save_json(timing, C.METRICS / "validation_batch_timing.json")
    return timing


# ---------------------------------------------------------------------------------------------- loading helpers
def pool_preds(k: str) -> pd.DataFrame:
    z = np.load(VALP / f"pool__{k}.npz", allow_pickle=False)
    return z


def clean_preds(k: str) -> dict:
    """Pair-aligned clean validation predictions (instance order = data.load()['val'])."""
    if k in P1_NAME:
        z = np.load(C.P1_VALPRED / f"validation__{P1_NAME[k]}.npz", allow_pickle=False)
    elif (VALP / f"clean_cpu__{k}.npz").exists():
        z = np.load(VALP / f"clean_cpu__{k}.npz", allow_pickle=False)
    else:
        return None
    return {f: z[f] for f in z.files}
