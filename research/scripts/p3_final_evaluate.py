"""THE single controlled evaluation of the held-out test partition (spec sections 21-22).

    .venv\\Scripts\\python.exe scripts\\p3_final_evaluate.py

Guards (all must pass before a single test row is read):
  1. configs/pretest_protocol.json and configs/frozen_candidates.json exist and checkpoint_passed is true;
  2. every hash in them (protocol, dictionary, code, this script, every model file) still matches;
  3. the append-only ledger final_test/test_access_ledger.jsonl has no previous test access.
     If a previous access STARTED but never COMPLETED (crash), the script refuses unless
     --recover-after-crash "<reason>" is given; the recovery is logged and re-runs the identical frozen
     configuration (nothing can be changed: the hashes are re-verified).
Outputs go ONLY to artifacts/phase3/final_test/ (and external results to artifacts/phase3/external/results/).
Nothing here fits, tunes, or selects anything: the provisional winner is reported unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan import config as cfg1  # noqa: E402
from toxiscan.phase2 import data as d2  # noqa: E402
from toxiscan.phase3 import analysis as A, dictionary as D, evaluate as E, external as X  # noqa: E402
from toxiscan.phase3 import p3config as C, perturb as P, robust as R  # noqa: E402
from toxiscan.phase3.normalise import Normaliser  # noqa: E402
from toxiscan.phase3.scoring import EnsembleScorer, NormalisedScorer, P2BundleScorer, P3ClassicalScorer  # noqa: E402
from toxiscan.utils import sha256_file  # noqa: E402

LEDGER = C.TEST / "test_access_ledger.jsonl"   # always the real ledger
OUT = C.TEST                       # switched to a development folder in --dry-run
PRED = C.TEST / "predictions"
EXT_RES = C.EXTERNAL / "results"


def ledger_events() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(l) for l in LEDGER.read_text(encoding="utf-8").splitlines() if l.strip()]


def ledger_append(event: dict):
    C.TEST.mkdir(parents=True, exist_ok=True)
    prev = LEDGER.read_bytes() if LEDGER.exists() else b""
    event = {**event, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
             "previous_ledger_sha256": hashlib.sha256(prev).hexdigest()}
    with open(LEDGER, "a", encoding="utf-8") as f:           # append-only
        f.write(json.dumps(event) + "\n")


def verify_checkpoint() -> tuple[dict, dict]:
    proto = json.loads((C.CONFIGS / "pretest_protocol.json").read_text(encoding="utf-8"))
    frozen = json.loads((C.CONFIGS / "frozen_candidates.json").read_text(encoding="utf-8"))
    if not proto.get("checkpoint_passed"):
        raise SystemExit("pre-test checkpoint not passed")
    bad = [p for p, h in proto["file_sha256"].items() if sha256_file(ROOT / p) != h]
    for m, files in frozen["candidates"].items():
        bad += [p for p, h in files["files"].items() if sha256_file(ROOT / p) != h]
    if bad:
        raise SystemExit(f"frozen files changed since the checkpoint: {bad[:10]}")
    return proto, frozen


def load_test() -> pd.DataFrame:
    clean = pd.read_csv(cfg1.DATA_DIR / "paired_dataset_clean.csv", encoding="utf-8-sig", keep_default_na=False,
                        dtype={"text_banglish": str, "text_bangla": str})
    test = clean[clean["partition"] == "test"].reset_index(drop=True)
    man = pd.read_csv(cfg1.SPLITS_DIR / "split_manifest.csv", encoding="utf-8-sig", keep_default_na=False)
    assert len(test) == C.EXPECTED_SIZES["test"], len(test)
    assert set(test.pair_id) == set(man.loc[man.partition == "test", "pair_id"])
    return test


def scorers(xlmr):
    """Factories mirroring development exactly; XLM-R is CPU float32 (frozen precision)."""
    ens_cfg = json.loads((C.MODELS / "ensemble_B3m_xlmr" / "ensemble_config.json").read_text())
    return {"B3o": lambda: P2BundleScorer(C.P2_MODELS / "classical_B3o"),
            "B4cal": lambda: P2BundleScorer(C.P2_MODELS / "classical_B4cal"),
            "B2a": lambda: P2BundleScorer(C.P2_MODELS / "classical_B2a"),
            "B3_matched": lambda: P2BundleScorer(C.P2_MODELS / "classical_B3_matched"),
            "XLMR": lambda: xlmr,
            "B3n": lambda: P3ClassicalScorer(C.MODELS / "classical_B3n"),
            "B3aug": lambda: P3ClassicalScorer(C.MODELS / "classical_B3aug"),
            "ENS": lambda: EnsembleScorer(P2BundleScorer(C.P2_MODELS / "classical_B3_matched"), xlmr, ens_cfg)}


def external_eval(sc_objs: dict, n2, test: pd.DataFrame) -> pd.DataFrame:
    cand = pd.read_csv(C.EXTERNAL / "external_candidates.csv", encoding="utf-8-sig", keep_default_na=False)
    cand["norm_key"] = cand["text"].map(X.norm_key)
    ot = X.overlap(cand, test[C.TEXT].astype(str).tolist(), "toxiscan_test")
    cand = cand.merge(ot, on="ext_id")
    flags = ["exact_toxiscan_dev", "normalised_toxiscan_dev", "near_toxiscan_dev", "exact_toxiscan_test",
             "normalised_toxiscan_test", "near_toxiscan_test", "internal_duplicate_or_empty"]
    for f in flags:
        cand[f] = cand[f].astype(str).str.lower().isin(["true", "1"])
    cand["excluded"] = cand[flags].any(axis=1)
    EXT_RES.mkdir(parents=True, exist_ok=True)
    cand.drop(columns=["text", "norm_key"]).to_csv(EXT_RES / "external_overlap_and_exclusions.csv", index=False,
                                                   encoding="utf-8-sig")
    rows = []
    for src, g in cand[~cand.excluded].groupby("source"):
        y = g.is_toxic_ext.values.astype(int)
        texts = g.text.tolist()
        W = R.boot_weights(len(g))
        ref = None
        for name, sc in sc_objs.items():
            for ver, s in (("raw", sc), ("N2", NormalisedScorer(sc, n2) if name in ("B3o", "B4cal", "XLMR") else None)):
                if s is None:
                    continue
                pb, _ = s.proba(texts)
                db = (pb >= sc.t_bin).astype(int)
                m = R.full_metrics(y, np.zeros((len(y), 9), int), pb, np.zeros((len(y), 9)), db,
                                   np.zeros((len(y), 9), int))
                bm = R.boot_binary_macro_f1(W, y, db)
                lo, hi = R.ci(bm)
                rec = {"source": src, "model": name, "version": ver, "n": len(y), "positive_rate": float(y.mean()),
                       **{k: m[k] for k in ("binary_macro_f1", "binary_precision", "binary_recall", "binary_fpr",
                                            "binary_fnr", "binary_ece", "binary_brier", "binary_roc_auc",
                                            "binary_average_precision")},
                       "binary_macro_f1_ci_low": lo, "binary_macro_f1_ci_high": hi, "predicted_toxic_rate": float(db.mean())}
                if name == "B4cal" and ver == "raw":
                    ref = db
                rows.append(rec)
        # paired differences vs the provisional winner (B4cal raw)
        for rec in rows:
            if rec["source"] != src or (rec["model"] == "B4cal" and rec["version"] == "raw"):
                continue
            s = sc_objs[rec["model"]] if rec["version"] == "raw" else NormalisedScorer(sc_objs[rec["model"]], n2)
            db = (s.proba(texts)[0] >= sc_objs[rec["model"]].t_bin).astype(int)
            pdif = R.paired_diff(W, R.boot_binary_macro_f1, (y, db), (y, ref))
            rec.update({"diff_vs_B4cal_ci_low": pdif["ci_low"], "diff_vs_B4cal_ci_high": pdif["ci_high"]})
    out = pd.DataFrame(rows)
    out.to_csv(EXT_RES / "external_binary_results.csv", index=False, encoding="utf-8-sig")
    summary = {"n_total": int(len(cand)), "n_excluded": int(cand.excluded.sum()),
               "excluded_by_source": cand.groupby("source").excluded.sum().astype(int).to_dict(),
               "test_overlap_by_source": cand.groupby("source")[["exact_toxiscan_test", "normalised_toxiscan_test",
                                                                  "near_toxiscan_test"]].sum().astype(int).to_dict()}
    (EXT_RES / "external_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recover-after-crash", default=None)
    ap.add_argument("--dry-run", type=int, default=0,
                    help="exercise the identical code path on the first N VALIDATION rows (no test access, no ledger)")
    a = ap.parse_args()
    global OUT, PRED, EXT_RES
    if a.dry_run:
        OUT = C.P3 / "dryrun_validation"; PRED = OUT / "predictions"; EXT_RES = OUT / "external_results"
        return run(None, a.dry_run)
    ev = ledger_events()
    started = [e for e in ev if e["event"] == "test_access_started"]
    completed = [e for e in ev if e["event"] == "test_access_completed"]
    if completed:
        raise SystemExit("REFUSED: the test partition has already been evaluated (see ledger). "
                         "Repeat access is not permitted; read the saved results instead.")
    if started and not a.recover_after_crash:
        raise SystemExit("REFUSED: a previous test access started but did not complete. Re-run only with "
                         "--recover-after-crash \"<reason>\" (logged).")
    proto, frozen = verify_checkpoint()
    if started:
        ledger_append({"event": "crash_recovery", "reason": a.recover_after_crash})
    ledger_append({"event": "test_access_started", "pretest_protocol_sha256": sha256_file(C.CONFIGS / "pretest_protocol.json"),
                   "frozen_candidates_sha256": sha256_file(C.CONFIGS / "frozen_candidates.json"),
                   "script_sha256": sha256_file(Path(__file__)), "operator": "Model A Phase 3 workflow"})
    run(proto, 0)


def run(proto, dry_n):
    t0 = time.time()
    if proto is None:                       # dry run: same plan, read from the (frozen) development protocol
        proto = {"test_condition_plan": json.loads((C.CONFIGS / "pretest_protocol.json").read_text())["test_condition_plan"]}
    for p in (OUT, PRED):
        p.mkdir(parents=True, exist_ok=True)
    # ---- data + frozen perturbations ---------------------------------------------------------------
    train, val = d2.load_dev()
    test = val.head(dry_n).reset_index(drop=True) if dry_n else load_test()
    dfull = D.load(C.DICTIONARIES / "dict_full_train.json")
    bench = P.generate(test, P.Perturber(D.clusters_from(dfull)))
    bench = bench.merge(test[["pair_id", "is_toxic"]], on="pair_id")
    bench.to_csv(OUT / "test_perturbations.csv", index=False, encoding="utf-8-sig")
    cov = bench.groupby(["condition", "status"]).size().unstack(fill_value=0)
    cov.to_csv(OUT / "test_perturbation_coverage.csv", encoding="utf-8-sig")
    norms = {"N1": Normaliser(dfull, "N1"), "N2": Normaliser(dfull, "N2")}
    plan = {"B3o": ["N1", "N2"], "B4cal": ["N1", "N2"], "B2a": ["N1", "N2"], "B3_matched": ["N1", "N2"],
            "XLMR": ["N1", "N2"], "B3n": [], "B3aug": ["N2"], "ENS": ["N2"]}
    assert plan == proto["test_condition_plan"], "condition plan differs from the pre-test protocol"
    xlmr = P2BundleScorer(C.P2_MODELS / "xlmr_E0_pw-sqrt_s42", "cpu", fp32=True)
    mk = scorers(xlmr)
    longs, summs, objs, timing = [], [], {}, {}
    for key, nn in plan.items():
        t = time.time()
        sc = mk[key]()
        Pd = E.collect(sc, test, bench, {n: norms[n] for n in nn})
        E.save_preds(PRED, key, test, bench, Pd)
        lg, sm = E.summarise(key, Pd, test, bench, nn)
        longs.append(lg); summs.append(sm); objs[key] = sc
        timing[key] = round(time.time() - t, 1)
        print(f"{key}: {timing[key]}s", flush=True)
    long = pd.concat(longs)
    long.to_csv(OUT / "test_metrics_long.csv", index=False, encoding="utf-8-sig")
    pd.concat(summs).to_csv(OUT / "test_robustness.csv", index=False, encoding="utf-8-sig")
    # ---- pre-declared analyses -------------------------------------------------------------------
    A.primary(PRED, test, bench).to_csv(OUT / "test_primary_comparisons_holm.csv", index=False, encoding="utf-8-sig")
    A.calibration_shift(long).to_csv(OUT / "test_calibration_before_after.csv", index=False, encoding="utf-8-sig")
    A.per_category(long).to_csv(OUT / "test_per_category_robustness.csv", index=False, encoding="utf-8-sig")
    A.subgroups(PRED, ["B3o", "B4cal", "B3n", "B3aug", "XLMR"], test, bench, train[C.TEXT].tolist()) \
        .to_csv(OUT / "test_subgroup_robustness.csv", index=False, encoding="utf-8-sig")
    # ---- report-only selection table (winner is NOT changed) ---------------------------------------
    clean = long[(long.condition == "CLEAN_ALL") & (long.version == "orig")].set_index("model")
    robust = long[long.condition.isin(["NAT-S2", "SYN-S2", "TYP-S2"]) & (long.version == "B")].groupby("model").ml_macro_f1.mean()
    tab = pd.DataFrame({"clean_ml_macro_f1": clean.ml_macro_f1, "robust_ml_macro_f1_meanS2": robust,
                        "clean_binary_macro_f1": clean.binary_macro_f1, "clean_binary_ece": clean.binary_ece})
    tab.to_csv(OUT / "test_selection_table_report_only.csv", encoding="utf-8-sig")
    prov = json.loads((C.CONFIGS / "provisional_model_selection.json").read_text())
    # ---- external (exploratory, binary only) --------------------------------------------------------
    ext_objs = {k: objs[k] for k in ("B3o", "B4cal", "B3n", "B3aug", "XLMR", "ENS")}
    external_eval(ext_objs, norms["N2"], test)
    outputs = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p)
               for p in sorted(list(OUT.rglob("*")) + list(EXT_RES.rglob("*")))
               if p.is_file() and p != LEDGER}
    res = {"provisional_winner_unchanged": prov["provisional_winner"], "seconds": round(time.time() - t0, 1),
           "timing_s": timing, "xlmr_device": "cpu", "xlmr_precision": "float32", "n_test": int(len(test)),
           "n_bench_rows": int(len(bench))}
    (OUT / "final_test_run.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if dry_n:
        res["DRY_RUN_on_validation_rows"] = dry_n
        (OUT / "final_test_run.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    else:
        ledger_append({"event": "test_access_completed", "output_sha256": outputs, **res})
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
