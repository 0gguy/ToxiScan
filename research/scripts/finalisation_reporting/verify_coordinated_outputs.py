"""Post-run verification of the coordinated held-out evaluation (Finalisation Prompt 2, rev2).

READS SAVED OUTPUTS ONLY. No model is loaded, no inference is run, nothing in coordinated_final/ is written.
Checks: ledger hash chain + state + event counts, internal/final output checksums, prediction file
integrity (allow_pickle=False, finite values, pair alignment against test_labels_pair_aligned.npz),
Model A thresholds-used vs frozen per-system thresholds. Prints aggregate facts only (no rows, no text).

Usage: .venv/Scripts/python.exe scripts/finalisation_reporting/verify_coordinated_outputs.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
D = ROOT / "artifacts/finalisation/coordinated_final"
OUT = ROOT / "artifacts/finalisation/coordinated_reporting/post_run_verification.json"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    from toxiscan.finalisation.evaluator.ledger import Ledger

    res: dict = {}
    led = Ledger(D / "coordinated_test_ledger.jsonl")
    ev = [e["event"] for e in led.events()]
    res["ledger"] = {
        "chain_ok": led.verify_chain(),
        "state": led.state(),
        "events": ev,
        "n_evaluation_started": ev.count("evaluation_started"),
        "n_internal_completed": ev.count("internal_completed"),
        "n_terminal": sum(e in ("evaluation_completed", "evaluation_completed_external_incomplete",
                               "evaluation_failed") for e in ev),
        "n_model_scored": ev.count("model_scored"),
        "scored_models": [e["model"] for e in led.events() if e["event"] == "model_scored"],
        "internal_before_external": ev.index("internal_completed") < ev.index("external_started"),
        "sha256": sha(led.path),
    }
    run = json.loads((D / "coordinated_run.json").read_text(encoding="utf-8"))
    res["completion_status"] = run.get("completion_status")
    term = [e for e in led.events() if e["event"] == "evaluation_completed"]
    res["terminal_matches_run_json"] = bool(term) and term[0].get("completion_status") == run.get("completion_status")

    def check(manifest: str) -> dict:
        m = json.loads((D / manifest).read_text(encoding="utf-8"))
        files = m.get("files", m) if isinstance(m, dict) else m
        bad = [k for k, v in files.items() if not isinstance(v, str) or not (D / k).exists() or sha(D / k) != v]
        return {"n": len(files), "mismatched_or_missing": bad, "ok": not bad, "sha256": sha(D / manifest)}

    res["internal_checksums"] = check("internal_output_checksums.json")
    res["output_checksums"] = check("output_checksums.json")
    ic = [e for e in led.events() if e["event"] == "internal_completed"][0]
    res["internal_checksums_file_matches_ledger"] = ic["internal_output_checksums_sha256"] == res["internal_checksums"]["sha256"]

    lab = np.load(D / "test_labels_pair_aligned.npz", allow_pickle=False)
    lab_keys = sorted(lab.files)
    ref_pairs = lab["pair_id"] if "pair_id" in lab.files else None
    preds = {}
    for p in sorted((D / "predictions").glob("*.npz")):
        z = np.load(p, allow_pickle=False)
        n_keys, nonfinite, prob_out_of_range, misaligned, dtypes_obj = len(z.files), 0, 0, 0, 0
        for k in z.files:
            a = z[k]
            if a.dtype == object:
                dtypes_obj += 1
                continue
            if np.issubdtype(a.dtype, np.floating):
                nonfinite += int((~np.isfinite(a)).sum())
                if k.endswith(("__pb", "__Pm")):
                    prob_out_of_range += int(((a < 0) | (a > 1)).sum())
            if k.endswith("__CLEAN__clean__pair_id") and ref_pairs is not None and a.shape == ref_pairs.shape:
                misaligned += int(not np.array_equal(a, ref_pairs))
        preds[p.name] = {"n_keys": n_keys, "object_arrays": dtypes_obj, "nonfinite": nonfinite,
                         "prob_out_of_range": prob_out_of_range, "clean_pair_id_misaligned": misaligned}
    res["label_keys"] = lab_keys
    res["n_label_pairs"] = int(ref_pairs.shape[0]) if ref_pairs is not None else None
    res["predictions"] = preds

    from toxiscan.phase3 import analysis
    from toxiscan.phase3 import p3config as C
    used = json.loads((D / "model_a_thresholds_used.json").read_text(encoding="utf-8"))
    res["model_a_thresholds"] = {}
    for s, u in used.items():
        if not isinstance(u, dict) or "binary_threshold" not in u:
            continue
        tb, tm = analysis.thresholds(s)
        res["model_a_thresholds"][s] = bool(
            abs(u["binary_threshold"] - tb) < 1e-12
            and np.allclose([u["multilabel_thresholds"][l] for l in C.LABELS], tm, atol=1e-12, rtol=0))
    res["model_a_thresholds_n"] = len(res["model_a_thresholds"])
    res["all_ok"] = bool(
        res["ledger"]["chain_ok"] and res["ledger"]["state"] == "completed"
        and res["ledger"]["n_evaluation_started"] == 1 and res["ledger"]["n_terminal"] == 1
        and res["ledger"]["internal_before_external"] and res["terminal_matches_run_json"]
        and res["internal_checksums"]["ok"] and res["output_checksums"]["ok"]
        and res["internal_checksums_file_matches_ledger"]
        and all(v["nonfinite"] == 0 and v["object_arrays"] == 0 and v["prob_out_of_range"] == 0
                and v["clean_pair_id_misaligned"] == 0 for v in preds.values())
        and all(res["model_a_thresholds"].values()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "predictions"}, indent=1))
    print(json.dumps(preds, indent=1))
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
