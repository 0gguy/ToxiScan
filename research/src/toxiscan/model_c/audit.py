"""Read-only integrity audit for Model C Prompt 1 (stages ``start`` and ``end``). Hashes are compared, never rewritten.

Protected = every project file outside the Model C-owned paths (cfg.OWNED), caches excluded: original Excel files
and notebook, Model A (all phases, export, test ledger), the shared split, and every Model B Prompt 1 and
Prompt 2 file (bundles, export, validation ledgers, frozen plan, guarded evaluator).
"""
from __future__ import annotations

import hashlib
import json
import time

import pandas as pd

from ..model_b import integrity as I1
from ..model_b.phase2 import audit as AB2
from ..model_b.phase2 import cfg as CB2
from . import cfg as C
from . import data as D


def owned(rel: str) -> bool:
    return any(rel == o or rel.startswith(o + "/") for o in C.OWNED)


def protected_files():
    out = []
    for p in sorted(C.ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(C.ROOT)
        if C.SKIP_PARTS & set(rel.parts) or owned(rel.as_posix()):
            continue
        out.append(p)
    return out


def snapshot() -> pd.DataFrame:
    return pd.DataFrame([{"path": p.relative_to(C.ROOT).as_posix(), "sha256": I1.sha(p), "size": p.stat().st_size}
                         for p in protected_files()])


def _prev_line_chain(path) -> dict:
    """Model B Prompt 2 ledger: each record stores sha256 of the previous LINE."""
    lines = path.read_text(encoding="utf-8").splitlines()
    ok = True
    for i, ln in enumerate(lines):
        e = json.loads(ln)
        exp = hashlib.sha256(lines[i - 1].encode()).hexdigest() if i else None
        ok &= e.get("prev_sha256") == exp
    return {"sha256": I1.sha(path), "events": [json.loads(l)["event"] for l in lines], "chain_ok": bool(ok)}


def model_b_p2() -> dict:
    fc = json.loads((CB2.CONFIGS / "frozen_candidates.json").read_text(encoding="utf-8"))
    from ..model_b.phase2 import valstages as VS          # Model B's own (read-only) bundle-hash function
    res = {}
    for name, rec in fc["candidates"].items():
        now = VS._bundle_hashes(name)
        res[name] = {"n_files": len(rec["bundle_hashes"]), "verified_bundle": now == rec["bundle_hashes"],
                     "mismatched_files": sorted(k for k in rec["bundle_hashes"] if now.get(k) != rec["bundle_hashes"][k])}
    pins = json.loads((CB2.EXPORT / "export_pins.json").read_text(encoding="utf-8"))["pins"]
    exp_ok = {k: I1.sha(CB2.EXPORT / k / "manifest.json") == v for k, v in pins.items()}
    from ..model_b.phase2.export_runtime import PINNED_MANIFEST_SHA256
    code_pins_ok = all(PINNED_MANIFEST_SHA256.get(k) == v for k, v in pins.items())
    final_test_files = sorted(p.name for p in CB2.FINAL_TEST.rglob("*") if p.is_file())
    out = {"frozen_candidates": res, "frozen_candidates_all_verified": all(v["verified_bundle"] for v in res.values()),
           "export_manifest_pins_ok": exp_ok, "export_code_pins_ok": code_pins_ok,
           "validation_ledger_prompt2": _prev_line_chain(CB2.LOGS / "validation_ledger_prompt2.jsonl"),
           "final_test_dir_files": final_test_files,
           "final_evaluator_present_not_executed": (C.ROOT / "scripts/model_b_final_evaluate.py").exists() and not final_test_files}
    out["ok"] = bool(out["frozen_candidates_all_verified"] and all(exp_ok.values()) and code_pins_ok
                     and out["validation_ledger_prompt2"]["chain_ok"] and not final_test_files)
    return out


def run(stage: str) -> dict:
    t0 = time.time()
    C.ensure_dirs()
    snap = snapshot()
    snap.to_csv(C.AUDIT / f"protected_hashes_{stage}.csv", index=False, encoding="utf-8")
    from ..model_b import data as DB
    split = DB.verify_split()
    d = D.load()
    inner = DB.verify_inner_against_model_a(d["_mb"])
    comb, _ = D.verify(d)
    rep = {"stage": stage, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "n_protected_files": int(len(snap)),
           "protected_bytes": int(snap["size"].sum()), "originals": I1.originals(), "split": split,
           "dev_loader": d["info"], "inner_split": inner, "combined_dataset": comb,
           "model_a_export": I1.model_a_export(), "model_a_frozen": I1.model_a_frozen(),
           "model_a_test_ledger": I1.test_ledger(), "model_b_prompt1": AB2.model_b_p1(), "model_b_prompt2": model_b_p2(),
           "resources": I1.resources()}
    if stage != "start" and (C.AUDIT / "protected_hashes_start.csv").exists():
        start = pd.read_csv(C.AUDIT / "protected_hashes_start.csv", keep_default_na=False)
        rep["comparison_with_start"] = I1.compare(start, snap)
    rep["seconds"] = round(time.time() - t0, 1)
    (C.AUDIT / f"audit_{stage}.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return rep


def short(rep: dict) -> dict:
    s = AB2.short({**rep})
    s["combined_all_ok"] = rep["combined_dataset"]["all_ok"]
    s["combined_counts"] = {"pairs": rep["combined_dataset"]["pairs"], "instances": rep["combined_dataset"]["instances"]}
    s["model_b_p2_ok"] = rep["model_b_prompt2"]["ok"]
    return s
