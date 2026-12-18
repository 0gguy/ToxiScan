"""Read-only integrity audit for Finalisation Prompt 1 (stages ``start`` / ``end``).

Protected = every project file outside cfg.OWNED (caches excluded); this now includes all Model A, Model B (Prompts 1-2) and
Model C (Prompts 1-2) files. Model A's saved held-out outputs are checked by OPAQUE file hashing against the hashes recorded in
its own completed ledger event; no test prediction is deserialised and no test text is read.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time

import pandas as pd

from . import cfg as F


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def owned(rel: str) -> bool:
    return any(rel == o or rel.startswith(o + "/") for o in F.OWNED)


def protected_files():
    out = []
    for p in sorted(F.ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(F.ROOT)
        if F.SKIP_PARTS & set(rel.parts) or owned(rel.as_posix()):
            continue
        out.append(p)
    return out


def snapshot() -> pd.DataFrame:
    return pd.DataFrame([{"path": p.relative_to(F.ROOT).as_posix(), "sha256": sha(p), "size": p.stat().st_size}
                         for p in protected_files()])


def area(path: str) -> str:
    if path.startswith("artifacts/model_c/phase2") or "model_c/phase2" in path or "Combined_Phase2" in path \
            or "MODEL_C_PHASE_2" in path or "MODEL_C_PHASE_1_REVIEW" in path or path.startswith("scripts/model_c_phase2") \
            or path in ("scripts/model_c_fresh_evaluate.py", "scripts/model_c_final_evaluate.py", "tests/test_model_c_phase2.py",
                        "scripts/build_combined_phase2_notebook.py"):
        return "model_c_prompt2"
    if "model_c" in path or "Combined_Phase1" in path or "MODEL_C" in path:
        return "model_c_prompt1"
    if "model_b" in path or "Bangla_" in path or "MODEL_B" in path:
        return "model_b"
    if path in ("Bangla.xlsx", "Banglish.xlsx", "Banglish.ipynb"):
        return "original_data_notebook"
    return "model_a_shared_other"


# ----------------------------------------------------------------------------------------------- ledgers
def chain_bytes(path) -> dict:
    """Ledger whose records carry sha256 of ALL previous bytes ('previous_ledger_sha256'); exact bytes (CRLF safe)."""
    raw = path.read_bytes()
    chunks = [c + b"\n" for c in raw.split(b"\n") if c.strip()]
    ev = [json.loads(c.decode("utf-8")) for c in chunks]
    ok, prev = True, b""
    for i, e in enumerate(ev):
        ok &= e.get("previous_ledger_sha256") == hashlib.sha256(prev).hexdigest()
        prev = b"".join(chunks[: i + 1])
    return {"sha256": hashlib.sha256(raw).hexdigest(), "events": [(e.get("event"), e.get("timestamp")) for e in ev],
            "chain_ok": bool(ok)}


def chain_lines(path) -> dict:
    """Ledger whose records carry sha256 of the previous LINE ('prev_sha256')."""
    lines = path.read_text(encoding="utf-8").splitlines()
    ok = True
    for i, ln in enumerate(lines):
        e = json.loads(ln)
        ok &= e.get("prev_sha256") == (hashlib.sha256(lines[i - 1].encode()).hexdigest() if i else None)
    return {"sha256": sha(path), "events": [json.loads(l)["event"] for l in lines], "chain_ok": bool(ok)}


def model_a_test_outputs() -> dict:
    """Opaque checksum verification of Model A's saved held-out outputs against its completed ledger event.
    Reads ledger METADATA (event names, file hashes) only; output files are hashed as bytes, never parsed."""
    led = chain_bytes(F.A_LEDGER)
    ev = [json.loads(l) for l in F.A_LEDGER.read_text(encoding="utf-8").splitlines() if l.strip()]
    comp = [e for e in ev if e["event"] == "test_access_completed"]
    names = [e["event"] for e in ev]
    if len(comp) != 1:
        return {"ok": False, "reason": f"expected one completed event, found {len(comp)}", "events": names}
    rec = comp[0]["output_sha256"]
    res = {p: (F.ROOT / p).exists() and sha(F.ROOT / p) == h for p, h in rec.items()}
    on_disk = sorted(p.relative_to(F.ROOT).as_posix() for d in (F.A_FINAL, F.ROOT / "artifacts/phase3/external/results")
                     for p in d.rglob("*") if p.is_file() and p != F.A_LEDGER)
    return {"ok": bool(all(res.values()) and led["chain_ok"] and names.count("test_access_started") == 1),
            "ledger": led, "events": names, "n_outputs_recorded": len(rec), "n_outputs_matching": int(sum(res.values())),
            "mismatched": sorted(k for k, v in res.items() if not v),
            "files_on_disk_not_in_ledger": sorted(set(on_disk) - set(rec)),
            "prediction_files": sorted(p for p in rec if "/predictions/" in p)}


def model_c_p2() -> dict:
    from ..model_c.valstage import bundle_hashes
    fz = json.loads(F.C_FROZEN.read_text(encoding="utf-8"))
    cand = {n: bundle_hashes(F.ROOT / v["bundle"]) == v["bundle_hashes"] for n, v in fz["candidates"].items()}
    pins = json.loads((F.C_P2 / "export/export_pins.json").read_text(encoding="utf-8"))
    pin_map = {b["bundle"]: b["manifest_sha256"] for b in pins["bundles"]}
    exp_ok = {k: sha(F.C_P2 / "export" / k / "manifest.json") == v for k, v in pin_map.items()}
    files_ok = {}
    for b, files in fz["export_files"].items():
        files_ok[b] = all(sha(F.C_P2 / "export" / b / f) == h for f, h in files.items())
    from ..model_c.phase2.export_runtime import PINNED_MANIFEST_SHA256
    pre = json.loads((F.C_P2 / "configs/pretest_protocol.json").read_text(encoding="utf-8"))
    out = {"frozen_candidates_verified": cand, "export_manifest_pins_ok": exp_ok, "export_files_ok": files_ok,
           "runtime_code_pins_ok": all(PINNED_MANIFEST_SHA256.get(k) == v for k, v in pin_map.items()),
           "frozen_sha256": sha(F.C_FROZEN), "pretest_records_same_frozen_sha": pre["model_c_frozen_config_sha256"] == sha(F.C_FROZEN),
           "validation_ledger_prompt2": chain_bytes(F.C_P2 / "logs/validation_ledger_prompt2.jsonl"),
           "external_ledger": chain_bytes(F.C_P2 / "logs/external_ledger.jsonl") if (F.C_P2 / "logs/external_ledger.jsonl").exists() else None,
           "final_test_dir_exists": F.C_FINAL_DIR.exists()}
    out["ok"] = bool(all(cand.values()) and all(exp_ok.values()) and all(files_ok.values()) and out["runtime_code_pins_ok"]
                     and out["pretest_records_same_frozen_sha"] and out["validation_ledger_prompt2"]["chain_ok"]
                     and not out["final_test_dir_exists"])
    return out


def split_manifest() -> dict:
    """Manifest = pair IDs, partitions, groups (no comment text)."""
    m = pd.read_csv(F.SPLIT_MANIFEST, encoding="utf-8-sig", keep_default_na=False)
    part = m["partition"].value_counts().to_dict()
    out = {"sha256": sha(F.SPLIT_MANIFEST), "sha_matches_expected": sha(F.SPLIT_MANIFEST) == F.MANIFEST_SHA256,
           "columns": list(m.columns), "n_rows": len(m), "partition_counts": part}
    exp = F.EXPECTED
    out["counts_match_expected"] = all(part.get(k, 0) == exp[k] for k in ("train", "validation", "test"))
    return out


def no_bc_test_outputs() -> dict:
    hits = []
    for root in (F.ROOT / "artifacts/model_b", F.ROOT / "artifacts/model_c"):
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            n = p.name.lower()
            if "final_test" in p.as_posix().lower() or n.startswith("test_") or "__test" in n or "test_pred" in n or "test_ledger" in n:
                hits.append(p.relative_to(F.ROOT).as_posix())
    files_b = sorted(p.name for p in F.B_FINAL_DIR.rglob("*") if p.is_file()) if F.B_FINAL_DIR.exists() else []
    files_c = sorted(p.name for p in F.C_FINAL_DIR.rglob("*") if p.is_file()) if F.C_FINAL_DIR.exists() else []
    return {"suspect_files": sorted(hits), "model_b_final_test_dir_exists": F.B_FINAL_DIR.exists(),
            "model_b_final_test_files": files_b, "model_c_final_test_dir_exists": F.C_FINAL_DIR.exists(),
            "model_c_final_test_files": files_c,
            "note": "Model B's reserved final_test directory was created EMPTY by its Prompt 2 freeze (cfg.ensure_dirs)",
            "ok": not hits and not files_b and not files_c}


def authorisation_scan() -> dict:
    recognised = [F.ROOT / "artifacts/model_b/phase2/final_test/AUTHORISATION.json",
                  F.ROOT / "artifacts/model_c/phase2/final_test/AUTHORISATION.json",
                  F.ROOT / "artifacts/phase3/final_test/AUTHORISATION.json", F.AUTH_PATH]
    named = sorted(p.relative_to(F.ROOT).as_posix() for p in F.ROOT.rglob("*AUTHORI*")
                   if p.is_file() and not (F.SKIP_PARTS & set(p.parts)))
    return {"recognised_paths_present": [p.relative_to(F.ROOT).as_posix() for p in recognised if p.exists()],
            "all_files_named_like_authorisation": named,
            "coordinated_lock_present": F.LOCK_PATH.exists(), "coordinated_ledger_present": F.LEDGER_PATH.exists()}


def environment() -> dict:
    fr = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    now = sorted(l.strip().lower() for l in fr.splitlines() if l.strip() and not l.startswith("#"))
    lock = F.ROOT / "requirements-model-c-lock.txt"
    ref = sorted(l.strip().lower() for l in lock.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#"))
    locks = {p.name: sha(p) for p in sorted(F.ROOT.glob("requirements*.txt"))}
    return {"python": sys.version.split()[0], "executable": sys.executable, "n_packages": len(now),
            "identical_to_model_c_lock": now == ref, "only_in_env": sorted(set(now) - set(ref))[:20],
            "only_in_lock": sorted(set(ref) - set(now))[:20], "requirement_files_sha256": locks}


def run(stage: str) -> dict:
    from ..model_b import data as DB
    from ..model_b import integrity as I1
    from ..model_c import audit as A1
    from ..model_c import data as D
    from ..model_c.phase2 import audit as A2
    t0 = time.time()
    F.ensure_dirs()
    snap = snapshot()
    snap["area"] = snap.path.map(area)
    snap.to_csv(F.AUDIT / f"protected_hashes_{stage}.csv", index=False, encoding="utf-8")
    d = D.load()
    comb, _ = D.verify(d)
    rep = {"stage": stage, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "n_protected_files": int(len(snap)),
           "protected_bytes": int(snap["size"].sum()), "protected_by_area": snap.area.value_counts().to_dict(),
           "model_c_prompt2_protected_count_reference": 1523,
           "originals": I1.originals(), "split": DB.verify_split(), "split_manifest": split_manifest(),
           "dev_loader": d["info"], "inner_split": DB.verify_inner_against_model_a(d["_mb"]), "combined_dataset": comb,
           "model_a_export": I1.model_a_export(), "model_a_frozen": I1.model_a_frozen(),
           "model_a_test_ledger_and_outputs": model_a_test_outputs(),
           "model_b_prompt1": A1.AB2.model_b_p1(), "model_b_prompt2": A1.model_b_p2(),
           "model_c_prompt1": A2.model_c_p1(), "model_c_prompt2": model_c_p2(),
           "no_model_bc_test_outputs": no_bc_test_outputs(), "authorisation": authorisation_scan(),
           "environment": environment(), "resources": I1.resources()}
    if stage != "start" and (F.AUDIT / "protected_hashes_start.csv").exists():
        start = pd.read_csv(F.AUDIT / "protected_hashes_start.csv", keep_default_na=False)
        rep["comparison_with_start"] = I1.compare(start, snap)
    rep["seconds"] = round(time.time() - t0, 1)
    (F.AUDIT / f"audit_{stage}.json").write_text(json.dumps(rep, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    return rep


def short(rep: dict) -> dict:
    s = {k: rep[k] for k in ("stage", "n_protected_files", "protected_by_area", "seconds")}
    s["originals_ok"] = all(v["matches_project_audit_hash"] for v in rep["originals"].values())
    s["split_manifest"] = {k: rep["split_manifest"][k] for k in ("sha_matches_expected", "partition_counts", "counts_match_expected")}
    s["split"] = rep["split"] if len(json.dumps(rep["split"], default=str)) < 600 else "see audit json"
    s["inner"] = rep["inner_split"] if len(json.dumps(rep["inner_split"], default=str)) < 600 else "see audit json"
    s["combined_dataset"] = rep["combined_dataset"] if len(json.dumps(rep["combined_dataset"], default=str)) < 900 else "see audit json"
    a = rep["model_a_test_ledger_and_outputs"]
    s["model_a_test"] = {k: a.get(k) for k in ("ok", "events", "n_outputs_recorded", "n_outputs_matching", "mismatched",
                                                "files_on_disk_not_in_ledger")}
    fz = rep["model_a_frozen"]
    s["model_a_export_ok"] = rep["model_a_export"].get("ok", rep["model_a_export"])
    s["model_a_frozen_mismatches"] = {k: len(v.get("mismatches", [])) for k, v in fz.items()}
    s["model_b_p1_ok"] = rep["model_b_prompt1"].get("ok")
    s["model_b_p2_ok"] = rep["model_b_prompt2"].get("ok")
    s["model_c_p1_ok"] = rep["model_c_prompt1"].get("ok")
    s["model_c_p2_ok"] = rep["model_c_prompt2"].get("ok")
    s["no_bc_test"] = rep["no_model_bc_test_outputs"]
    s["authorisation"] = rep["authorisation"]
    s["env_identical_to_lock"] = rep["environment"]["identical_to_model_c_lock"]
    if "comparison_with_start" in rep:
        s["comparison_with_start"] = {k: (v if not isinstance(v, list) else (len(v), v[:10])) for k, v in rep["comparison_with_start"].items()}
    return s
