"""Read-only integrity checks of everything Model B must not change (start and end of Prompt 1).

Protected = every existing project file outside ``artifacts/model_b`` and outside the new Model B source,
script, test, notebook and report files (caches excluded). Hashes are compared, never rewritten.
"""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import pandas as pd

from .. import config
from . import mb_config as C

ROOT = C.ROOT
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".venv", ".hf_cache"}
MODEL_B_OWNED = [
    "artifacts/model_b", "src/toxiscan/model_b", "tests/test_model_b_phase1.py", "Bangla_Phase1.ipynb",
    "reports/MODEL_B_PHASE_1_REPORT.md", "requirements-model-b.txt", "requirements-model-b-lock.txt",
]
MODEL_B_SCRIPT_PREFIXES = ("scripts/model_b_", "scripts/build_bangla_phase1_notebook.py")


def is_model_b_owned(rel: str) -> bool:
    return any(rel == o or rel.startswith(o + "/") for o in MODEL_B_OWNED) or rel.startswith(MODEL_B_SCRIPT_PREFIXES)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def protected_files() -> list[Path]:
    out = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if SKIP_PARTS & set(rel.parts):
            continue
        if is_model_b_owned(rel.as_posix()):
            continue
        out.append(p)
    return out


def snapshot() -> pd.DataFrame:
    return pd.DataFrame([{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p), "size": p.stat().st_size}
                         for p in protected_files()])


def compare(start: pd.DataFrame, end: pd.DataFrame) -> dict:
    s, e = start.set_index("path").sha256, end.set_index("path").sha256
    common = s.index.intersection(e.index)
    return {"n_start": int(len(s)), "n_end": int(len(e)),
            "changed": sorted(common[(s[common] != e[common]).values].tolist()),
            "missing": sorted(set(s.index) - set(e.index)),
            "added_outside_model_b": sorted(set(e.index) - set(s.index))}


def originals() -> dict:
    listing = json.loads((C.AUDIT / "provenance" / "mendeley_file_listing_23dp3t88vk_v1.json").read_text(encoding="utf-8")) \
        if (C.AUDIT / "provenance" / "mendeley_file_listing_23dp3t88vk_v1.json").exists() else []
    published = {f["filename"]: f["content_details"]["sha256_hash"] for f in listing}
    rows = {}
    for name, exp in config.ORIGINAL_SHA256.items():
        act = sha(ROOT / name)
        rows[name] = {"sha256": act, "matches_project_audit_hash": act == exp,
                      "matches_mendeley_published_hash": (act == published[name]) if name in published else None}
    return rows


def model_a_export() -> dict:
    exp = ROOT / "artifacts" / "phase3" / "export"
    lines = (exp / "checksums_modelA_v1.txt").read_text(encoding="utf-8").splitlines()
    bad, n = [], 0
    for ln in lines:
        if not ln.strip():
            continue
        h, rel = ln.split(None, 1)
        n += 1
        if sha(exp / rel.strip()) != h:
            bad.append(rel)
    from ..phase3 import inference as inf_a
    man_ok = sha(exp / "modelA_v1" / "manifest.json") == inf_a.PINNED_MANIFEST_SHA256
    return {"n_files_checked": n, "mismatches": bad, "pinned_manifest_ok": man_ok, "ok": not bad and man_ok}


def model_a_frozen() -> dict:
    out = {}
    fc = json.loads((ROOT / "artifacts/phase3/configs/frozen_candidates.json").read_text(encoding="utf-8"))
    bad = [p for m in fc["candidates"].values() for p, h in m["files"].items() if sha(ROOT / p) != h]
    out["phase3_frozen_candidates"] = {"n_candidates": len(fc["candidates"]), "mismatches": bad,
                                       "provisional_winner": fc["provisional_winner"]}
    pp = json.loads((ROOT / "artifacts/phase3/configs/pretest_protocol.json").read_text(encoding="utf-8"))
    bad2 = [p for p, h in pp["file_sha256"].items() if sha(ROOT / p) != h]
    out["phase3_pretest_protocol"] = {"n_files": len(pp["file_sha256"]), "mismatches": bad2,
                                      "note": "some listed code files were legitimately edited after the Model A test run (reporting scripts); see Model A Phase 3 report"}
    f2 = json.loads((ROOT / "artifacts/phase2/configs/finalists_frozen.json").read_text(encoding="utf-8"))
    bad3 = []
    for name, rec in f2["finalists"].items():
        for rel, h in rec["files_sha256"].items():
            if sha(ROOT / rec["bundle"] / rel) != h:
                bad3.append(f"{name}/{rel}")
    out["phase2_finalists_frozen"] = {"n_finalists": len(f2["finalists"]), "mismatches": bad3}
    return out


def test_ledger() -> dict:
    """Ledger METADATA only (event names, timestamps, hash chain). No test result is read or used."""
    p = ROOT / "artifacts/phase3/final_test/test_access_ledger.jsonl"
    raw = p.read_bytes()
    chunks = [c + b"\n" for c in raw.split(b"\n") if c.strip()]     # raw bytes incl. Windows \r\n
    ev = [json.loads(c.decode("utf-8")) for c in chunks]
    chain_ok, prev = True, b""
    for i, e in enumerate(ev):
        if e.get("previous_ledger_sha256") != hashlib.sha256(prev).hexdigest():
            chain_ok = False
        prev = b"".join(chunks[: i + 1])
    return {"sha256": hashlib.sha256(raw).hexdigest(), "events": [(e["event"], e["timestamp"]) for e in ev],
            "hash_chain_ok": chain_ok}


def resources() -> dict:
    import psutil
    import torch
    vm = psutil.virtual_memory()
    r = {"platform": platform.platform(), "python": platform.python_version(),
         "interpreter": str(Path(__import__("sys").executable)),
         "cpu": platform.processor(), "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(False),
         "ram_total_gb": round(vm.total / 2**30, 1), "ram_available_gb": round(vm.available / 2**30, 1),
         "disk_free_gb_D": round(shutil.disk_usage(str(ROOT)).free / 2**30, 1),
         "torch": torch.__version__, "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        f, t = torch.cuda.mem_get_info()
        r.update({"gpu": torch.cuda.get_device_name(0), "gpu_free_gb": round(f / 2**30, 2), "gpu_total_gb": round(t / 2**30, 2)})
    return r


def run(stage: str) -> dict:
    from . import data as D
    t0 = time.time()
    C.AUDIT.mkdir(parents=True, exist_ok=True)
    snap = snapshot()
    snap.to_csv(C.AUDIT / f"protected_hashes_{stage}.csv", index=False, encoding="utf-8")
    split = D.verify_split()
    d = D.load_all()
    inner = D.verify_inner_against_model_a(d)
    rep = {"stage": stage, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
           "n_protected_files": int(len(snap)), "protected_bytes": int(snap["size"].sum()),
           "originals": originals(), "split": split, "dev_loader": d["info"], "inner_split": inner,
           "model_a_export": model_a_export(), "model_a_frozen": model_a_frozen(),
           "model_a_test_ledger": test_ledger(), "resources": resources()}
    if stage == "end":
        start = pd.read_csv(C.AUDIT / "protected_hashes_start.csv", keep_default_na=False)
        rep["comparison_with_start"] = compare(start, snap)
    rep["seconds"] = round(time.time() - t0, 1)
    (C.AUDIT / f"audit_{stage}.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return rep
