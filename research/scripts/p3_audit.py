"""Phase 3 read-only integrity audit.

    .venv\\Scripts\\python.exe scripts\\p3_audit.py --stage start   # snapshot before Phase 3 work
    .venv\\Scripts\\python.exe scripts\\p3_audit.py --stage end     # re-hash and compare with the snapshot

Reads protected files and writes only under artifacts/phase3/audit/. Never opens test text or labels:
partition sizes come from the manifest's partition column only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan import config  # noqa: E402
from toxiscan.phase2 import data as d2  # noqa: E402
from toxiscan.phase3 import p3config as C  # noqa: E402


def protected_files() -> list[Path]:
    files = [ROOT / n for n in ("Banglish.xlsx", "Bangla.xlsx", "Banglish.ipynb", "Banglish_Phase1.ipynb",
                                "Banglish_Phase2.ipynb", "README.md", "requirements.txt", "requirements-lock.txt",
                                "requirements-phase2.txt", "requirements-phase2-lock.txt",
                                "requirements-phase2-gpu.txt")]
    files += sorted((ROOT / "reports").glob("PHASE_1*.md")) + sorted((ROOT / "reports").glob("PHASE_2_REPORT.md"))
    for sub in ("artifacts",):
        for p in sorted((ROOT / sub).rglob("*")):
            if p.is_file() and "phase3" not in p.relative_to(ROOT).parts:
                files.append(p)
    for p in sorted((ROOT / "src" / "toxiscan").rglob("*.py")):
        if "phase3" not in p.parts:
            files.append(p)
    files += sorted((ROOT / "tests").glob("test_phase[12].py"))
    files += [ROOT / "scripts" / n for n in ("run_phase1.py", "run_phase2.py", "p2_train.py", "p2_finalise.py",
                                             "p2_gpu_check.py")]
    return [f for f in files if f.exists()]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def snapshot() -> pd.DataFrame:
    rows = []
    for p in protected_files():
        rows.append({"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p), "size": p.stat().st_size})
    return pd.DataFrame(rows)


def split_checks() -> dict:
    v = d2.verify_split()
    m = pd.read_csv(config.SPLITS_DIR / "split_manifest.csv", encoding="utf-8-sig", keep_default_na=False,
                    usecols=["pair_id", "partition", "group_id", "group_size"])
    sizes = m.partition.value_counts().to_dict()
    inc = m[m.partition != "excluded"]
    groups_cross = int((inc.groupby("group_id").partition.nunique() > 1).sum())
    d = d2.load_all()
    inner = {k: len(d[k]) for k in ("fit", "dev_sel", "dev_cal")}
    out = {**v, "partition_sizes": sizes, "total_retained": int(len(inc)),
           "sizes_ok": all(sizes.get(k) == n for k, n in C.EXPECTED_SIZES.items()) and len(inc) == 10158,
           "groups_spanning_partitions": groups_cross, "inner_split_sizes": inner,
           "inner_ok": inner == C.EXPECTED_INNER}
    out["all_ok"] = bool(out["manifest_ok"] and out["fingerprint_ok"] and out["sizes_ok"] and out["inner_ok"]
                         and groups_cross == 0)
    return out


def phase2_frozen_check() -> dict:
    fz = json.loads((ROOT / "artifacts/phase2/configs/finalists_frozen.json").read_text(encoding="utf-8"))
    bad = []
    for name, rec in fz["finalists"].items():
        for rel, h in rec["files_sha256"].items():
            p = ROOT / rec["bundle"] / rel
            if not p.exists() or sha(p) != h:
                bad.append(f"{name}/{rel}")
    ledger = [json.loads(l) for l in open(ROOT / "artifacts/phase2/logs/validation_ledger.jsonl", encoding="utf-8")]
    return {"finalists": list(fz["finalists"]), "hash_mismatches": bad, "validation_ledger_entries": len(ledger)}


def resources() -> dict:
    import psutil
    import torch
    du = shutil.disk_usage(ROOT)
    vm = psutil.virtual_memory()
    out = {"platform": platform.platform(), "python": sys.version.split()[0], "cpu": platform.processor(),
           "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
           "ram_total_gb": round(vm.total / 2**30, 1), "ram_available_gb": round(vm.available / 2**30, 1),
           "disk_free_gb_D": round(du.free / 2**30, 1), "torch": torch.__version__,
           "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        out.update(gpu=torch.cuda.get_device_name(0), gpu_free_gb=round(free / 2**30, 2),
                   gpu_total_gb=round(total / 2**30, 2), cuda=torch.version.cuda)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["start", "end"], required=True)
    a = ap.parse_args()
    C.AUDIT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    snap = snapshot()
    res = {"stage": a.stage, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "n_protected_files": len(snap),
           "protected_bytes": int(snap["size"].sum()), "split": split_checks(), "phase2_frozen": phase2_frozen_check()}
    if a.stage == "start":
        snap.to_csv(C.AUDIT / "protected_hashes_start.csv", index=False)
        p1 = pd.read_csv(ROOT / "artifacts/phase2/logs/phase1_integrity_snapshot.csv")
        cur = snap.set_index("path")["sha256"]
        res["phase1_snapshot_mismatches"] = [r.path for r in p1.itertuples()
                                             if cur.get(Path(r.path).as_posix() if not Path(r.path).is_absolute()
                                                        else Path(r.path).relative_to(ROOT).as_posix()) != r.sha256]
        res["resources"] = resources()
    else:
        snap.to_csv(C.AUDIT / "protected_hashes_end.csv", index=False)
        start = pd.read_csv(C.AUDIT / "protected_hashes_start.csv").set_index("path")["sha256"]
        cur = snap.set_index("path")["sha256"]
        res["changed"] = sorted(p for p in start.index if p in cur.index and cur[p] != start[p])
        res["missing"] = sorted(p for p in start.index if p not in cur.index)
        res["added_outside_phase3"] = sorted(p for p in cur.index if p not in start.index)
    res["seconds"] = round(time.time() - t, 1)
    (C.AUDIT / f"audit_{a.stage}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "phase1_snapshot_mismatches"} |
                     {"phase1_snapshot_mismatches": len(res.get("phase1_snapshot_mismatches", []))}, indent=1))


if __name__ == "__main__":
    main()
