"""Read-only integrity audit for Model B Prompt 2 (start / end). Hashes are compared, never rewritten.

Protected = every project file outside the Prompt 2-owned paths (cfg.OWNED), caches excluded. This includes
the original Excel files and notebook, Model A, the shared split and every Model B Prompt 1 file.
"""
from __future__ import annotations

import hashlib
import json
import time

import pandas as pd

from .. import data as D
from .. import integrity as I1        # Prompt 1 helpers (read-only reuse)
from .. import mb_config as C1
from . import cfg as C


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


def _chain(path) -> dict:
    raw = path.read_bytes()
    chunks = [c + b"\n" for c in raw.split(b"\n") if c.strip()]
    ev = [json.loads(c.decode("utf-8")) for c in chunks]
    ok, prev = True, b""
    for i, e in enumerate(ev):
        if e.get("previous_ledger_sha256") != hashlib.sha256(prev).hexdigest():
            ok = False
        prev = b"".join(chunks[: i + 1])
    return {"sha256": hashlib.sha256(raw).hexdigest(), "events": [(e["event"], e["timestamp"]) for e in ev], "hash_chain_ok": ok}


def model_b_p1() -> dict:
    """Prompt 1 frozen finalists, validation ledger and frozen protocol."""
    fz = json.loads((C1.CONFIGS / "finalists_frozen.json").read_text(encoding="utf-8"))
    from ..evaluation import bundle_hashes
    bad = [n for n, f in fz["finalists"].items() if bundle_hashes(C1.ROOT / f["bundle"]) != f["files_sha256"]]
    prot = json.loads((C1.LOGS / "protocol_freeze.jsonl").read_text(encoding="utf-8").splitlines()[0])
    led = _chain(C1.LOGS / "validation_ledger.jsonl")
    starts = sum(1 for e, _ in led["events"] if e == "validation_scoring_started")
    return {"n_finalists": len(fz["finalists"]), "finalist_mismatches": bad,
            "protocol_sha_ok": I1.sha(C1.CONFIGS / "DEV_PROTOCOL.md") == prot["DEV_PROTOCOL.md"],
            "validation_ledger": led, "validation_scoring_starts": starts,
            "test_named_outputs": [p.name for p in C1.P1.rglob("*") if p.is_file() and p.name.startswith("test__")],
            "ok": not bad and led["hash_chain_ok"] and starts == 1}


def run(stage: str) -> dict:
    t0 = time.time()
    C.ensure_dirs()
    snap = snapshot()
    snap.to_csv(C.AUDIT / f"protected_hashes_{stage}.csv", index=False, encoding="utf-8")
    split = D.verify_split()
    d = D.load_all()                                    # streams the CSV; test records discarded unread
    for k in ("train", "val"):
        D.assert_no_test(d[k])
    inner = D.verify_inner_against_model_a(d)
    rep = {"stage": stage, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "n_protected_files": int(len(snap)),
           "protected_bytes": int(snap["size"].sum()), "originals": I1.originals(), "split": split,
           "dev_loader": d["info"], "inner_split": inner, "model_a_export": I1.model_a_export(),
           "model_a_frozen": I1.model_a_frozen(), "model_a_test_ledger": I1.test_ledger(),
           "model_b_prompt1": model_b_p1(), "resources": I1.resources()}
    if stage != "start" and (C.AUDIT / "protected_hashes_start.csv").exists():
        start = pd.read_csv(C.AUDIT / "protected_hashes_start.csv", keep_default_na=False)
        rep["comparison_with_start"] = I1.compare(start, snap)
    rep["seconds"] = round(time.time() - t0, 1)
    (C.AUDIT / f"audit_{stage}.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return rep


def short(rep: dict) -> dict:
    s = {k: rep[k] for k in ("n_protected_files", "dev_loader", "seconds")}
    s["originals_ok"] = all(v["matches_project_audit_hash"] for v in rep["originals"].values())
    s["split_all_ok"], s["inner_all_ok"] = rep["split"]["all_ok"], rep["inner_split"]["all_ok"]
    s["split"] = {k: rep["split"][k] for k in ("manifest_sha256", "fingerprint", "partition_sizes", "n_retained")}
    s["model_a_export_ok"] = rep["model_a_export"]["ok"]
    s["model_a_frozen_mismatches"] = {k: len(v["mismatches"]) for k, v in rep["model_a_frozen"].items()}
    s["model_a_test_ledger"] = rep["model_a_test_ledger"]
    mb = rep["model_b_prompt1"]
    s["model_b_p1"] = {k: mb[k] for k in ("n_finalists", "finalist_mismatches", "protocol_sha_ok", "validation_scoring_starts", "test_named_outputs", "ok")}
    s["model_b_p1"]["validation_ledger_chain_ok"] = mb["validation_ledger"]["hash_chain_ok"]
    if "comparison_with_start" in rep:
        s["comparison"] = {k: (v if isinstance(v, int) else len(v)) for k, v in rep["comparison_with_start"].items()}
    return s
