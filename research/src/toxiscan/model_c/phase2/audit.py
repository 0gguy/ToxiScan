"""Read-only integrity audit for Model C Prompt 2 (stages ``start`` / ``end``). Hashes are compared, never rewritten.

Protected = every project file outside the Prompt 2-owned paths (cfg.OWNED), caches excluded. Compared with Prompt 1 the
protected set now ALSO contains every Model C Prompt 1 file (artifacts/model_c/phase1, src/toxiscan/model_c/*.py,
Combined_Phase1.ipynb, Prompt 1 report, scripts, tests and requirements).
"""
from __future__ import annotations

import hashlib
import json
import time

import pandas as pd

from ...model_b import integrity as I1
from .. import audit as A1
from .. import data as D
from . import cfg as C
from .io import save_json, sha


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


def model_c_p1() -> dict:
    """Prompt 1 frozen finalists, validation ledger chain, protocol freeze hashes, deviations and outputs."""
    from ..valstage import bundle_hashes
    fr = json.loads(C.P1_FROZEN.read_text(encoding="utf-8"))
    bund = {}
    for n, f in fr["finalists"].items():
        now = bundle_hashes(C.ROOT / f["bundle"])
        bund[n] = now == f["files_sha256"]
    raw = C.P1_LEDGER.read_bytes().splitlines(keepends=True)      # exact bytes (Windows text mode wrote CRLF)
    lines = [r.decode("utf-8").rstrip("\r\n") for r in raw]
    chain, prev = True, b""
    for r, ln in zip(raw, lines):
        e = json.loads(ln)
        chain &= e["previous_ledger_sha256"] == hashlib.sha256(prev).hexdigest()
        prev += r
    events = [json.loads(l)["event"] for l in lines]
    outs = json.loads(lines[-1]).get("outputs_sha256", {})
    out_ok = {k: sha(C.P1_VALPRED / k) == v for k, v in outs.items()}
    pf = [json.loads(l) for l in (C.P1 / "logs/protocol_freeze.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][0]
    proto_ok = (sha(C.P1 / "configs/DEV_PROTOCOL.md") == pf["DEV_PROTOCOL.md"]
                and sha(C.P1 / "configs/dev_protocol.json") == pf["dev_protocol.json"])
    n_dev = sum(1 for l in (C.P1 / "logs/deviations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    rep = {"frozen_finalists_verified": bund, "all_frozen_verified": all(bund.values()), "validation_ledger_events": events,
           "validation_ledger_chain_ok": bool(chain), "validation_outputs_match_ledger": out_ok,
           "protocol_freeze_hashes_ok": proto_ok, "n_p1_deviations": n_dev,
           "test_prediction_files": sorted(p.name for p in C.P1.rglob("*test*") if p.is_file())}
    rep["ok"] = bool(rep["all_frozen_verified"] and chain and all(out_ok.values()) and proto_ok
                     and events == ["validation_scoring_started", "validation_scoring_completed"]
                     and not rep["test_prediction_files"])
    return rep


def run(stage: str) -> dict:
    t0 = time.time()
    C.ensure_dirs()
    snap = snapshot()
    snap.to_csv(C.AUDIT / f"protected_hashes_{stage}.csv", index=False, encoding="utf-8")
    from ...model_b import data as DB
    split = DB.verify_split()
    d = D.load()
    inner = DB.verify_inner_against_model_a(d["_mb"])
    comb, _ = D.verify(d)
    by_area = snap.assign(area=snap.path.map(lambda p: "model_c_phase1" if p.startswith(("artifacts/model_c/phase1", "src/toxiscan/model_c/"))
                                             or "model_c" in p or "Combined_Phase1" in p or "MODEL_C_PHASE_1" in p
                                             else ("model_b" if "model_b" in p or "Bangla_" in p or "MODEL_B" in p else "model_a_shared_other")))
    rep = {"stage": stage, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "n_protected_files": int(len(snap)),
           "protected_bytes": int(snap["size"].sum()), "protected_by_area": by_area.area.value_counts().to_dict(),
           "prompt1_protected_count_reference": 1196, "originals": I1.originals(), "split": split,
           "dev_loader": d["info"], "inner_split": inner, "combined_dataset": comb,
           "model_a_export": I1.model_a_export(), "model_a_frozen": I1.model_a_frozen(),
           "model_a_test_ledger": I1.test_ledger(), "model_b_prompt1": A1.AB2.model_b_p1(), "model_b_prompt2": A1.model_b_p2(),
           "model_c_prompt1": model_c_p1(), "resources": I1.resources(),
           "authorisation_files_present": sorted(p.relative_to(C.ROOT).as_posix() for p in C.ROOT.rglob("*AUTHORI*")
                                                 if p.is_file() and not (C.SKIP_PARTS & set(p.parts)))}
    if stage != "start" and (C.AUDIT / "protected_hashes_start.csv").exists():
        start = pd.read_csv(C.AUDIT / "protected_hashes_start.csv", keep_default_na=False)
        rep["comparison_with_start"] = I1.compare(start, snap)
    rep["seconds"] = round(time.time() - t0, 1)
    save_json(rep, C.AUDIT / f"audit_{stage}.json")
    return rep


def short(rep: dict) -> dict:
    s = A1.short(rep)
    s["model_c_p1_ok"] = rep["model_c_prompt1"]["ok"]
    s["protected_by_area"] = rep["protected_by_area"]
    s["authorisation_files_present"] = rep["authorisation_files_present"]
    if "comparison_with_start" in rep:
        s["comparison_with_start"] = {k: (v if not isinstance(v, list) else len(v)) for k, v in rep["comparison_with_start"].items()}
    return s
