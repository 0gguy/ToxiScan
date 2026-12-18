"""Offline verification of the Model A export (spec section 25). Uses development (validation) text only.

    .venv\\Scripts\\python.exe scripts\\p3_export_verify.py

Writes artifacts/phase3/export/verification/{export_verification.json, resources.csv}.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import jsonschema  # noqa: E402

from toxiscan.phase2 import data as d2  # noqa: E402
from toxiscan.phase3 import p3config as C  # noqa: E402
from toxiscan.phase3.inference import DEFAULT_BUNDLE, MAX_CHARS, ToxiScanA, UntrustedArtifactError  # noqa: E402
from toxiscan.phase3.scoring import P2BundleScorer  # noqa: E402

VER = C.EXPORT / "verification"
OFFLINE = r'''
import socket, sys, json
def _blocked(*a, **k): raise RuntimeError("network access attempted")
socket.socket.connect = _blocked; socket.socket.connect_ex = _blocked; socket.create_connection = _blocked; socket.getaddrinfo = _blocked
sys.path.insert(0, sys.argv[1])
from toxiscan.phase3.inference import ToxiScanA
m = ToxiScanA()
r = m.predict(["tui ekta faltu manush", "valo laglo"])
json.dumps(r)
print("OFFLINE_OK", r[0]["raw"]["is_toxic"], r[1]["raw"]["is_toxic"])
'''


def main():
    VER.mkdir(parents=True, exist_ok=True)
    rep = {}
    m = ToxiScanA()
    schema = json.loads((DEFAULT_BUNDLE / "output_schema.json").read_text())
    val = d2.load_dev()[1]
    texts = val[C.TEXT].tolist()
    # 1. reload equivalence vs the frozen bundle (all validation comments)
    ref = P2BundleScorer(C.P2_MODELS / "classical_B4cal")
    pb, pm = ref.proba(texts)
    db, dm = ref.decide(pb, pm)
    out = m.predict_batch(texts)
    xb = np.array([o["raw"]["probability_toxic"] for o in out])
    xm = np.array([[o["raw"]["category_probabilities"][l] for l in C.LABELS] for o in out])
    rep["reload_equivalence"] = {"n": len(texts), "max_abs_diff_binary": float(np.abs(xb - pb).max()),
                                 "max_abs_diff_categories": float(np.abs(xm - pm).max()),
                                 "binary_decisions_identical": bool((np.array([o["raw"]["is_toxic"] for o in out]) == db).all()),
                                 "category_decisions_identical": bool((np.array([[o["raw"]["category_decisions"][l] for l in C.LABELS]
                                                                                 for o in out]) == dm).all())}
    # 2. schema + JSON serialisation for every output
    for o in out:
        jsonschema.validate(json.loads(json.dumps(o)), schema)
    rep["schema_valid_all_validation_outputs"] = True
    # 3. batch == single
    sub = texts[:200]
    single = [m.predict(t) for t in sub]
    rep["batch_equals_single_200"] = all(json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
                                         for a, b in zip(single, m.predict_batch(sub)))
    # 4. edge cases
    long_ok, long_bad = "a" * MAX_CHARS, "a" * (MAX_CHARS + 1)
    edge = {"empty": "", "whitespace_only": "   \n\t", "none": None, "int": 42, "bytes": b"tui", "list_item_float": 3.5,
            "exactly_max_chars": long_ok, "over_max_chars": long_bad, "bangla_script": "তুই একটা বাজে লোক",
            "mixed_script": "tui ekta বাজে lok", "emoji_only": "😡😡😡", "emoji_mixed": "valo laglo 😍",
            "url_mention": "@rahim dekh https://x.com faltu", "very_repetitive": "haha " * 300}
    res = {}
    for k, v in edge.items():
        o = m.predict(v)
        jsonschema.validate(json.loads(json.dumps(o)), schema)
        res[k] = {"input_status": o["input_status"], "warnings": o["warnings"],
                  "scored": o["raw"] is not None, "review": o["human_review"]["recommended"]}
    assert res["over_max_chars"]["input_status"] == "too_long" and not res["over_max_chars"]["scored"]
    assert res["exactly_max_chars"]["scored"]
    assert res["none"]["input_status"] == "invalid_type" and res["empty"]["input_status"] == "empty"
    rep["edge_cases"] = res
    rep["mixed_batch_order_preserved"] = [o["input_status"] for o in m.predict_batch(["", "valo", None, "x" * 3000])] == \
        ["empty", "ok", "invalid_type", "too_long"]
    # 5. trusted-loading refusals
    ref_res = {}
    for name, kw in {"outside_export_root": {"bundle_dir": C.P2_MODELS / "classical_B4cal"},
                     "wrong_pinned_hash": {"pinned_manifest_sha256": "0" * 64}}.items():
        try:
            ToxiScanA(**kw)
            ref_res[name] = "LOADED (FAIL)"
        except UntrustedArtifactError as e:
            ref_res[name] = f"refused: {e}"[:160]
    rep["untrusted_loading"] = ref_res
    # 6. offline subprocess with sockets disabled and HF offline flags
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    r = subprocess.run([sys.executable, "-c", OFFLINE, str(ROOT / "src")], capture_output=True, text=True, env=env)
    rep["offline_socket_blocked_run"] = {"returncode": r.returncode, "stdout": r.stdout.strip()[-200:],
                                         "stderr_tail": r.stderr.strip()[-300:]}
    r2 = subprocess.run([sys.executable, str(DEFAULT_BUNDLE / "example_usage.py")], capture_output=True, text=True, env=env)
    rep["standalone_example_returncode"] = r2.returncode
    # 7. size on disk
    rep["bundle_size_mib"] = sum(p.stat().st_size for p in DEFAULT_BUNDLE.rglob("*") if p.is_file()) / 2**20
    # 8. resources in a fresh process (psutil)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "p3_measure.py"), "--out", str(VER / "resources.csv"),
                    "--bundle", f"p3:{DEFAULT_BUNDLE}", "--bundle", f"p2:{C.P2_MODELS / 'classical_B4cal'}"], check=True)
    import pandas as pd
    rep["resources"] = pd.read_csv(VER / "resources.csv").to_dict("records")
    rep["all_checks_passed"] = bool(rep["reload_equivalence"]["max_abs_diff_binary"] < 1e-9
                                    and rep["reload_equivalence"]["binary_decisions_identical"]
                                    and rep["reload_equivalence"]["category_decisions_identical"]
                                    and rep["batch_equals_single_200"] and rep["mixed_batch_order_preserved"]
                                    and all(v.startswith("refused") for v in ref_res.values())
                                    and "OFFLINE_OK" in rep["offline_socket_blocked_run"]["stdout"]
                                    and rep["standalone_example_returncode"] == 0)
    (VER / "export_verification.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str),
                                                  encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("edge_cases", "resources")}, indent=1, default=str))
    print(pd.DataFrame(rep["resources"]).round(2).T.to_string())


if __name__ == "__main__":
    main()
