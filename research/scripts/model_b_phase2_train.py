r"""Prompt 2 neural runs (BanglaBERT only, max 3).  .venv\Scripts\python.exe scripts\model_b_phase2_train.py R9|R10|R11a|R11b"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from toxiscan.model_b import data as D  # noqa: E402
from toxiscan.model_b.phase2 import cfg as C  # noqa: E402
from toxiscan.model_b.phase2 import train2  # noqa: E402

RUNS = {"R9": dict(prep="P2", emoji="E0", seed=42), "R10": dict(prep="PO", emoji="E0", seed=42),
        "R11b": dict(prep="PO", emoji="E2", seed=42)}


def main(tag, **kw):
    spec = RUNS.get(tag) or kw
    cfg = train2.run_cfg(**spec)
    led = C.LOGS / "neural_runs.jsonl"
    prev = [json.loads(l) for l in led.read_text(encoding="utf-8").splitlines()] if led.exists() else []
    done = {r["tag"] for r in prev if r["status"] == "completed"}
    if tag in done:
        raise SystemExit(f"{tag} already completed")
    if len({r["tag"] for r in prev if r["status"] == "completed"}) >= 3:
        raise SystemExit("neural budget (3 runs) exhausted")
    d = D.load_all()
    t0 = time.time()
    print("=== Prompt 2 run", tag, cfg.name, flush=True)
    try:
        res = train2.train(cfg, d, log=lambda s: print(s, flush=True))
        rec = {"tag": tag, "run": cfg.name, "status": "completed", "best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"],
               "stopped_early": res["stopped_early"], "train_seconds": res["train_seconds"], "peak_gpu_mib": res["peak_gpu_mib"],
               **{f"dev_sel_{k}": res["dev_sel_final"][k] for k in ("ml_macro_f1_bestglobal", "ml_macro_ap", "binary_macro_f1")}}
    except Exception as e:  # noqa: BLE001
        rec = {"tag": tag, "run": cfg.name, "status": "failed", "error": repr(e), "traceback": traceback.format_exc()[-3000:]}
        print("FAILED", rec["error"], flush=True)
    rec.update({"wall_seconds": time.time() - t0, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
    with open(led, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], **({"prep": sys.argv[2], "emoji": sys.argv[3], "seed": int(sys.argv[4])} if len(sys.argv) > 4 else {}))
