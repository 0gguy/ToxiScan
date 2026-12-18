"""Train pre-declared Phase 2 neural runs.

Usage:  .venv\\Scripts\\python.exe scripts\\p2_train.py charcnn:E0:none:42 xlmr:E0:none:42 ...
        spec = <arch>:<preprocessing>:<pos_weight>:<seed>[:<lr>]
Every attempt (completed or failed) is appended to artifacts/phase2/logs/neural_runs.jsonl.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toxiscan.phase2 import data, experiments as ex, p2config as C  # noqa: E402
from toxiscan.phase2.train import train_run  # noqa: E402


def parse(spec: str):
    parts = spec.split(":")
    arch, pre, pw, seed = parts[:4]
    if arch == "charcnn":
        return ex.charcnn(pre, pw, int(seed))
    lr = float(parts[4]) if len(parts) > 4 else 2e-5
    return ex.transformer(arch, pre, pw, int(seed), lr)


def main(specs):
    for p in C.ALL_DIRS:
        p.mkdir(parents=True, exist_ok=True)
    d = data.load_all()
    log_path = C.LOGS / "neural_runs.jsonl"

    def log(msg):
        print(msg, flush=True)
        with open(C.LOGS / "neural_training.log", "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")

    for spec in specs:
        cfg = parse(spec)
        if (C.METRICS / f"run__{cfg.name}.json").exists():
            log(f"[{cfg.name}] already completed - skipping (delete its run json to retrain)")
            continue
        log(f"[{cfg.name}] starting")
        t0 = time.time()
        try:
            res = train_run(cfg, d, log=log)
            entry = {"run": cfg.name, "status": "completed", "best_epoch": res["best_epoch"],
                     "epochs_run": res["epochs_run"], "train_seconds": res["train_seconds"],
                     "peak_gpu_mib": res["peak_gpu_mib"],
                     "dev_sel_ml_macro_f1": res["dev_sel_final"]["ml_macro_f1"],
                     "dev_sel_ml_macro_f1_bestglobal": res["dev_sel_final"]["ml_macro_f1_bestglobal"],
                     "dev_sel_binary_macro_f1": res["dev_sel_final"]["binary_macro_f1"]}
        except Exception as e:  # noqa: BLE001 - failures are recorded, never hidden
            entry = {"run": cfg.name, "status": "failed", "error": repr(e), "traceback": traceback.format_exc()}
            log(f"[{cfg.name}] FAILED: {e!r}")
        entry["wall_seconds"] = time.time() - t0
        entry["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        log(json.dumps(entry))


if __name__ == "__main__":
    main(sys.argv[1:])
