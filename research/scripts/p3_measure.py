"""Isolated-process CPU resource measurement (Phase 2 review correction D; reused for the Phase 3 export).

    .venv\\Scripts\\python.exe scripts\\p3_measure.py --out <csv> --bundle p2:<dir> [--bundle p3:<dir> ...]

Each bundle is measured in a FRESH Python subprocess, so memory from one bundle never leaks into
another. Memory comes from psutil (Windows: working set = rss, peak working set = peak_wset).
Latency uses development (DEV_CAL) comments only.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def worker(spec: str, n_single: int, threads: int):
    import time

    import psutil
    proc = psutil.Process()
    rss = lambda: proc.memory_info().rss / 2**20  # noqa: E731
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    torch.set_num_threads(threads)
    from toxiscan.phase2 import data as d2
    texts = d2.load_all()["dev_cal"]["text_banglish"].tolist()
    import gc
    gc.collect()
    base = rss()
    kind, path = spec.split(":", 1)
    t = time.perf_counter()
    if kind == "p2":
        from toxiscan.phase2.inference import ToxiScanPredictor
        m = ToxiScanPredictor(path, device="cpu")
        call = lambda xs: m.predict(xs)  # noqa: E731
    else:
        from toxiscan.phase3.inference import ToxiScanA
        m = ToxiScanA(path)
        call = lambda xs: m.predict(xs)  # noqa: E731
    load_s = time.perf_counter() - t
    after_load = rss()
    t = time.perf_counter(); call(texts[:8]); warm = time.perf_counter() - t
    lat = []
    for x in texts[:n_single]:
        t = time.perf_counter(); call(x); lat.append((time.perf_counter() - t) * 1000)
    t = time.perf_counter(); call(texts); batch_s = time.perf_counter() - t
    mi = proc.memory_info()
    peak = getattr(mi, "peak_wset", None)
    out = {"bundle": Path(path).name, "kind": kind, "torch_threads": torch.get_num_threads(),
           "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"), "rss_baseline_mib": base,
           "rss_after_load_mib": after_load, "load_increase_mib": after_load - base,
           "rss_after_inference_mib": rss(), "peak_working_set_mib": peak / 2**20 if peak else None,
           "load_seconds": load_s, "warmup_seconds_8": warm, "n_single": len(lat),
           "single_ms_median": float(np.median(lat)), "single_ms_p95": float(np.percentile(lat, 95)),
           "batch_n": len(texts), "batch_ms_per_comment": batch_s * 1000 / len(texts)}
    print("RESULT " + json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker")
    ap.add_argument("--n-single", type=int, default=200)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, a.n_single, a.threads)
        return
    import pandas as pd
    rows = []
    for b in a.bundle:
        r = subprocess.run([PY, __file__, "--worker", b, "--out", "-", "--n-single", str(a.n_single),
                            "--threads", str(a.threads)], capture_output=True, text=True, encoding="utf-8",
                           env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1",
                                "TRANSFORMERS_OFFLINE": "1"})
        line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
        if r.returncode != 0 or not line:
            rows.append({"bundle": b, "error": (r.stderr or "")[-800:]})
        else:
            rows.append(json.loads(line[0][7:]))
        print(rows[-1])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
