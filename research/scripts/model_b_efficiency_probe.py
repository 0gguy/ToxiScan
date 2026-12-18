"""Fresh-process load/latency/memory probe for ONE Model B development bundle (development texts only).

    .venv\\Scripts\\python.exe scripts\\model_b_efficiency_probe.py <bundle_dir> <cpu|cuda> <n_texts>

Prints one JSON line. Texts come from DEV_SEL (official training partition). Never touches test or
validation text. Measures: import+load seconds, RSS before/after load (psutil), batch-1 latency
(median/p95 over the first n texts), batch-64 throughput, and returns the probabilities of the first
n texts so the parent can check reload determinism and CPU/GPU equivalence.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(bundle, device, n):
    import psutil
    proc = psutil.Process(os.getpid())
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    import numpy as np

    from toxiscan.model_b import data as D
    from toxiscan.model_b.inference import ToxiScanBDevelopmentPredictor
    t_imp = time.perf_counter() - t0
    d = D.load_all()
    texts = d["dev_sel"]["text_bangla"].tolist()[:n]
    rss1 = proc.memory_info().rss
    t1 = time.perf_counter()
    p = ToxiScanBDevelopmentPredictor(bundle, device=device)
    load_s = time.perf_counter() - t1
    rss2 = proc.memory_info().rss
    p.predict_proba(texts[:2])                      # warm-up
    lat = []
    for t in texts:
        s = time.perf_counter()
        p.predict_proba([t])
        lat.append(time.perf_counter() - s)
    s = time.perf_counter()
    pb, Pm = p.predict_proba(texts)
    batch_s = time.perf_counter() - s
    rss3 = proc.memory_info().rss
    out = {"bundle": Path(bundle).name, "device": device, "n_texts": n, "import_seconds": t_imp,
           "load_seconds": load_s, "rss_mib_before_load": (rss1) / 2**20, "rss_mib_after_load": rss2 / 2**20,
           "rss_mib_after_inference": rss3 / 2**20, "model_rss_increase_mib": (rss2 - rss1) / 2**20,
           "latency_batch1_median_ms": float(np.median(lat) * 1000), "latency_batch1_p95_ms": float(np.quantile(lat, 0.95) * 1000),
           "throughput_batched_comments_per_s": n / batch_s,
           "bundle_mib": sum(f.stat().st_size for f in Path(bundle).rglob("*") if f.is_file()) / 2**20,
           "p_toxic": [float(x) for x in pb], "p_labels": np.asarray(Pm, float).round(10).tolist(),
           "threads": __import__("torch").get_num_threads() if p.arch != "classical" else None,
           "rss_baseline_mib": rss0 / 2**20}
    print("JSON::" + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
