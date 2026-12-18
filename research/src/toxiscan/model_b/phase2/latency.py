"""Fresh-process CPU fp32 single-comment latency (protocol s15). Run in a NEW process per model:
    python -m toxiscan.model_b.phase2.latency <candidate>"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main(name: str, n: int = 100):
    import numpy as np
    import psutil

    from .. import data as D
    from .. import mb_config as C1
    from . import cfg as C
    from . import valstages as VS
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    sc, post = VS.load(name, device="cpu")
    load_s = time.perf_counter() - t0
    texts = list(D.load_all()["dev_sel"][C1.TEXT].sample(n, random_state=C.SEED))
    VS.V.predict(sc, post, texts[:3])                       # warm-up
    if hasattr(sc, "_cache"):
        sc._cache.clear()
    lat = []
    for t in texts:
        s = time.perf_counter()
        VS.V.predict(sc, post, [t])
        lat.append((time.perf_counter() - s) * 1000)
        if hasattr(sc, "_cache"):
            sc._cache.clear()
    out = {"model": name, "device": "cpu", "precision": "fp32", "n": n, "load_seconds": load_s,
           "median_ms": float(np.median(lat)), "p95_ms": float(np.percentile(lat, 95)), "mean_ms": float(np.mean(lat)),
           "rss_mib_after": proc.memory_info().rss / 2**20, "rss_mib_delta": (proc.memory_info().rss - rss0) / 2**20,
           "torch_threads": __import__("torch").get_num_threads()}
    C.METRICS.mkdir(parents=True, exist_ok=True)
    (C.METRICS / f"latency__{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
