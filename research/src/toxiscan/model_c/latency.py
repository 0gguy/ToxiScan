"""CPU efficiency and reload checks for frozen Model C development bundles, each measured in a FRESH subprocess.

Windows-compatible memory via psutil (RSS = working set; ``peak_wset`` = peak working set). Single-comment latency is
measured separately for Banglish and Bangla DEV_SEL texts, both for the bare model (raw scores) and the full development
pipeline (input policy + preprocessing + scoring + calibration + JSON). Network is NOT physically disconnected;
the child runs with HF_HUB_OFFLINE=1 and loads only local files.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import cfg as C
from . import data as D


def child(bundle: str, texts_path: str, out_path: str):
    import psutil
    proc = psutil.Process()
    r = {"rss0_mib": proc.memory_info().rss / 2**20}
    import torch
    torch.set_num_threads(max(1, psutil.cpu_count(False)))
    texts = json.loads(Path(texts_path).read_text(encoding="utf-8"))
    from toxiscan.model_c.predictor import ToxiScanCDevelopmentPredictor
    r["rss_after_imports_mib"] = proc.memory_info().rss / 2**20
    t0 = time.perf_counter()
    p = ToxiScanCDevelopmentPredictor(bundle, "cpu")
    r["load_seconds"] = time.perf_counter() - t0
    r["rss_after_load_mib"] = proc.memory_info().rss / 2**20
    r["threads"] = torch.get_num_threads()
    p.predict(texts["banglish"][:3])                                  # warm-up
    for s in ("banglish", "bangla"):
        bare, full = [], []
        for t in texts[s][:100]:
            t0 = time.perf_counter(); p.scorer.logits([t]); bare.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); json.dumps(p.predict(t)); full.append(time.perf_counter() - t0)
        r[f"{s}_bare_median_ms"] = 1000 * float(np.median(bare)); r[f"{s}_bare_p95_ms"] = 1000 * float(np.quantile(bare, .95))
        r[f"{s}_pipeline_median_ms"] = 1000 * float(np.median(full)); r[f"{s}_pipeline_p95_ms"] = 1000 * float(np.quantile(full, .95))
    allt = texts["banglish"] + texts["bangla"]
    t0 = time.perf_counter()
    batch = p.predict(allt)
    r["batch_throughput_per_s"] = len(allt) / (time.perf_counter() - t0)
    single = [p.predict(t) for t in allt[:40]]
    r["batch_vs_single_max_abs_dp"] = float(max(abs(a["binary"]["probability"] - b["binary"]["probability"]) for a, b in zip(batch[:40], single)))
    r["batch_order_preserved"] = all(a["binary"]["decision"] == b["binary"]["decision"] for a, b in zip(batch[:40], single))
    p2 = ToxiScanCDevelopmentPredictor(bundle, "cpu")
    again = p2.predict(allt[:40])
    r["reload_max_abs_dp"] = float(max(abs(a["binary"]["probability"] - b["binary"]["probability"]) for a, b in zip(single, again)))
    r["invalid_inputs"] = {k: p.predict(v)["input_status"] for k, v in
                           {"int": 5, "empty": "  ", "too_long": "a" * 2001, "emoji_only": "😂😂", "other_script": "Привет как дела друг"}.items()}
    r["peak_working_set_mib"] = proc.memory_info().peak_wset / 2**20 if hasattr(proc.memory_info(), "peak_wset") else None
    r["rss_end_mib"] = proc.memory_info().rss / 2**20
    Path(out_path).write_text(json.dumps(r, indent=1), encoding="utf-8")


def bundle_size_mib(b: Path) -> float:
    tot = sum(p.stat().st_size for p in b.rglob("*") if p.is_file())
    ref = b / "WEIGHTS_REFERENCE.json"
    if ref.exists():
        tot += json.loads(ref.read_text(encoding="utf-8"))["bytes"]
    return tot / 2**20


def stage_latency():
    from .valstage import FROZEN
    d = D.load()
    ds = d["dev_sel"]
    texts = {s: ds[ds.script == s].text.tolist()[:150] for s in C.SCRIPTS}
    fr = json.loads(FROZEN.read_text(encoding="utf-8"))["finalists"]
    names = [n for n, x in fr.items() if x["condition"] in ("T3",) and "s17" not in n]
    rows = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("TEMP")) as td:
        tp = Path(td) / "texts.json"
        tp.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
        for n in names:
            b = C.ROOT / fr[n]["bundle"]
            op = Path(td) / f"{n}.json"
            code = ("import sys; sys.path.insert(0, r'%s'); from toxiscan.model_c.latency import child; child(r'%s', r'%s', r'%s')"
                    % (C.ROOT / "src", b, tp, op))
            env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""}
            res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=1800)
            if res.returncode != 0:
                rows.append({"model": n, "error": res.stderr[-1500:]})
                continue
            r = json.loads(op.read_text(encoding="utf-8"))
            rows.append({"model": n, "arch": fr[n]["arch"], "bundle_mib_incl_weights": bundle_size_mib(b), **r,
                         "additional_rss_on_load_mib": r["rss_after_load_mib"] - r["rss_after_imports_mib"]})
            print(n, {k: round(v, 1) for k, v in r.items() if isinstance(v, float)})
    (C.METRICS / "cpu_efficiency.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    import pandas as pd
    t = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in rows])
    t.to_csv(C.METRICS / "cpu_efficiency.csv", index=False)
    return t.round(2).to_dict("records")
