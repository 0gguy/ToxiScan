"""Model B neural runs (CUDA only). Every run, including failures, is appended to logs/neural_runs.jsonl.

    .venv\\Scripts\\python.exe scripts\\model_b_train.py charcnn:none:42 xlmr:none:42 banglabert:none:42
    spec = arch:pos_weight:seed[:prep[:emoji[:lr]]]    (defaults: P1 for charcnn/xlmr, P2 for banglabert; E0)
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.model_b import data as D, mb_config as C  # noqa: E402
from toxiscan.model_b import training as T  # noqa: E402
from toxiscan.model_b.pipeline import log  # noqa: E402

MAXLEN = json.loads((C.TOKENIZATION / "tokenization_summary.json").read_text(encoding="utf-8"))


def parse(spec: str) -> T.RunConfig:
    p = spec.split(":")
    arch, pw, seed = p[0], p[1], int(p[2])
    prep = p[3] if len(p) > 3 else ("P2" if arch == "banglabert" else "P1")
    emoji = p[4] if len(p) > 4 else "E0"
    lr = float(p[5]) if len(p) > 5 else None
    if arch == "charcnn":
        return T.charcnn_cfg(pw, seed, prep, emoji, max_len=MAXLEN["charcnn_max_len"])
    return T.transformer_cfg(arch, pw, seed, prep, emoji, max_len=MAXLEN["selected_max_len"][arch],
                             **({"lr": lr} if lr else {}))


def main(specs):
    d = D.load_all()
    for spec in specs:
        cfg = parse(spec)
        if (C.METRICS / f"run__{cfg.name}.json").exists():
            log(f"skip {cfg.name}: already completed"); continue
        log(f"=== neural run {cfg.name}")
        t0 = time.time()
        try:
            r = T.train_run(cfg, d, log)
            rec = {"run": cfg.name, "status": "completed", "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                   "train_seconds": r["train_seconds"], "peak_gpu_mib": r["peak_gpu_mib"],
                   "dev_sel_ml_macro_f1_bestglobal": r["dev_sel_final"]["ml_macro_f1_bestglobal"],
                   "dev_sel_ml_macro_ap": r["dev_sel_final"]["ml_macro_ap"],
                   "dev_sel_binary_macro_f1": r["dev_sel_final"]["binary_macro_f1"]}
        except Exception as e:  # never silently skip a failed run
            rec = {"run": cfg.name, "status": "failed", "error": repr(e), "traceback": traceback.format_exc()[-3000:]}
            log(f"FAILED {cfg.name}: {e!r}")
        rec.update({"spec": spec, "wall_seconds": time.time() - t0, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
        with open(C.LOGS / "neural_runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: v for k, v in rec.items() if k != "traceback"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
