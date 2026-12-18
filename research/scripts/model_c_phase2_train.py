r"""Model C Prompt 2 neural runs (hard maximum 2: R9, and R10 only if its frozen trigger holds).

    .venv\Scripts\python.exe scripts\model_c_phase2_train.py R9
    .venv\Scripts\python.exe scripts\model_c_phase2_train.py --smoke R9     (1-epoch code-path check; not saved, not a run)
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from toxiscan.model_c.phase2 import train2 as T  # noqa: E402

if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    for rid in [a for a in sys.argv[1:] if not a.startswith("--")]:
        res = T.run(rid, smoke=smoke)
        print(json.dumps({k: res[k] for k in ("status", "best_epoch", "epochs_run", "stopped_early", "train_seconds", "peak_gpu_mib",
                                             "exposure")}, indent=1, default=str))
        if not smoke and rid == "R9":
            print(json.dumps(T.r10_trigger(), indent=1))
