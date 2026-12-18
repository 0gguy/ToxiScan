"""Model C Prompt 1 stage runner: python scripts/model_c_phase1.py <stage> [<stage> ...]"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from toxiscan.model_c import stages  # noqa: E402

if __name__ == "__main__":
    for st in sys.argv[1:]:
        t0 = time.time()
        out = stages.get(st)()
        print(f"== stage {st} done in {time.time() - t0:.1f}s")
        print(json.dumps(out, indent=1, ensure_ascii=False, default=str)[:6000])
