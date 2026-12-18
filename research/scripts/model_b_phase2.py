r"""Model B Prompt 2 stage runner.  .venv\Scripts\python.exe scripts\model_b_phase2.py <stage> [args]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.model_b.phase2 import stages  # noqa: E402

if __name__ == "__main__":
    st = sys.argv[1]
    out = getattr(stages, "stage_" + st.replace("-", "_"))(*sys.argv[2:])
    if out is not None:
        print(json.dumps(out, indent=1, default=str, ensure_ascii=False))
