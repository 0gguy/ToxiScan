"""Model B Prompt 1 headless pipeline.

    .venv\\Scripts\\python.exe scripts\\model_b_phase1.py eda tokenization classical ...

Stages run in the order given. Test rows are never loaded (see model_b.data.load_dev).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.model_b import data as D, mb_config as C, pipeline as PL  # noqa: E402


def main(stages):
    C.ensure_dirs()
    d = D.load_all()
    PL.log(f"loaded development data: {d['info']}")
    for s in stages:
        PL.log(f"=== stage {s}")
        if s == "eda":
            r = PL.stage_eda(d)
        elif s == "tokenization":
            r = PL.stage_tokenization(d)
        else:
            from toxiscan.model_b import stages as ST
            r = getattr(ST, f"stage_{s}")(d)
        if isinstance(r, dict):
            print(json.dumps({k: v for k, v in r.items() if not hasattr(v, "shape")}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main(sys.argv[1:] or ["eda", "tokenization"])
