"""Model B read-only integrity audit (start / end of Prompt 1).

    .venv\\Scripts\\python.exe scripts\\model_b_audit.py start
    .venv\\Scripts\\python.exe scripts\\model_b_audit.py end
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.model_b import integrity  # noqa: E402

if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "start"
    rep = integrity.run(stage)
    short = {k: rep[k] for k in ("n_protected_files", "originals", "dev_loader", "model_a_export", "model_a_test_ledger", "seconds")}
    short["split_all_ok"] = rep["split"]["all_ok"]
    short["inner_all_ok"] = rep["inner_split"]["all_ok"]
    short["frozen"] = {k: len(v["mismatches"]) for k, v in rep["model_a_frozen"].items()}
    if "comparison_with_start" in rep:
        c = rep["comparison_with_start"]
        short["comparison"] = {k: (v if isinstance(v, int) else len(v)) for k, v in c.items()}
    print(json.dumps(short, indent=1, default=str))
