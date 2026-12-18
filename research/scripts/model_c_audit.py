"""Model C read-only integrity audit: python scripts/model_c_audit.py start|end"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from toxiscan.model_c import audit  # noqa: E402

if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "start"
    print(json.dumps(audit.short(audit.run(stage)), indent=1, default=str))
