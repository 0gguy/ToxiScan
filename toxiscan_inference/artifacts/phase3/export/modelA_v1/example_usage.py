"""Minimal standalone example: no network, no GPU, no Django needed.
    .venv\\Scripts\\python.exe artifacts\\phase3\\export\\modelA_v1\\example_usage.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from toxiscan.phase3.inference import ToxiScanA  # noqa: E402

model = ToxiScanA()
for text in ["apnar kotha ta valo laglo", "", 42]:
    print(json.dumps(model.predict(text), ensure_ascii=False)[:400], "...")
