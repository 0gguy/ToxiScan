"""Minimal example. Run from anywhere:  python -I examples/minimal_example.py   (invented, harmless sample sentences)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from toxiscan_handover import ToxiScanService                      # noqa: E402

svc = ToxiScanService(models=("A", "C"))                          # load once; add "B" if staged and licence allows

for model_id, text in [("A", "ajke ekta shundor din"), ("C", "আজকের দিনটি সুন্দর"), ("C", "")]:
    r = svc.predict(text, model_id)
    if r["scored"]:
        flagged = [c for c in r["category_order"] if r["categories"][c]["decision"]]
        print(model_id, r["status"], "toxic=", r["binary"]["is_toxic"], "categories=", flagged,
              "human_review=", r["human_review"]["recommended"])
    else:
        print(model_id, "NOT SCORED:", r["status"], "(this is not a 'non-toxic' result)")

print(json.dumps(svc.predict("tumi kemon acho", "C"))[:120], "...")     # already JSON-serialisable
