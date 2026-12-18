"""Append-only decision / deviation logs (Prompt 2)."""
from __future__ import annotations

from . import cfg as C


def _jl(path, rec):
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def decision(rec):
    import time
    rec = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    _jl(C.LOGS / "decisions.jsonl", rec)
    print("DECISION", rec.get("id"), rec.get("decision"))
    return rec


def deviation(rec):
    import time
    rec = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    _jl(C.LOGS / "deviations.jsonl", rec)
    return rec
