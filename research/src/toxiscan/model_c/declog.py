"""Append-only decision, deviation and run logs for Model C (JSON lines, timestamped)."""
from __future__ import annotations

import json
import time

from . import cfg as C


def _append(name: str, rec: dict) -> dict:
    C.LOGS.mkdir(parents=True, exist_ok=True)
    rec = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    with open(C.LOGS / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return rec


def decision(id_: str, text: str, **kw) -> dict:
    return _append("decisions.jsonl", {"id": id_, "decision": text, **kw})


def deviation(id_: str, text: str, **kw) -> dict:
    return _append("deviations.jsonl", {"id": id_, "deviation": text, **kw})


def run_event(run: str, event: str, **kw) -> dict:
    return _append("neural_runs.jsonl", {"run": run, "event": event, **kw})


def read(name: str) -> list[dict]:
    p = C.LOGS / name
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []
