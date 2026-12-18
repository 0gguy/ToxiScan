"""Append-only, hash-chained execution ledger and exclusive lock for the coordinated evaluation.

Every record carries ``previous_ledger_sha256`` = SHA-256 of ALL previous ledger bytes (the Model A / Model C convention), so any
edit, deletion or reordering breaks the chain. Nothing here ever deletes or truncates a ledger or a lock.

States (derived from events only; failure policy rev2 - configs/failure_policy_rev2.json):
  not_started                    - no ledger file, or a ledger with no 'evaluation_started' event
  started                        - 'evaluation_started', no 'internal_completed', no terminal event (running, or interrupted /
                                   killed BEFORE the internal-completion boundary)
  internal_completed             - 'internal_completed' recorded, no terminal event (running the external stage, or interrupted /
                                   killed AFTER the internal boundary). NOT a success state.
  completed                      - terminal 'evaluation_completed': internal AND external evaluation complete (the only success)
  completed_external_incomplete  - terminal 'evaluation_completed_external_incomplete': internal evaluation complete and verified;
                                   external evaluation incomplete (recoverable 'external_failed' or external not run). NOT success.
  failed                         - terminal 'evaluation_failed' (internal failure, or a fatal external failure: integrity /
                                   security / unexpected defect)
  inconsistent                   - more than one terminal event, or a terminal / boundary event without 'evaluation_started'
Any state other than not_started makes the evaluator refuse; there is no automatic restart and no held-out re-evaluation.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

TERMINAL = ("evaluation_completed", "evaluation_completed_external_incomplete", "evaluation_failed")
TERMINAL_STATE = {"evaluation_completed": "completed", "evaluation_completed_external_incomplete": "completed_external_incomplete",
                  "evaluation_failed": "failed"}
SUCCESS_STATES = ("completed",)                     # the ONLY state that may be described as a complete, successful evaluation


class LedgerError(RuntimeError):
    pass


class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)

    def raw(self) -> bytes:
        return self.path.read_bytes() if self.path.exists() else b""

    def events(self) -> list[dict]:
        return [json.loads(c) for c in self.raw().split(b"\n") if c.strip()]

    def verify_chain(self) -> bool:
        raw = self.raw()
        chunks = [c + b"\n" for c in raw.split(b"\n") if c.strip()]
        prev = b""
        for i, c in enumerate(chunks):
            if json.loads(c).get("previous_ledger_sha256") != hashlib.sha256(prev).hexdigest():
                return False
            prev = b"".join(chunks[: i + 1])
        return True

    def state(self) -> str:
        ev = [e.get("event") for e in self.events()]
        term = [e for e in ev if e in TERMINAL]
        if len(term) > 1 or ((term or "internal_completed" in ev) and "evaluation_started" not in ev) \
                or ev.count("evaluation_started") > 1 or ev.count("internal_completed") > 1:
            return "inconsistent"
        if term:
            return TERMINAL_STATE[term[0]]
        if "internal_completed" in ev:
            return "internal_completed"
        if "evaluation_started" in ev:
            return "started"
        return "not_started"

    def append(self, event: str, **fields) -> dict:
        if not self.verify_chain():
            raise LedgerError(f"ledger hash chain broken: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"event": event, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **fields,
               "previous_ledger_sha256": hashlib.sha256(self.raw()).hexdigest()}
        line = (json.dumps(rec, ensure_ascii=False, default=str) + "\n").encode("utf-8")
        with open(self.path, "ab") as f:                     # append-only, binary (no CRLF translation)
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        return rec


class ExclusiveLock:
    """O_CREAT | O_EXCL lock file: a second launcher fails atomically. The lock is NEVER removed automatically
    (a completed or failed run keeps it as evidence; the ledger state forbids re-runs anyway)."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def acquire(self, run_id: str) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as e:
            raise LedgerError(f"evaluation lock already exists: {self.path}") from e
        info = {"run_id": run_id, "pid": os.getpid(), "acquired": time.strftime("%Y-%m-%d %H:%M:%S")}
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(info, f)
        return info

    def exists(self) -> bool:
        return self.path.exists()
