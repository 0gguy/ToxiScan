"""Small helpers: hashing, JSON saving, logging and timing."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dataframe(df: pd.DataFrame) -> str:
    """Order-sensitive fingerprint of a DataFrame's CSV representation."""
    return hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()


def verify_original_files() -> pd.DataFrame:
    """Re-hash the original notebook and datasets and compare with the audit hashes."""
    rows = []
    for path in config.ORIGINAL_FILES:
        actual = sha256_file(path)
        expected = config.ORIGINAL_SHA256[path.name]
        rows.append({"file": path.name, "expected_sha256": expected,
                     "actual_sha256": actual, "unchanged": actual == expected})
    return pd.DataFrame(rows)


def ensure_dirs() -> None:
    for d in config.ALL_OUTPUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, cls=_NumpyEncoder)


def load_json(path: Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def get_logger(name: str = "toxiscan") -> logging.Logger:
    """Logger that writes to the console and to artifacts/logs/phase1.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(config.LOGS_DIR / "phase1.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


@contextmanager
def timer():
    """Usage: ``with timer() as t: ...``; afterwards ``t["seconds"]`` holds the duration."""
    out = {}
    start = time.perf_counter()
    try:
        yield out
    finally:
        out["seconds"] = time.perf_counter() - start


def artifact_sizes(root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rows.append({"path": str(p.relative_to(config.ROOT)).replace("\\", "/"),
                         "size_kb": round(p.stat().st_size / 1024, 1)})
    return pd.DataFrame(rows)
