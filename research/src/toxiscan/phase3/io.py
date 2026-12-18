"""Safe prediction serialisation for Phase 3.

Lesson from the Phase 2 review: under pandas 3, ``Series.values.astype(str)`` can still return an
*object* array, which ``np.savez`` stores as a pickle. ``ids_array`` always returns a fixed-width
unicode array, and ``save_scores`` refuses to write any object array. ``load_scores`` never enables
pickle and checks alignment against the expected pair IDs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def ids_array(ids) -> np.ndarray:
    a = np.array([str(x) for x in ids], dtype=np.str_)
    assert a.dtype.kind == "U"
    return a


def save_scores(path: Path, pair_id, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {"pair_id": ids_array(pair_id)}
    n = len(out["pair_id"])
    for k, v in arrays.items():
        v = np.asarray(v)
        if v.dtype == object:
            raise TypeError(f"refusing to save object array '{k}'")
        if v.shape[0] != n:
            raise ValueError(f"'{k}' has {v.shape[0]} rows, expected {n}")
        if np.issubdtype(v.dtype, np.floating) and not np.isfinite(v).all():
            raise ValueError(f"'{k}' contains non-finite values")
        out[k] = v
    np.savez(path, **out)


def load_scores(path: Path, expected_ids=None, keys=None) -> dict:
    z = np.load(Path(path), allow_pickle=False)          # never unpickle
    out = {k: z[k] for k in (keys or z.files)}
    if expected_ids is not None:
        ids = out.get("pair_id", z["pair_id"])
        exp = ids_array(expected_ids)
        if len(ids) != len(exp) or not (ids == exp).all():
            raise ValueError(f"{path}: pair_id order does not match the expected partition order")
    return out
