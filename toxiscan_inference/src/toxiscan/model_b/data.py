"""Development data for Model B. Held-out TEST rows are never stored.

``load_dev`` streams ``paired_dataset_clean.csv`` record by record with the ``csv`` module and keeps a
record only if its ``partition`` is ``train`` or ``validation``. Test records are discarded the moment
their partition field is read: their text and labels never enter a DataFrame, a variable that outlives
the loop, a log or an output file. Only the NUMBER of discarded test records is counted (integrity check).

The inner split (FIT / DEV_SEL / DEV_CAL) is the one Model A used. It is recomputed with Model A's
own (read-only) function from the identical training rows in identical order, and verified against
the pair IDs saved with Model A's development predictions.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..splitting import manifest_fingerprint
from ..utils import sha256_file
from . import mb_config as C

CLEAN_CSV = config.DATA_DIR / "paired_dataset_clean.csv"
MANIFEST = config.SPLITS_DIR / "split_manifest.csv"
DEV_PARTITIONS = ("train", "validation")

_INT_COLS = ["source_row", "excel_row", "group_size", C.BINARY, *C.LABELS, C.NON_TOXIC]
_BOOL_COLS = ["flag_alignment_suspect", "flag_banglish_has_bengali_chars", "flag_bangla_has_latin_chars"]


def _stream_dev_records(path: Path = CLEAN_CSV) -> tuple[list[dict], int, list[str]]:
    keep, n_test = [], 0
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = list(reader.fieldnames)
        for rec in reader:
            part = rec["partition"]
            if part in DEV_PARTITIONS:
                keep.append(rec)
            elif part == "test":
                n_test += 1          # counted, then dropped: nothing else is read or kept
            else:
                raise ValueError(f"unexpected partition value {part!r}")
    return keep, n_test, cols


def load_dev() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(train, validation, info). Row order = file order (identical to Model A's loader)."""
    recs, n_test, cols = _stream_dev_records()
    df = pd.DataFrame.from_records(recs, columns=cols)
    for c in _INT_COLS:
        df[c] = df[c].astype("int64")
    for c in _BOOL_COLS:
        df[c] = df[c].map({"True": True, "False": False}).astype(bool)
    assert "test" not in set(df["partition"]), "test rows leaked into development data"
    train = df[df.partition == "train"].reset_index(drop=True)
    val = df[df.partition == "validation"].reset_index(drop=True)
    info = {"n_train": len(train), "n_validation": len(val), "n_test_records_discarded_unread": n_test}
    assert len(train) == C.EXPECTED_SIZES["train"] and len(val) == C.EXPECTED_SIZES["validation"]
    return train, val, info


def assert_no_test(*dfs: pd.DataFrame) -> None:
    for d in dfs:
        assert "test" not in set(d["partition"]), "a test row reached Model B development code"


def inner_split(train: pd.DataFrame) -> pd.Series:
    """Model A's FIT / DEV_SEL / DEV_CAL assignment, reproduced with Model A's own function."""
    from ..phase2 import data as d2
    return d2.inner_split(train)


def split_hash(ids) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def load_all() -> dict:
    train, val, info = load_dev()
    role = inner_split(train)
    train = train.assign(role=role.values)
    d = {"train": train, "val": val, "info": info,
         "fit": train[train.role == "fit"].reset_index(drop=True),
         "dev_sel": train[train.role == "dev_sel"].reset_index(drop=True),
         "dev_cal": train[train.role == "dev_cal"].reset_index(drop=True)}
    g = {k: set(d[k]["group_id"]) for k in ("fit", "dev_sel", "dev_cal")}
    assert not (g["fit"] & g["dev_sel"]) and not (g["fit"] & g["dev_cal"]) and not (g["dev_sel"] & g["dev_cal"])
    for k, n in C.EXPECTED_INNER.items():
        assert len(d[k]) == n, (k, len(d[k]))
    return d


def verify_inner_against_model_a(d: dict) -> dict:
    """Compares FIT/DEV_SEL/DEV_CAL pair IDs (and order) with Model A's saved development logits."""
    ref_dir = config.ARTIFACTS / "phase2" / "predictions" / "xlmr_E0_pw-sqrt_s42"
    out = {}
    for split in ("dev_sel", "dev_cal"):
        z = np.load(ref_dir / f"{split}_logits.npz", allow_pickle=False)
        ref = z["pair_id"]
        mine = d[split]["pair_id"].values.astype(str)
        out[split] = {"n_model_a": int(len(ref)), "n_model_b": int(len(mine)),
                      "identical_ids_and_order": bool(len(ref) == len(mine) and (ref == mine).all())}
    train_ids = set(d["train"]["pair_id"])
    out["fit_is_train_minus_dev"] = len(d["fit"]) == len(train_ids) - len(d["dev_sel"]) - len(d["dev_cal"])
    out["all_ok"] = all(v["identical_ids_and_order"] for k, v in out.items() if isinstance(v, dict)) and out["fit_is_train_minus_dev"]
    out.update({f"{k}_id_hash": split_hash(d[k]["pair_id"]) for k in ("fit", "dev_sel", "dev_cal")})
    return out


def verify_split() -> dict:
    """Manifest file hash, pair/group/partition fingerprint, sizes and group disjointness (metadata only)."""
    m = pd.read_csv(MANIFEST, encoding="utf-8-sig", keep_default_na=False,
                    usecols=["pair_id", "partition", "group_id", "group_size"])
    out = {"manifest_sha256": sha256_file(MANIFEST), "fingerprint": manifest_fingerprint(m)}
    out["manifest_ok"] = out["manifest_sha256"] == C.MANIFEST_SHA256
    out["fingerprint_ok"] = out["fingerprint"] == C.SPLIT_FINGERPRINT
    sizes = m.partition.value_counts().to_dict()
    out["partition_sizes"] = {k: int(v) for k, v in sizes.items()}
    out["sizes_ok"] = all(sizes.get(k) == v for k, v in C.EXPECTED_SIZES.items())
    inc = m[m.partition != "excluded"]
    out["n_rows_manifest"] = int(len(m))
    out["n_retained"] = int(len(inc))
    out["groups_spanning_partitions"] = int((inc.groupby("group_id").partition.nunique() > 1).sum())
    out["all_ok"] = bool(out["manifest_ok"] and out["fingerprint_ok"] and out["sizes_ok"]
                         and out["groups_spanning_partitions"] == 0 and len(m) == C.ORIGINAL_ROWS
                         and len(inc) == C.RETAINED_ROWS)
    return out


def Y(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return df[C.BINARY].values.astype(np.float32), df[C.LABELS].values.astype(np.float32)


def model_input(df: pd.DataFrame) -> list[str]:
    """The single place where classifier input is taken from a DataFrame: Bangla text only."""
    return df[C.TEXT].astype(str).tolist()
