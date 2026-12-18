"""Development data for Phase 2. Only training and validation rows are ever loaded.

The inner split (FIT / DEV_SEL / DEV_CAL) is derived deterministically from the official
training partition and Phase 1's group-aware fold assignment, so it never changes between runs.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .. import baselines as bs
from .. import config
from .. import pipeline as pl
from ..splitting import group_iterative_stratification
from ..utils import sha256_file
from . import p2config as C


def verify_split() -> dict:
    """Checks the shared manifest file hash and the pair/group/partition fingerprint."""
    from ..splitting import manifest_fingerprint
    m = pd.read_csv(config.SPLITS_DIR / "split_manifest.csv", encoding="utf-8-sig", keep_default_na=False)
    out = {"manifest_sha256": sha256_file(config.SPLITS_DIR / "split_manifest.csv"),
           "fingerprint": manifest_fingerprint(m)}
    out["manifest_ok"] = out["manifest_sha256"] == C.MANIFEST_SHA256
    out["fingerprint_ok"] = out["fingerprint"] == C.SPLIT_FINGERPRINT
    return out


def load_dev() -> tuple[pd.DataFrame, pd.DataFrame]:
    train, val = pl.load_development_data()
    assert set(train["partition"]) == {"train"} and set(val["partition"]) == {"validation"}
    return train, val


def inner_split(train: pd.DataFrame) -> pd.Series:
    """Returns 'fit' / 'dev_sel' / 'dev_cal' for every official training row (index-aligned)."""
    folds = bs.cv_folds(train)                       # identical to Phase 1 CV folds
    role = np.where(np.isin(folds, C.FIT_FOLDS), "fit", "dev")
    dev = train[role == "dev"]
    cols = config.TOXIC_LABELS + [config.NON_TOXIC_COL, config.BINARY_TARGET]
    halves = group_iterative_stratification(dev, "group_id", cols, {"dev_sel": 0.5, "dev_cal": 0.5}, C.SEED)
    role = pd.Series(role, index=train.index, dtype=object)
    role[role == "dev"] = train.loc[role == "dev", "group_id"].map(halves).values
    return role


def split_hash(ids) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def Y(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(binary target, nine-label matrix) in the frozen label order."""
    return df[config.BINARY_TARGET].values.astype(np.float32), df[config.TOXIC_LABELS].values.astype(np.float32)


def load_all() -> dict:
    train, val = load_dev()
    role = inner_split(train)
    train = train.assign(role=role.values)
    d = {"train": train, "val": val,
         "fit": train[train.role == "fit"].reset_index(drop=True),
         "dev_sel": train[train.role == "dev_sel"].reset_index(drop=True),
         "dev_cal": train[train.role == "dev_cal"].reset_index(drop=True)}
    # Group disjointness between inner subsets (leakage groups never straddle subsets).
    g = {k: set(d[k]["group_id"]) for k in ("fit", "dev_sel", "dev_cal")}
    assert not (g["fit"] & g["dev_sel"]) and not (g["fit"] & g["dev_cal"]) and not (g["dev_sel"] & g["dev_cal"])
    return d
