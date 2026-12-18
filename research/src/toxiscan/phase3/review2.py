"""Phase 2 review corrections A, B and E (read-only with respect to Phase 1/2 artifacts)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import config
from ..phase2 import data as d2
from ..phase2 import p2config as P2C
from ..splitting import group_iterative_stratification
from . import p3config as C


# ------------------------------------------------------------------------------------------
# A. Group distribution (manifest metadata only: partition, group_id, group_size)
# ------------------------------------------------------------------------------------------
def group_distribution() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    m = pd.read_csv(config.SPLITS_DIR / "split_manifest.csv", encoding="utf-8-sig", keep_default_na=False,
                    usecols=["pair_id", "partition", "group_id", "group_size"])
    m = m[m.partition != "excluded"]
    g = m.groupby("group_id").agg(partition=("partition", "first"), size=("pair_id", "size"),
                                  n_parts=("partition", "nunique"))
    assert (g["size"].values == m.groupby("group_id").group_size.first().loc[g.index].values).all()
    dist = (g.groupby(["partition", "size"]).size().rename("n_groups").reset_index())
    dist["n_pairs"] = dist["size"] * dist["n_groups"]
    summ = g.groupby("partition").agg(n_groups=("size", "size"), singleton_groups=("size", lambda s: int((s == 1).sum())),
                                      multi_member_groups=("size", lambda s: int((s > 1).sum())),
                                      pairs_in_multi_member=("size", lambda s: int(s[s > 1].sum())),
                                      largest_group=("size", "max")).reset_index()
    summ["n_pairs"] = summ.partition.map(m.partition.value_counts())
    summ["share_pairs_in_multi_member"] = summ.pairs_in_multi_member / summ.n_pairs
    overlap = {"groups_spanning_partitions": int((g.n_parts > 1).sum())}
    return summ, dist, overlap


def allocation_toy(seed: int = 42) -> pd.DataFrame:
    """Synthetic demonstration of the Phase 1 allocator: 1,000 singletons + 20 groups of size 2-5 with random
    labels. Shows where multi-member groups land. Uses NO project data."""
    rng = np.random.default_rng(seed)
    rows, gid = [], 0
    for size in [1] * 1000 + list(rng.integers(2, 6, 20)):
        lab = rng.random(4) < 0.25
        for _ in range(size):
            rows.append({"group_id": f"g{gid}", **{f"L{k}": int(lab[k]) for k in range(4)}, "NT": int(not lab.any())})
        gid += 1
    df = pd.DataFrame(rows)
    out = []
    for s in range(5):
        a = group_iterative_stratification(df, "group_id", [f"L{k}" for k in range(4)] + ["NT"],
                                           {"train": 0.7, "validation": 0.15, "test": 0.15}, seed + s)
        sizes = df.groupby("group_id").size()
        multi = [a[g] for g in sizes.index if sizes[g] > 1]
        out.append({"seed": seed + s, "multi_member_groups": len(multi),
                    **{f"multi_in_{p}": multi.count(p) for p in ("train", "validation", "test")}})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------
# B. Prediction migration verification
# ------------------------------------------------------------------------------------------
def _expected_ids(name: str, d: dict) -> np.ndarray | None:
    if name.startswith("dev_sel"):
        return d["dev_sel"].pair_id.values.astype(str)
    if name.startswith("dev_cal"):
        return d["dev_cal"].pair_id.values.astype(str)
    if name.startswith(("p1_", "classical_oof")):
        return d["train"].pair_id.values.astype(str)
    return None


def verify_npz() -> pd.DataFrame:
    d = d2.load_all()
    rows = []
    for p in sorted(P2C.PREDICTIONS.rglob("*.npz")):
        rec = {"file": p.relative_to(config.ROOT).as_posix()}
        try:
            z = np.load(p, allow_pickle=False)
            arrs = {k: z[k] for k in z.files}
            rec["loads_without_pickle"] = True
        except Exception as e:  # noqa: BLE001
            rec.update(loads_without_pickle=False, error=str(e)); rows.append(rec); continue
        ids = arrs.get("pair_id")
        rec["pair_id_dtype"] = str(ids.dtype) if ids is not None else None
        rec["ids_not_object"] = ids is not None and ids.dtype != object
        exp = _expected_ids(p.name, d)
        rec["ids_match_partition_order"] = bool(exp is not None and len(exp) == len(ids) and (exp == ids).all())
        n = len(ids)
        shapes = {k: list(v.shape) for k, v in arrs.items() if k != "pair_id"}
        rec["shapes"] = json.dumps(shapes)
        ok_shape = True
        for k, v in arrs.items():
            if k == "pair_id":
                continue
            if v.shape[0] != n:
                ok_shape = False
            if k in ("multilabel", "Sm", "ml") and v.ndim == 2 and v.shape[1] != len(C.LABELS):
                ok_shape = False
        rec["shapes_ok"] = ok_shape
        rec["all_finite"] = all(np.isfinite(v).all() for k, v in arrs.items()
                                if k != "pair_id" and np.issubdtype(v.dtype, np.number))
        rows.append(rec)
    return pd.DataFrame(rows)


def recompute_logged_dev_metrics() -> pd.DataFrame:
    """Prior evidence: DEV_SEL metrics logged in run__*.json at training time (before the migration) are
    recomputed from the migrated logits. Equality shows the score arrays were not altered."""
    from ..phase2.train import quick_metrics
    d = d2.load_all()
    rows = []
    for rj, split in [(p, s) for p in sorted(P2C.METRICS.glob("run__*.json")) for s in ("dev_sel", "dev_cal")]:
        yb, Y = d2.Y(d[split])
        run = rj.stem.replace("run__", "")
        r = json.loads(rj.read_text(encoding="utf-8"))
        p = P2C.PREDICTIONS / run / f"{split}_logits.npz"
        if not p.exists() or f"{split}_final" not in r:
            continue
        z = np.load(p, allow_pickle=False)
        q = quick_metrics(yb, Y, z["binary"], z["multilabel"])
        logged = r[f"{split}_final"]
        rows.append({"run": run, "split": split,
                     "logged_ml_f1_bestglobal": logged["ml_macro_f1_bestglobal"],
                     "recomputed_ml_f1_bestglobal": q["ml_macro_f1_bestglobal"],
                     "logged_binary_macro_f1": logged.get("binary_macro_f1"),
                     "recomputed_binary_macro_f1": q.get("binary_macro_f1"),
                     "abs_diff_max": max(abs(logged["ml_macro_f1_bestglobal"] - q["ml_macro_f1_bestglobal"]),
                                         abs((logged.get("binary_macro_f1") or 0) - (q.get("binary_macro_f1") or 0)))})
    return pd.DataFrame(rows)
