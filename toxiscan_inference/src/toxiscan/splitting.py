"""Stage 6: leakage-safe, group-aware, multi-label stratified partitioning.

Algorithm (an adaptation of Sechidis, Tsoumakas & Vlahavas, 2011,
"On the Stratification of Multi-Label Data", to *groups* of pairs):

1. Each group (duplicates / near-duplicates kept together) is treated as one
   indivisible unit with a label-count vector = sum of its members' labels.
2. For each partition we store how many examples of every label it still
   "wants" (ratio x total) and how many pairs it still wants overall.
3. Repeatedly pick the label with the fewest remaining examples (rarest first,
   because rare labels are hardest to spread evenly). Allocate every
   remaining group containing that label to the partition that still wants
   that label the most (ties: partition wanting the most pairs; then a seeded
   random choice). Update the wanted counts.

The result is deterministic for a fixed seed.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from . import config

PARTITIONS = list(config.SPLIT_RATIOS)  # ["train", "validation", "test"]
STRAT_COLUMNS = config.TOXIC_LABELS + [config.NON_TOXIC_COL, config.BINARY_TARGET]


def group_iterative_stratification(df: pd.DataFrame, group_col: str, label_cols: list[str],
                                   ratios: dict[str, float], seed: int) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    folds = list(ratios)
    r = np.array([ratios[f] for f in folds], dtype=float)
    g = df.groupby(group_col, sort=True)
    group_ids = np.array(list(g.groups.keys()))
    counts = g[label_cols].sum().loc[group_ids].to_numpy(dtype=float)   # (G, K)
    sizes = g.size().loc[group_ids].to_numpy(dtype=float)               # (G,)

    want_label = np.outer(r, counts.sum(axis=0))   # (F, K)
    want_size = r * sizes.sum()                    # (F,)
    remaining = np.ones(len(group_ids), dtype=bool)
    assignment: dict[str, str] = {}

    def choose_fold(label_idx: int | None) -> int:
        if label_idx is None:
            score = want_size.copy()
            best = np.flatnonzero(score == score.max())
        else:
            score = want_label[:, label_idx]
            best = np.flatnonzero(score == score.max())
            if len(best) > 1:
                sub = want_size[best]
                best = best[sub == sub.max()]
        return int(best[0]) if len(best) == 1 else int(rng.choice(best))

    def assign(gi: int, fold: int):
        assignment[group_ids[gi]] = folds[fold]
        want_label[fold] -= counts[gi]
        want_size[fold] -= sizes[gi]
        remaining[gi] = False

    while remaining.any():
        label_left = counts[remaining].sum(axis=0)
        if (label_left > 0).any():
            positive = np.flatnonzero(label_left > 0)
            label_idx = int(positive[np.argmin(label_left[positive])])
            batch = np.flatnonzero(remaining & (counts[:, label_idx] > 0))
            # Shuffle (seeded), then place larger groups first for better balance.
            batch = batch[rng.permutation(len(batch))]
            batch = batch[np.argsort(-sizes[batch], kind="stable")]
            for gi in batch:
                assign(gi, choose_fold(label_idx))
        else:  # groups with no positive label in any stratification column
            for gi in np.flatnonzero(remaining):
                assign(gi, choose_fold(None))
    return assignment


def random_group_split(df: pd.DataFrame, group_col: str, ratios: dict[str, float], seed: int) -> dict[str, str]:
    """Reference method: shuffle groups randomly and cut by cumulative pair count (no stratification)."""
    rng = np.random.default_rng(seed)
    sizes = df.groupby(group_col).size()
    order = sizes.index.to_numpy()[rng.permutation(len(sizes))]
    cum = sizes.loc[order].cumsum().to_numpy() / sizes.sum()
    bounds = np.cumsum(list(ratios.values()))
    names = list(ratios)
    return {gid: names[int(np.searchsorted(bounds, c - 1e-12))] for gid, c in zip(order, cum)}


def make_split(retained: pd.DataFrame, seed: int = config.SEED) -> pd.Series:
    assignment = group_iterative_stratification(
        retained, "group_id", STRAT_COLUMNS, config.SPLIT_RATIOS, seed)
    return retained["group_id"].map(assignment)


def build_manifest(all_pairs: pd.DataFrame, retained: pd.DataFrame, partition: pd.Series) -> pd.DataFrame:
    """One row per ORIGINAL pair (10,234), including excluded pairs, so every row is accounted for."""
    keep_cols = ["pair_id", "source_row", "excel_row"]
    m = all_pairs[keep_cols + config.ALL_LABEL_COLS + [config.BINARY_TARGET, "exclusion_reasons",
                                                      "flag_alignment_suspect",
                                                      "flag_banglish_has_bengali_chars",
                                                      "flag_bangla_has_latin_chars"]].copy()
    r = retained[["pair_id", "group_id", "group_size"]].copy()
    r["partition"] = partition.values
    m = m.merge(r, on="pair_id", how="left")
    m["partition"] = m["partition"].fillna("excluded")
    m["group_id"] = m["group_id"].fillna("")
    m["group_size"] = m["group_size"].fillna(0).astype(int)
    cols = ["pair_id", "source_row", "excel_row", "partition", "group_id", "group_size",
            config.BINARY_TARGET] + config.ALL_LABEL_COLS + [
            "exclusion_reasons", "flag_alignment_suspect",
            "flag_banglish_has_bengali_chars", "flag_bangla_has_latin_chars"]
    return m[cols].sort_values("source_row").reset_index(drop=True)


def manifest_fingerprint(manifest: pd.DataFrame) -> str:
    payload = manifest[["pair_id", "group_id", "partition"]].to_csv(index=False).encode()
    return hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------
def distribution_table(df: pd.DataFrame, partition_col: str = "partition") -> pd.DataFrame:
    """Counts and prevalence (%) of every target per partition."""
    rows = []
    overall_n = len(df)
    for col in STRAT_COLUMNS:
        row = {"label": col, "overall_count": int(df[col].sum()),
               "overall_%": 100 * df[col].mean()}
        for part in PARTITIONS:
            sub = df[df[partition_col] == part]
            row[f"{part}_count"] = int(sub[col].sum())
            row[f"{part}_%"] = 100 * sub[col].mean() if len(sub) else np.nan
            row[f"{part}_share_of_label_%"] = 100 * sub[col].sum() / max(df[col].sum(), 1)
        rows.append(row)
    sizes = {"label": "N (pairs)", "overall_count": overall_n, "overall_%": 100.0}
    for part in PARTITIONS:
        n = int((df[partition_col] == part).sum())
        sizes[f"{part}_count"] = n
        sizes[f"{part}_%"] = 100 * n / overall_n
        sizes[f"{part}_share_of_label_%"] = 100 * n / overall_n
    return pd.DataFrame([sizes] + rows)


def stratification_error(df: pd.DataFrame, partition_col: str) -> float:
    """Mean absolute difference (percentage points) between partition and overall prevalence."""
    errs = []
    for col in STRAT_COLUMNS:
        overall = df[col].mean()
        for part in PARTITIONS:
            sub = df[df[partition_col] == part]
            errs.append(abs(sub[col].mean() - overall) * 100)
    return float(np.mean(errs))


def leakage_checks(manifest: pd.DataFrame, pairs: pd.DataFrame, near_dup_edges: pd.DataFrame) -> pd.DataFrame:
    """Explicit leakage tests. Every row must have passed == True."""
    checks = []
    inc = manifest[manifest["partition"] != "excluded"]
    part_of = dict(zip(inc["pair_id"], inc["partition"]))

    checks.append({"check": "Every original pair appears exactly once in the manifest",
                   "passed": manifest["pair_id"].is_unique and len(manifest) == len(pairs),
                   "detail": f"{len(manifest)} rows, {manifest['pair_id'].nunique()} unique pair_ids"})
    excl = manifest[manifest["partition"] == "excluded"]
    checks.append({"check": "Excluded pairs all have a recorded reason",
                   "passed": bool((excl["exclusion_reasons"] != "").all()),
                   "detail": f"{len(excl)} excluded"})
    g = inc.groupby("group_id")["partition"].nunique()
    checks.append({"check": "No group crosses partitions", "passed": bool((g == 1).all()),
                   "detail": f"{int((g > 1).sum())} crossing groups of {len(g)}"})
    merged = pairs[["pair_id", "key_basic_banglish", "key_basic_bangla",
                    "key_strong_banglish", "key_strong_bangla"]].merge(
        inc[["pair_id", "partition"]], on="pair_id")
    for key in ["key_basic_banglish", "key_basic_bangla", "key_strong_banglish", "key_strong_bangla"]:
        sub = merged[merged[key] != ""]
        n = sub.groupby(key)["partition"].nunique()
        checks.append({"check": f"No retained duplicate on {key} crosses partitions",
                       "passed": bool((n <= 1).all()),
                       "detail": f"{int((n > 1).sum())} crossing keys; {int((sub.groupby(key).size() > 1).sum())} duplicated keys"})
    acc = near_dup_edges[near_dup_edges["accepted"]]
    crossing = sum(part_of.get(a) != part_of.get(b) for a, b in zip(acc["pair_a"], acc["pair_b"]))
    checks.append({"check": "No accepted near-duplicate link crosses partitions",
                   "passed": crossing == 0, "detail": f"{crossing} of {len(acc)} links cross"})
    # Labels still aligned with the original rows
    lab_ok = (inc.set_index("pair_id")[config.ALL_LABEL_COLS]
              .eq(pairs.set_index("pair_id").loc[inc["pair_id"], config.ALL_LABEL_COLS]).all().all())
    checks.append({"check": "Manifest labels equal original labels for the same pair_id",
                   "passed": bool(lab_ok), "detail": ""})
    tox_ok = (inc[config.BINARY_TARGET] == (inc[config.TOXIC_LABELS].sum(axis=1) > 0).astype(int)).all()
    nt_ok = (inc[config.BINARY_TARGET] == 1 - inc[config.NON_TOXIC_COL]).all()
    checks.append({"check": "is_toxic == any toxic label == 1 - Non-Toxic for every retained pair",
                   "passed": bool(tox_ok and nt_ok), "detail": ""})
    for part in PARTITIONS:
        sub = inc[inc["partition"] == part]
        minimum = int(sub[config.TOXIC_LABELS].sum().min())
        checks.append({"check": f"Every toxic label has >= 50 positives in {part}",
                       "passed": minimum >= 50, "detail": f"min positives = {minimum}"})
    return pd.DataFrame(checks)
