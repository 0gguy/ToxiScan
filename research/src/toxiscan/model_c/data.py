"""Model C development data: long format (one row per text instance), built from TRAIN and VALIDATION pairs only.

Loading re-uses Model B's streaming loader (``model_b.data.load_all``): the cleaned paired CSV is read record
by record and every record whose partition is ``test`` is discarded the moment its partition field is read
(only the number of discarded records is counted). The inner FIT / DEV_SEL / DEV_CAL roles and the
five group-aware CV folds are Model A's (recomputed with Model A's own read-only functions and verified against
Model A's saved pair IDs). Nothing is regenerated.

Each retained source pair contributes two text instances (script = banglish / bangla) that inherit the SAME
label vector, partition, inner role, CV fold and leakage group. 14,184 training instances therefore represent
only 7,092 independent labelled comments.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .. import baselines as bsA
from ..model_b import data as DB
from . import cfg as C

META = ["pair_id", "group_id", "group_size", "source_row", "excel_row", "partition", "flag_alignment_suspect",
        "flag_banglish_has_bengali_chars", "flag_bangla_has_latin_chars"]


def to_long(pairs: pd.DataFrame) -> pd.DataFrame:
    """Two rows per pair, Banglish first then Bangla, pair order preserved."""
    extra = [c for c in ("role", "fold") if c in pairs.columns]
    keep = META + extra + [C.BINARY, *C.LABELS]
    parts = []
    for s in C.SCRIPTS:
        d = pairs[keep].copy()
        d.insert(1, "instance_id", pairs["pair_id"].astype(str) + "__" + C.SHORT[s])
        d.insert(2, "script", s)
        d.insert(3, "text", pairs[C.SOURCE_COL[s]].astype(str).values)
        d["_pos"] = np.arange(len(pairs)) * 2 + (0 if s == "banglish" else 1)
        parts.append(d)
    out = pd.concat(parts, ignore_index=True).sort_values("_pos").drop(columns="_pos").reset_index(drop=True)
    return out


def load() -> dict:
    """Pair-level and long-format development frames. Test rows never exist in this process."""
    d = DB.load_all()
    train = d["train"].copy()
    train["fold"] = bsA.cv_folds(train)                # Model A's group-aware 5 folds (folds 0-3 = FIT)
    val = d["val"].copy()
    val["role"], val["fold"] = "validation", -1
    for df in (train, val):
        DB.assert_no_test(df)
    out = {"pairs_train": train, "pairs_val": val, "info": d["info"], "_mb": d}
    out["train"] = to_long(train)
    out["val"] = to_long(val)
    for r in ("fit", "dev_sel", "dev_cal"):
        out[r] = out["train"][out["train"].role == r].reset_index(drop=True)
        out[f"pairs_{r}"] = train[train.role == r].reset_index(drop=True)
    return out


def ids_hash(ids) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def verify(d: dict) -> dict:
    """Every combined-data invariant required by the protocol (returns a JSON-safe report)."""
    tr, va = d["train"], d["val"]
    rep = {"pairs": {"train": len(d["pairs_train"]), "validation": len(d["pairs_val"]),
                     "test_records_discarded_unread": d["info"]["n_test_records_discarded_unread"]},
           "instances": {"train": len(tr), "validation": len(va)}}
    for r in ("fit", "dev_sel", "dev_cal"):
        rep["pairs"][r] = int(d[f"pairs_{r}"].shape[0])
        rep["instances"][r] = int(d[r].shape[0])
    rep["test_instances_constructed"] = 0
    rep["expected_test_instances_from_manifest_counts_only"] = C.EXPECTED_INSTANCES["test"]
    checks = {}
    checks["pair_counts"] = all(rep["pairs"][k] == v for k, v in {**C.EXPECTED_PAIRS, **C.EXPECTED_INNER_PAIRS}.items()
                                if k != "test")
    checks["instance_counts"] = all(rep["instances"][k] == 2 * rep["pairs"][k] for k in rep["instances"])
    checks["test_discarded_count_matches_manifest"] = rep["pairs"]["test_records_discarded_unread"] == C.EXPECTED_PAIRS["test"]
    both = pd.concat([tr, va], ignore_index=True)
    g = both.groupby("pair_id")
    checks["two_instances_per_pair"] = bool((g.size() == 2).all())
    checks["one_of_each_script_per_pair"] = bool((g.script.nunique() == 2).all())
    checks["identical_labels_across_counterparts"] = bool((g[[C.BINARY, *C.LABELS]].nunique() == 1).all().all())
    for col in ("partition", "role", "fold", "group_id"):
        checks[f"same_{col}_across_counterparts"] = bool((g[col].nunique() == 1).all())
    gt = tr.groupby("group_id")
    checks["leakage_groups_within_one_role"] = bool((gt.role.nunique() == 1).all())
    checks["leakage_groups_within_one_fold"] = bool((gt.fold.nunique() == 1).all())
    checks["groups_disjoint_train_validation"] = not (set(tr.group_id) & set(va.group_id))
    checks["fit_is_folds_0_to_3"] = bool(set(d["fit"].fold) == {0, 1, 2, 3}) and bool(set(d["dev_sel"].fold) == {4} == set(d["dev_cal"].fold))
    checks["instance_ids_unique"] = bool(both.instance_id.is_unique)
    checks["no_test_partition"] = "test" not in set(both.partition)
    yb = both[C.BINARY].values
    checks["binary_is_any_label"] = bool((yb == (both[C.LABELS].values.sum(1) > 0)).all())
    rep["checks"] = checks
    rep["all_ok"] = all(checks.values())
    # label proportions: instance-level vs pair-level (doubling must not change them)
    lp = []
    for name, df, pdf in (("train", tr, d["pairs_train"]), ("validation", va, d["pairs_val"])):
        for col in [C.BINARY, *C.LABELS]:
            lp.append({"partition": name, "label": col, "pair_rate": float(pdf[col].mean()),
                       "instance_rate": float(df[col].mean()), "pair_count": int(pdf[col].sum()),
                       "instance_count": int(df[col].sum())})
    lp = pd.DataFrame(lp)
    rep["max_abs_rate_difference_pair_vs_instance"] = float((lp.pair_rate - lp.instance_rate).abs().max())
    rep["id_hashes"] = {k: ids_hash(d[f"pairs_{k}"].pair_id) for k in ("fit", "dev_sel", "dev_cal")}
    rep["id_hashes"]["validation"] = ids_hash(d["pairs_val"].pair_id)
    return rep, lp


def save_index(d: dict) -> dict:
    """Long-format INDEX (no text) for train + validation, plus hashes. Text is rebuilt deterministically."""
    C.DATA.mkdir(parents=True, exist_ok=True)
    cols = ["instance_id", "pair_id", "script", "partition", "role", "fold", "group_id", "source_row",
            "flag_alignment_suspect", C.BINARY, *C.LABELS]
    out = {}
    for k in ("train", "val"):
        p = C.DATA / f"combined_index_{k}.csv"
        d[k][cols].to_csv(p, index=False, encoding="utf-8")
        out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        out[f"{k}_text_sha256"] = hashlib.sha256("\n".join(d[k].instance_id + "\t" + d[k].text).encode()).hexdigest()
    (C.DATA / "combined_index_hashes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def Y(df: pd.DataFrame):
    return df[C.BINARY].values.astype(np.float32), df[C.LABELS].values.astype(np.float32)


def model_input(df: pd.DataFrame) -> list[str]:
    """The single place where classifier input is taken: the instance text ONLY (one script per row)."""
    return df["text"].astype(str).tolist()
