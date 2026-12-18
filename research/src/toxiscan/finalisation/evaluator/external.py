"""Controlled external-overlap audit and re-aggregation (frozen in external_overlap_plan.json). Runs ONLY inside an authorised
coordinated evaluation, after the internal-completion boundary. External results never influence selection.

Pure functions (synthetic-tested): ``exclusion_mask``, ``common_cohort``, ``binary_metrics``, ``paired_row_boot``.
Project adapter ``ProjectExternal``:
  TB-OLID (Banglish)  - Model A's saved exclusion flags (dev + held-out overlap, internal duplicates) are reused; Model C's SAVED
                        row-level predictions are re-aggregated on exactly Model A's post-exclusion cohort; Model A has only
                        AGGREGATE external results (no row-level predictions), so A vs C is unpaired (limitation recorded).
  BOC (Bangla)        - held-out overlap is computed now (Model B procedure: exact / normalised / char 3-5 TF-IDF cosine >= 0.90
                        against held-out text_bangla); Model B and Model C saved predictions are re-aggregated on the common
                        post-exclusion cohort; paired row bootstrap C3aug - R9c (exploratory).
  Mendeley 58sff5bdxd - exploratory diagnostic only (shared origin with the ToxiScan corpus): Model C candidates are scored NEW on
                        Model A's post-exclusion set; never pooled with independent datasets.
  Karim v2            - excluded: fails Model B's frozen 1% internal-overlap policy (2.2% development overlap alone).

Readiness revision 2 (RD-2, failure policy rev2):
  * saved Model B / Model C external predictions are read from the pinned, pickle-free compat artifacts (extcompat.py); nothing is
    unpickled during the evaluation;
  * each dataset is an isolated sub-stage with explicit prerequisites. ONLY ``ExternalDataContractError`` - raised by the explicit
    validators below / in extcompat.py for a documented data-contract violation - is caught; it is recorded as a failed sub-stage
    (stage, exception, affected datasets) and dependants are recorded as not run. ``ExternalIntegrityError`` and every other
    exception propagate unchanged (fatal). Results of completed datasets are handed to ``sink`` as soon as they exist.
The binary metrics, cohorts, eligibility rules and comparisons are unchanged from revision 1.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .extcompat import ExternalDataContractError, ExternalIntegrityError, load_compat_config, load_model_b_compat, load_model_c_compat
from .metrics import w_bin_f1

__all__ = ["ExternalDataContractError", "ExternalIntegrityError", "ProjectExternal", "binary_metrics", "common_cohort",
           "exclusion_mask", "paired_row_boot"]

MODEL_C_SAVED = ("C3aug", "C4", "R9")
MODEL_B_SAVED = ("R9c", "B2b_aug", "F5c")
DATASETS = ("tb_olid", "mendeley_58sff5bdxd", "boc")
PREREQUISITES = {"tb_olid": ("model_a_external_tables", "model_c_external_predictions"),
                 "mendeley_58sff5bdxd": ("model_a_external_tables",),
                 "boc": ("model_c_external_predictions", "model_b_boc_predictions")}


def exclusion_mask(df: pd.DataFrame, flag_cols: list[str]) -> np.ndarray:
    m = np.zeros(len(df), bool)
    for c in flag_cols:
        m |= df[c].astype(str).str.lower().isin(["true", "1"]).values
    return m


def common_cohort(ids_by_model: dict, excluded: set) -> list:
    """Ext ids scored by EVERY model and not excluded, in the first model's order."""
    first = next(iter(ids_by_model.values()))
    keep = set(first)
    for v in ids_by_model.values():
        keep &= set(v)
    return [i for i in first if i in keep and i not in excluded]


def binary_metrics(y, p, d) -> dict:
    from ...phase2 import calibration as cal
    y, d, p = np.asarray(y, int), np.asarray(d, int), np.asarray(p, float)
    tp, fp, fn, tn = ((y == 1) & (d == 1)).sum(), ((y == 0) & (d == 1)).sum(), ((y == 1) & (d == 0)).sum(), ((y == 0) & (d == 0)).sum()
    return {"n": int(len(y)), "positive_rate": float(y.mean()) if len(y) else None, "binary_macro_f1": w_bin_f1(y, d),
            "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)), "fpr": float(fp / max(fp + tn, 1)),
            "fnr": float(fn / max(fn + tp, 1)), "binary_ece": float(cal.ece(y, p)) if len(y) else None,
            "predicted_toxic_rate": float(d.mean()) if len(d) else None}


def paired_row_boot(y, d_a, d_b, n_boot=2000, seed=42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    v = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        v.append(w_bin_f1(y, d_a, w) - w_bin_f1(y, d_b, w))
    v = np.array(v)
    return {"estimate": w_bin_f1(y, d_a) - w_bin_f1(y, d_b), "ci_low": float(np.quantile(v, .025)),
            "ci_high": float(np.quantile(v, .975)), "n_boot": n_boot}


# ------------------------------------------------------------------------------------------------ explicit contract validators
def require_columns(df: pd.DataFrame, cols, what: str):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ExternalDataContractError(f"{what}: missing columns {miss}")


def require_unique(ids, what: str):
    ids = list(ids)
    if len(set(ids)) != len(ids):
        raise ExternalDataContractError(f"{what}: {len(ids) - len(set(ids))} duplicate ids")


def require_nonempty(cohort, what: str):
    if len(cohort) == 0:
        raise ExternalDataContractError(f"{what}: the eligible cohort is empty")


def positions(ids, wanted, what: str) -> list[int]:
    pos = {e: i for i, e in enumerate(ids)}
    miss = [e for e in wanted if e not in pos]
    if miss:
        raise ExternalDataContractError(f"{what}: {len(miss)} cohort ids have no row")
    return [pos[e] for e in wanted]


def require_aligned(n: int, what: str, **arrays):
    bad = {k: np.asarray(v).shape for k, v in arrays.items() if np.asarray(v).shape[:1] != (n,)}
    if bad:
        raise ExternalDataContractError(f"{what}: arrays not aligned to {n} rows: {bad}")


def labels_for(table: pd.DataFrame, cohort, col: str, what: str) -> np.ndarray:
    positions(table.index, cohort, what)
    y = table.loc[cohort, col]
    if not y.astype(str).isin(["0", "1"]).all():
        raise ExternalDataContractError(f"{what}: labels are not binary")
    return y.astype(int).values


class ProjectExternal:
    def __init__(self, ctx, loaders: dict | None = None):
        self.ctx = ctx
        self._loaders = loaders           # None -> the real project loaders (Model A / Model B external modules)

    def _plan(self):
        return json.loads(self.ctx.external_plan.read_text(encoding="utf-8"))

    def loaders(self) -> dict:
        if self._loaders is not None:
            return self._loaders
        from ...model_b.phase2 import external as EB
        from ...phase3 import external as EA
        return {"ea_load": EA.load, "boc_load": EB.load_boc, "boc_overlap": EB.overlap}

    def run(self, test: pd.DataFrame, scorers: dict, sink=None) -> dict:
        self.ctx.access_log.append(("content_access", "external datasets + held-out overlap audit"))
        plan, root, L = self._plan(), self.ctx.root, self.loaders()
        sink = sink or (lambda name, df: None)
        out = {"overlap": {}, "skipped": plan["excluded_datasets"], "datasets": {}, "failures": [], "prerequisites": {}}
        rows_all = []
        if self.ctx.external_compat is None:
            raise ExternalIntegrityError("no pinned external compat record in the evaluation context")
        compat = load_compat_config(self.ctx.external_compat)
        pre = {}

        def attempt(stage: str, affected: list[str], fn):
            try:
                return fn(), True
            except ExternalDataContractError as e:          # the ONLY recoverable class; everything else propagates
                out["failures"].append({"stage": stage, "affected_datasets": affected, "recoverable": True,
                                        "exception": f"{type(e).__name__}: {e}"})
                return None, False

        def dependants(p):
            return [d for d in DATASETS if p in PREREQUISITES[d]]

        # ---------------- prerequisites
        def _a_tables():
            ax = pd.read_csv(root / plan["model_a_exclusions"], encoding="utf-8-sig", keep_default_na=False)
            flags = plan["model_a_exclusion_flags"]
            require_columns(ax, ["ext_id", "source", *flags], "Model A exclusion table")
            require_unique(ax.ext_id, "Model A exclusion table")
            ax["excluded_now"] = exclusion_mask(ax, flags)
            a_agg = pd.read_csv(root / plan["model_a_aggregate_results"], encoding="utf-8-sig")
            require_columns(a_agg, ["source", "model", "version", "n", "binary_macro_f1"], "Model A aggregate external results")
            return ax, flags, a_agg
        pre["model_a_external_tables"] = attempt("model_a_external_tables", dependants("model_a_external_tables"), _a_tables)
        rec_c, rec_b = compat["model_c_external_predictions"], compat["model_b_boc_predictions"]
        for key, rec in (("model_c_external_predictions", rec_c), ("model_b_boc_predictions", rec_b)):
            if rec.get("source") != plan[key]:
                raise ExternalIntegrityError(f"external compat record {key} does not refer to the planned source {plan[key]}")
        pre["model_c_external_predictions"] = attempt("model_c_external_predictions", dependants("model_c_external_predictions"),
                                                      lambda: load_model_c_compat(root, rec_c))
        pre["model_b_boc_predictions"] = attempt("model_b_boc_predictions", dependants("model_b_boc_predictions"),
                                                 lambda: load_model_b_compat(root, rec_b))
        out["prerequisites"] = {k: ("completed" if ok else "failed") for k, (_, ok) in pre.items()}

        # ---------------- datasets
        def _tb_olid():
            (ax, flags, a_agg), zc = pre["model_a_external_tables"][0], pre["model_c_external_predictions"][0]
            src, rows = "tb_olid", []
            keep = ax[(ax.source == src) & ~ax.excluded_now]
            require_nonempty(keep, "TB-OLID Model A post-exclusion cohort")
            ov = {"n_total": int((ax.source == src).sum()), "n_excluded": int(((ax.source == src) & ax.excluded_now).sum()),
                  "n_heldout_overlap": int(ax.loc[ax.source == src, [c for c in flags if "test" in c]].astype(str)
                                          .apply(lambda s: s.str.lower().isin(["true", "1"])).any(axis=1).sum())}
            cand = L["ea_load"](src)
            require_columns(cand, ["ext_id", "is_toxic_ext"], "TB-OLID dataset")
            require_unique(cand.ext_id, "TB-OLID dataset")
            cand = cand.set_index("ext_id")
            for m in MODEL_C_SAVED:
                ids = zc[f"{m}__{src}__ext_id"].tolist()
                pos = {e: i for i, e in enumerate(ids)}
                cohort = [e for e in keep.ext_id if e in pos]
                require_nonempty(cohort, f"TB-OLID {m} cohort")
                j = positions(ids, cohort, f"TB-OLID {m} predictions")
                y = labels_for(cand, cohort, "is_toxic_ext", f"TB-OLID {m} labels")
                rows.append({"dataset": src, "model": m, "source": "Model C saved predictions, re-aggregated",
                             "cohort": "Model A post-exclusion cohort", "n_cohort_model_a": int(len(keep)),
                             **binary_metrics(y, zc[f"{m}__{src}__p_toxic"][j], zc[f"{m}__{src}__decision"][j])})
            ar = a_agg[(a_agg.source == src) & (a_agg.model == "B4cal") & (a_agg.version == "raw")]
            if len(ar) != 1:
                raise ExternalDataContractError(f"TB-OLID: expected exactly one Model A B4cal raw aggregate row, found {len(ar)}")
            rows.append({"dataset": src, "model": "B4cal", "source": "Model A saved AGGREGATE (no row-level predictions)",
                         "cohort": "Model A post-exclusion cohort", **{k: ar.iloc[0][k] for k in ("n", "binary_macro_f1")}})
            return {"rows": rows, "overlap": ov}

        def _mendeley():
            ax, flags, a_agg = pre["model_a_external_tables"][0]
            src, rows = plan["exploratory_datasets"]["mendeley_58sff5bdxd"]["source_name"], []
            keep = ax[(ax.source == src) & ~ax.excluded_now]
            require_nonempty(keep, "Mendeley Model A post-exclusion cohort")
            cand = L["ea_load"](src)
            require_columns(cand, ["ext_id", "text", "is_toxic_ext"], "Mendeley dataset")
            require_unique(cand.ext_id, "Mendeley dataset")
            cand = cand.set_index("ext_id")
            positions(cand.index, list(keep.ext_id), "Mendeley dataset rows")
            cand = cand.loc[list(keep.ext_id)]
            y = labels_for(cand, list(cand.index), "is_toxic_ext", "Mendeley labels")
            for m in MODEL_C_SAVED:
                pr = scorers[m]().predict(cand.text.tolist())
                require_aligned(len(cand), f"Mendeley {m} new scores", pb=pr["pb"], db=pr["db"])
                rows.append({"dataset": src, "model": m, "source": "Model C NEW scoring (exploratory, not independent)",
                             "cohort": "Model A post-exclusion cohort", **binary_metrics(y, pr["pb"], pr["db"])})
            ar = a_agg[(a_agg.source == src) & (a_agg.model == "B4cal") & (a_agg.version == "raw")]
            if len(ar) != 1:
                raise ExternalDataContractError(f"Mendeley: expected exactly one Model A B4cal raw aggregate row, found {len(ar)}")
            rows.append({"dataset": src, "model": "B4cal", "source": "Model A saved AGGREGATE", "cohort": "Model A post-exclusion cohort",
                         **{k: ar.iloc[0][k] for k in ("n", "binary_macro_f1")}})
            return {"rows": rows}

        def _boc():
            zc, bj = pre["model_c_external_predictions"][0], pre["model_b_boc_predictions"][0]
            rows = []
            boc = L["boc_load"]()
            require_columns(boc, ["ext_id", "text", "is_toxic"], "BOC dataset")
            require_unique(boc.ext_id, "BOC dataset")
            ov = L["boc_overlap"](boc, test["text_bangla"].astype(str).tolist())
            require_columns(ov, ["ext_id", "any_overlap"], "BOC held-out overlap")
            if len(ov) != len(boc):
                raise ExternalDataContractError("BOC held-out overlap rows do not align with the dataset")
            prev = pd.read_csv(root / plan["model_b_boc_dev_overlap"])
            require_columns(prev, ["ext_id", "any_overlap"], "Model B BOC development overlap")
            prev_flag = prev.any_overlap.astype(str).str.lower().isin(["true", "1"])
            ov_flag = ov.any_overlap.astype(bool)
            excluded = set(prev.ext_id[prev_flag]) | set(ov.ext_id[ov_flag])
            ovs = {"n_total": len(boc), "n_dev_overlap": int(prev_flag.sum()), "n_heldout_overlap": int(ov_flag.sum()),
                   "n_excluded": len(excluded)}
            ids = {m: bj["ext_id"] for m in MODEL_B_SAVED}
            ids.update({m: zc[f"{m}__boc__ext_id"].tolist() for m in MODEL_C_SAVED})
            cohort = common_cohort(ids, excluded)
            require_nonempty(cohort, "BOC common B/C cohort")
            y = labels_for(boc.set_index("ext_id"), cohort, "is_toxic", "BOC labels")
            dec = {}
            for m in MODEL_B_SAVED:
                j = positions(ids[m], cohort, f"BOC {m} predictions")
                pb, db, _ = bj[m]
                dec[m] = np.asarray(db)[j]
                rows.append({"dataset": "boc", "model": m, "source": "Model B saved predictions, re-aggregated", "cohort": "common B/C",
                             **binary_metrics(y, np.asarray(pb)[j], dec[m])})
            for m in MODEL_C_SAVED:
                j = positions(ids[m], cohort, f"BOC {m} predictions")
                dec[m] = zc[f"{m}__boc__decision"][j]
                rows.append({"dataset": "boc", "model": m, "source": "Model C saved predictions, re-aggregated", "cohort": "common B/C",
                             **binary_metrics(y, zc[f"{m}__boc__p_toxic"][j], dec[m])})
            return {"rows": rows, "overlap": ovs, "paired": paired_row_boot(y, dec["C3aug"], dec["R9c"], self.ctx.n_boot, self.ctx.seed),
                    "overlap_rows": ov.drop(columns=[c for c in ov.columns if c == "text"])}

        for name, fn in (("tb_olid", _tb_olid), ("mendeley_58sff5bdxd", _mendeley), ("boc", _boc)):
            failed_pre = [p for p in PREREQUISITES[name] if not pre[p][1]]
            if failed_pre:
                out["datasets"][name] = "not_run_prerequisite_failed"
                out["failures"].append({"stage": name, "affected_datasets": [name], "recoverable": True,
                                        "exception": f"not run: prerequisite(s) failed {failed_pre}"})
                continue
            res, ok = attempt(name, [name], fn)
            if not ok:
                out["datasets"][name] = "failed"
                continue
            out["datasets"][name] = "completed"
            df = pd.DataFrame(res["rows"])
            rows_all += res["rows"]
            if "overlap" in res:
                out["overlap"][name] = res["overlap"]
            if name == "boc":
                out["boc_paired_C3aug_minus_R9c"] = res["paired"]
                out["boc_overlap_rows"] = res["overlap_rows"]
            sink(name, df)
        out["results"] = pd.DataFrame(rows_all)
        out["status"] = "complete" if not out["failures"] and all(v == "completed" for v in out["datasets"].values()) else "incomplete"
        return out
