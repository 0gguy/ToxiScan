"""Coordinated held-out evaluation - orchestrator (complete scoring body).

Sequence:  preflight guards (metadata only) -> exclusive lock -> append-only 'evaluation_started' record -> FIRST content access
-> Model A saved predictions (reused, never rescored) -> Model B (Bangla) and Model C (both scripts) scoring on shared
perturbations -> per-model checksummed prediction files ('model_scored' ledger events) -> clean / robustness / consistency /
long-input coverage metrics -> frozen comparison families (cluster bootstrap + Holm) -> INTERNAL-COMPLETION BOUNDARY
('internal_completed': every required internal output persisted, fsynced, re-read without pickle and checksummed) -> external
re-aggregation (isolated sub-stages) -> internal checksums re-verified -> output checksums -> ONE terminal event.

Failure policy rev2 (configs/failure_policy_rev2.json; supersedes the rev0/rev1 rule "any exception after the start record ->
evaluation_failed" ONLY for the external stage):
  * any exception BEFORE the boundary              -> 'evaluation_failed' (phase=internal), re-raised;
  * recoverable external data-contract failures    -> 'external_failed' (stage, exception, affected datasets, available outputs)
                                                      then terminal 'evaluation_completed_external_incomplete' (NOT success);
  * external stage not configured                  -> 'external_not_run' then 'evaluation_completed_external_incomplete';
  * integrity / security / unexpected exceptions AFTER the boundary (incl. a changed internal output) -> 'evaluation_failed'
    (phase=external, internal_completed=True), re-raised;
  * all external sub-stages complete               -> 'external_completed' then terminal 'evaluation_completed' (the ONLY success).
Partial outputs are always preserved. No automatic restart: every state except not_started (incl. internal_completed and
completed_external_incomplete) and the lock refuse a new launch; an external-only recovery needs a separate owner decision and can
never re-run the held-out evaluation.

New outputs never contain comment text: identifiers are NumPy Unicode arrays, files are written with np.savez (no pickle).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import guards as G
from . import metrics as M
from . import stats as S
from .context import Ctx
from .data import BINARY, LABELS
from .ledger import ExclusiveLock, Ledger

S2 = ("SYN-S2", "TYP-S2", "NAT-S2")


class Refused(RuntimeError):
    pass


class InternalOutputError(RuntimeError):
    """FATAL: a required internal output is missing, unreadable without pickle, or changed after the internal boundary."""


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def score_unique(scorer, texts, cache: dict | None = None) -> dict:
    """Score each distinct text once (per model, across all calls when ``cache`` is given); arrays aligned to ``texts``."""
    texts = [str(t) for t in texts]
    cache = {} if cache is None else cache
    new = [t for t in dict.fromkeys(texts) if t not in cache]
    if new:
        P = scorer.predict(new)
        for i, t in enumerate(new):
            cache[t] = {k: np.asarray(v)[i] for k, v in P.items()}
    if not texts:
        return {"pb": np.zeros(0), "Pm": np.zeros((0, 9)), "db": np.zeros(0, int), "Dm": np.zeros((0, 9), int), "long": np.zeros(0, bool)}
    keys = cache[texts[0]].keys()
    return {k: np.stack([cache[t][k] for t in texts]) for k in keys}


def take(P: dict, idx) -> dict:
    return {k: np.asarray(v)[idx] for k, v in P.items()}


class Store:
    """Pair-aligned predictions keyed (system, script, condition, version) + their row pair ids."""

    def __init__(self):
        self.p, self.ids = {}, {}

    def put(self, key, pair_ids, P):
        self.p[key], self.ids[key] = P, list(pair_ids)

    def save_model(self, out: Path, system: str, members: list[str] | None = None) -> Path:
        """One npz per system. With ``members`` (Model A reuse) every member system is saved, keys prefixed '<member>__'."""
        arrs = {}
        keep = set(members) if members else {system}
        for (s, script, cond, ver), P in self.p.items():
            if s not in keep:
                continue
            tag = (f"{s}__" if members else "") + f"{script}__{cond}__{ver}"
            arrs[f"{tag}__pair_id"] = np.asarray(self.ids[(s, script, cond, ver)], dtype="U")
            for k in ("pb", "Pm", "db", "Dm", "long"):
                if k in P:
                    v = np.asarray(P[k])
                    if v.dtype.hasobject:                       # would be pickled by np.savez: refuse (RD-2 class)
                        raise InternalOutputError(f"{system}: prediction array {tag}__{k} has an object dtype")
                    arrs[f"{tag}__{k}"] = v.astype(np.float32) if k in ("pb", "Pm") else v.astype(np.int8)
        path = out / "predictions" / f"{system}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrs)
        return path


def _conditions(pert: pd.DataFrame):
    return [c for c in pert.condition.unique()]


def _score_model_on_script(store, name, scorer, script, test, pert, clean_text_col, normaliser=None, cache=None):
    """Clean + every perturbation condition (+ N1 versions for S2 conditions) for one model on one script."""
    cache = {} if cache is None else cache

    def su(sc, texts):  # per-model text cache shared across scripts/conditions
        return score_unique(sc, texts, cache)
    ids = test.pair_id.tolist()
    clean = su(scorer, test[clean_text_col].tolist())
    store.put((name, script, "CLEAN", "clean"), ids, clean)
    if normaliser is not None:
        store.put((name, script, "CLEAN", "n1_clean"), ids, su(scorer, normaliser(test[clean_text_col].tolist())))
    for cond in _conditions(pert):
        g = pert[(pert.condition == cond) & (pert.status != "unchanged")]
        if g.empty:
            continue
        pids = g.pair_id.tolist()
        store.put((name, script, cond, "clean"), pids, su(scorer, g.original.tolist()))
        store.put((name, script, cond, "pert"), pids, su(scorer, g.perturbed.tolist()))
        if normaliser is not None and cond in S2:
            store.put((name, script, cond, "n1_clean"), pids, su(scorer, normaliser(g.original.tolist())))
            store.put((name, script, cond, "n1_pert"), pids, su(scorer, normaliser(g.perturbed.tolist())))


def _model_a_into_store(store, A: dict, test, bl):
    """Model A saved probabilities -> decisions with EACH system's own frozen thresholds (Model A's rule: p >= t), for the clean,
    perturbed and normalised (N1 / N2) versions alike. Revision 1: previously B4cal's thresholds were applied to every system."""
    pos = {p: i for i, p in enumerate(test.pair_id)}
    for name, z in A["models"].items():
        t_bin, t_ml = A["per_system_thresholds"][name]

        def P(pb, pm, t_bin=t_bin, t_ml=t_ml):
            pb, pm = np.asarray(pb, float), np.asarray(pm, float)
            return {"pb": pb, "Pm": pm, "db": (pb >= t_bin).astype(int), "Dm": (pm >= t_ml[None, :]).astype(int),
                    "long": np.zeros(len(pb), bool)}

        base, bench = z["base"], z["bench"]
        store.put((name, "banglish", "CLEAN", "clean"), test.pair_id.tolist(), P(base["orig__pb"], base["orig__pm"]))
        for nv, key in (("n1_clean", "orig_N1"), ("n2_clean", "orig_N2")):
            if f"{key}__pb" in base:
                store.put((name, "banglish", "CLEAN", nv), test.pair_id.tolist(), P(base[f"{key}__pb"], base[f"{key}__pm"]))
        for cond in _conditions(bl):
            m = ((bl.condition == cond) & (bl.status != "unchanged")).values
            if not m.any():
                continue
            pids = bl.pair_id[m].tolist()
            j = np.array([pos[p] for p in pids])
            store.put((name, "banglish", cond, "clean"), pids, P(base["orig__pb"][j], base["orig__pm"][j]))
            store.put((name, "banglish", cond, "pert"), pids, P(bench["pert__pb"][m], bench["pert__pm"][m]))
            for nv, bk, pk in (("n1", "orig_N1", "pert_N1"), ("n2", "orig_N2", "pert_N2")):
                if f"{pk}__pb" in bench and cond in S2:
                    store.put((name, "banglish", cond, f"{nv}_clean"), pids, P(base[f"{bk}__pb"][j], base[f"{bk}__pm"][j]))
                    store.put((name, "banglish", cond, f"{nv}_pert"), pids, P(bench[f"{pk}__pb"][m], bench[f"{pk}__pm"][m]))


def _labels_for(test, pids):
    t = test.set_index("pair_id").loc[pids]
    return t[LABELS].values.astype(int), t[BINARY].values.astype(int)


def build_cells(store, test, inv) -> dict:
    """Stats cells for every system (candidates + 'SPEC' = Model A primary on Banglish, Model B primary on Bangla)."""
    a_primary, b_primary = inv["primary"]["model_a"], inv["primary"]["model_b"]
    cells = {}
    for (sys_, script, cond, ver), P in store.p.items():
        if ver not in ("clean", "pert"):
            continue
        key = (sys_, script, cond)
        if key not in cells:
            pids = store.ids[(sys_, script, cond, ver)]
            Y, yb = _labels_for(test, pids)
            cells[key] = {"pairs": pids, "Y": Y, "yb": yb}
        cells[key][ver] = P
    for script, src in (("banglish", a_primary), ("bangla", b_primary)):
        for (sys_, sc, cond), c in list(cells.items()):
            if sys_ == src and sc == script:
                cells[("SPEC", script, cond)] = c
    return cells


def metrics_tables(store, test, inv) -> dict:
    out = {"clean": [], "robustness": [], "consistency": [], "long_input": []}
    systems = sorted({k[0] for k in store.p})
    for sys_ in systems:
        per_script = {}
        for script in ("banglish", "bangla"):
            k = (sys_, script, "CLEAN", "clean")
            if k not in store.p:
                continue
            Y, yb = _labels_for(test, store.ids[k])
            m = M.full(yb, Y, store.p[k])
            per_script[script] = m
            out["clean"].append({"system": sys_, "script": script, **m})
            out["long_input"].append({"system": sys_, "script": script, "n": len(yb), "n_long_truncated_or_windowed":
                                      int(np.asarray(store.p[k]["long"]).sum())})
        if len(per_script) == 2:
            pooled_k = [(sys_, s, "CLEAN", "clean") for s in ("banglish", "bangla")]
            Yp = np.vstack([_labels_for(test, store.ids[k])[0] for k in pooled_k])
            ybp = np.concatenate([_labels_for(test, store.ids[k])[1] for k in pooled_k])
            Pp = {kk: np.concatenate([np.asarray(store.p[k][kk]) for k in pooled_k]) for kk in ("pb", "Pm", "db", "Dm")}
            pm = M.full(ybp, Yp, Pp)
            for key in ("ml_macro_f1", "binary_macro_f1"):
                s = M.script_summary(per_script, key)
                out["clean"].append({"system": sys_, "script": f"SUMMARY_{key}", **{f"{a}": b for a, b in s.items()},
                                     "pooled_separately_labelled": pm[key]})
            bl, bn = store.p[pooled_k[0]], store.p[pooled_k[1]]
            out["consistency"].append({"system": sys_, "condition": "CLEAN",
                                       **M.consistency(bl["db"], bl["Dm"], bn["db"], bn["Dm"], _labels_for(test, store.ids[pooled_k[0]])[1])})
    # long-input sensitivity: common within-limit cohort = pairs that NO scored system truncated / windowed in EITHER script
    long_pairs = set()
    for (sys_, script, cond, ver), P in store.p.items():
        if cond == "CLEAN" and ver == "clean":
            long_pairs |= {p for p, f in zip(store.ids[(sys_, script, cond, ver)], np.asarray(P["long"]).astype(bool)) if f}
    for sys_ in systems:
        for script in ("banglish", "bangla"):
            k = (sys_, script, "CLEAN", "clean")
            if k not in store.p:
                continue
            ids = store.ids[k]
            keep = np.array([p not in long_pairs for p in ids])
            row = next(r for r in out["long_input"] if r["system"] == sys_ and r["script"] == script)
            row.update({"n_common_long_pairs_excluded": int((~keep).sum()), "n_within_limit": int(keep.sum())})
            Y, yb = _labels_for(test, ids)
            full_m = M.full(yb, Y, store.p[k])
            row.update({"ml_macro_f1_full": full_m["ml_macro_f1"], "binary_macro_f1_full": full_m["binary_macro_f1"]})
            if keep.any() and (~keep).any():
                mw = M.full(yb[keep], Y[keep], take(store.p[k], np.where(keep)[0]))
                row.update({"ml_macro_f1_within_limit": mw["ml_macro_f1"], "binary_macro_f1_within_limit": mw["binary_macro_f1"]})
            elif keep.all():
                row.update({"ml_macro_f1_within_limit": full_m["ml_macro_f1"], "binary_macro_f1_within_limit": full_m["binary_macro_f1"]})
    # specialist reference (analytical combination, not a router)
    a_p, b_p = inv["primary"]["model_a"], inv["primary"]["model_b"]
    ka, kb = (a_p, "banglish", "CLEAN", "clean"), (b_p, "bangla", "CLEAN", "clean")
    if ka in store.p and kb in store.p:
        per = {"banglish": next(r for r in out["clean"] if r["system"] == a_p and r["script"] == "banglish"),
               "bangla": next(r for r in out["clean"] if r["system"] == b_p and r["script"] == "bangla")}
        for key in ("ml_macro_f1", "binary_macro_f1"):
            out["clean"].append({"system": "SPEC(A+B)", "script": f"SUMMARY_{key}", **M.script_summary(per, key)})
        out["consistency"].append({"system": "SPEC(A+B)", "condition": "CLEAN",
                                   **M.consistency(store.p[ka]["db"], store.p[ka]["Dm"], store.p[kb]["db"], store.p[kb]["Dm"],
                                                   _labels_for(test, store.ids[ka])[1])})
    # robustness: every (system, script, condition)
    for (sys_, script, cond, ver), P in store.p.items():
        if cond == "CLEAN" or ver != "clean":
            continue
        pids = store.ids[(sys_, script, cond, ver)]
        Y, yb = _labels_for(test, pids)
        g = lambda v: store.p.get((sys_, script, cond, v))  # noqa: E731
        out["robustness"].append({"system": sys_, "script": script, "condition": cond,
                                  **M.robustness_cell(Y, yb, P, g("pert"), g("n1_clean"), g("n1_pert"))})
        if g("n2_pert") is not None:
            r2 = M.robustness_cell(Y, yb, P, g("pert"), g("n2_clean"), g("n2_pert"))
            out["robustness"].append({"system": sys_, "script": script, "condition": cond, "normaliser": "N2",
                                      **{k.replace("N1", "N2"): v for k, v in r2.items()}})
    # consistency under noise: both scripts perturbed by the same condition name (pairs changed in BOTH scripts)
    for sys_ in systems:
        for cond in ("SYN-S2", "TYP-S2"):
            kl, kn = (sys_, "banglish", cond, "pert"), (sys_, "bangla", cond, "pert")
            if kl in store.p and kn in store.p:
                both = sorted(set(store.ids[kl]) & set(store.ids[kn]))
                il = {p: i for i, p in enumerate(store.ids[kl])}
                jn = {p: i for i, p in enumerate(store.ids[kn])}
                a, b = take(store.p[kl], [il[p] for p in both]), take(store.p[kn], [jn[p] for p in both])
                out["consistency"].append({"system": sys_, "condition": f"both_{cond}",
                                           **M.consistency(a["db"], a["Dm"], b["db"], b["Dm"], _labels_for(test, both)[1])})
    return {k: pd.DataFrame(v) for k, v in out.items()}


def required_internal_outputs(inv: dict) -> list[str]:
    models = [*inv["score"]["model_b"], *inv["score"]["model_c"]]
    return (["predictions/MODEL_A_saved.npz", *[f"predictions/{m}.npz" for m in models], "test_labels_pair_aligned.npz",
             "model_a_thresholds_used.json", "internal_run.json"]
            + [f"perturbation_{k}_{s}.csv" for k in ("provenance", "coverage") for s in ("banglish", "bangla")]
            + [f"{k}_metrics.csv" for k in ("clean", "robustness", "consistency", "long_input")]
            + [f"comparisons_{k}.csv" for k in ("primary", "secondary", "descriptive")])


def _output_files(ctx: Ctx, out: Path) -> list[Path]:
    skip = {Path(ctx.ledger).resolve(), Path(ctx.lock).resolve(), Path(ctx.auth).resolve()}
    return [p for p in sorted(out.rglob("*")) if p.is_file() and p.resolve() not in skip]


def _fsync(p: Path):
    with open(p, "rb+") as f:
        os.fsync(f.fileno())


def seal_internal(ctx: Ctx, out: Path, L: Ledger, inv: dict) -> dict:
    """Internal-completion boundary: required outputs present, fsynced, every npz member readable WITHOUT pickle, checksums written,
    fsynced, re-read and re-verified, then the 'internal_completed' ledger record (itself fsynced). Any problem -> InternalOutputError."""
    req = required_internal_outputs(inv)
    missing = [r for r in req if not (out / r).is_file()]
    if missing:
        raise InternalOutputError(f"required internal outputs missing: {missing}")
    files = _output_files(ctx, out)
    for p in files:
        _fsync(p)
        if p.suffix == ".npz":
            z = np.load(p, allow_pickle=False)
            if not z.files:
                raise InternalOutputError(f"{p.name}: empty prediction file")
            for k in z.files:
                z[k]                                             # raises for object members (never unpickled)
    sums = {p.relative_to(out).as_posix(): _sha(p) for p in files}
    cp = out / "internal_output_checksums.json"
    cp.write_text(json.dumps(sums, indent=1), encoding="utf-8")
    _fsync(cp)
    if json.loads(cp.read_text(encoding="utf-8")) != sums or {k: _sha(out / k) for k in sums} != sums:
        raise InternalOutputError("internal output checksums did not verify on read-back")
    L.append("internal_completed", n_files=len(sums), required_outputs=req, internal_outputs_sha256=sums,
             internal_output_checksums_sha256=_sha(cp), failure_policy="toxiscan-coordinated-failure-policy-rev2")
    return sums


def verify_internal_unchanged(out: Path, sums: dict):
    changed = [k for k, h in sums.items() if not (out / k).is_file() or _sha(out / k) != h]
    if changed:
        raise InternalOutputError(f"internal outputs changed after the internal-completion boundary: {changed}")


def run(ctx: Ctx, auth: dict, operator: str = "coordinated evaluator") -> dict:
    errs, _ = G.preflight(ctx)
    if errs:
        raise Refused("; ".join(errs))
    L = Ledger(ctx.ledger)
    lock = ExclusiveLock(ctx.lock)
    lock.acquire(auth["run_id"])
    inv = json.loads(ctx.inventory.read_text(encoding="utf-8"))
    plan = json.loads(ctx.comparison_plan.read_text(encoding="utf-8"))
    L.append("evaluation_started", run_id=auth["run_id"], operator=operator, authorisation_sha256=_sha(ctx.auth),
             protocol_sha256=_sha(ctx.protocol), candidate_inventory_sha256=_sha(ctx.inventory),
             evaluator_manifest_sha256=_sha(ctx.manifest), readiness_checkpoint_sha256=_sha(ctx.readiness),
             model_b_frozen_sha256=_sha(ctx.model_b_frozen), model_c_frozen_sha256=_sha(ctx.model_c_frozen),
             split_manifest_sha256=_sha(ctx.split_manifest), model_a_ledger_sha256=_sha(ctx.model_a_ledger),
             failure_policy_sha256=_sha(ctx.failure_policy), external_compat_sha256=_sha(ctx.external_compat))
    ctx.access_log.append(("ledger", "evaluation_started"))
    out = ctx.final_dir
    t0 = time.time()
    # =============================================================== INTERNAL PHASE (any exception -> evaluation_failed)
    try:
        test = ctx.data.test_pairs()
        bl = ctx.data.banglish_perturbations()
        bn = ctx.data.bangla_perturbations()
        A = ctx.data.model_a()
        norms = ctx.normalisers(ctx.data)
        L.append("content_loaded", n_test_pairs=len(test), n_banglish_perturbation_rows=len(bl), n_bangla_perturbation_rows=len(bn))
        store = Store()
        _model_a_into_store(store, A, test, bl)
        p = store.save_model(out, "MODEL_A_saved", members=sorted(A["models"]))
        if not np.load(p, allow_pickle=False).files:
            raise RuntimeError("Model A saved predictions produced an empty file")
        thr_used = {n: {"binary_threshold": t[0], "multilabel_thresholds": dict(zip(LABELS, map(float, t[1])))}
                    for n, t in A["per_system_thresholds"].items()}
        (out / "model_a_thresholds_used.json").write_text(json.dumps(thr_used, indent=1), encoding="utf-8")
        L.append("model_a_reused", models=sorted(A["models"]), file=p.name, sha256=_sha(p), rescored=False,
                 thresholds="per-system frozen thresholds (model_a_thresholds_used.json)")
        timing = {}
        for name in inv["score"]["model_b"]:
            t1 = time.time()
            sc = ctx.scorer_factories[name]()
            _score_model_on_script(store, name, sc, "bangla", test, bn, "text_bangla", norms.get("B_N1"), {})
            p = store.save_model(out, name)
            timing[name] = round(time.time() - t1, 1)
            L.append("model_scored", model=name, scripts=["bangla"], file=p.name, sha256=_sha(p), seconds=timing[name])
            del sc
        for name in inv["score"]["model_c"]:
            t1 = time.time()
            sc = ctx.scorer_factories[name]()
            cache = {}
            _score_model_on_script(store, name, sc, "banglish", test, bl, "text_banglish", norms.get("C_N1"), cache)
            _score_model_on_script(store, name, sc, "bangla", test, bn, "text_bangla", norms.get("C_N1"), cache)
            p = store.save_model(out, name)
            timing[name] = round(time.time() - t1, 1)
            L.append("model_scored", model=name, scripts=["banglish", "bangla"], file=p.name, sha256=_sha(p), seconds=timing[name])
            del sc
        # ---- outputs without text
        lab = out / "test_labels_pair_aligned.npz"
        np.savez(lab, pair_id=np.asarray(test.pair_id, dtype="U"), group_id=np.asarray(test.group_id.astype(str), dtype="U"),
                 source_row=test.source_row.values.astype(int), is_toxic=test[BINARY].values.astype(np.int8),
                 labels=test[LABELS].values.astype(np.int8), label_order=np.asarray(LABELS, dtype="U"))
        for nm, df in (("banglish", bl), ("bangla", bn)):
            keep = [c for c in df.columns if c not in ("original", "perturbed", "edits")]
            df[keep].to_csv(out / f"perturbation_provenance_{nm}.csv", index=False, encoding="utf-8")
            (df.groupby(["condition", "status"]).size().unstack(fill_value=0)).to_csv(out / f"perturbation_coverage_{nm}.csv", encoding="utf-8")
        tabs = metrics_tables(store, test, inv)
        for k, df in tabs.items():
            df.to_csv(out / f"{k}_metrics.csv", index=False, encoding="utf-8")
        # ---- statistics
        cells = build_cells(store, test, inv)
        grp = dict(zip(test.pair_id, test.group_id.astype(str)))
        blk = dict(zip(test.pair_id, (test.source_row.astype(int) // plan["block_rows"]).astype(str)))
        gb = S.ClusterBoot(test.pair_id.tolist(), grp, ctx.n_boot, ctx.seed)
        bb = S.ClusterBoot(test.pair_id.tolist(), blk, ctx.n_boot, ctx.seed)
        fam = {"primary": S.run_family(plan["primary_family"], cells, gb, bb, True),
               "secondary": S.run_family(plan["secondary_family"], cells, gb, bb, True),
               "descriptive": S.run_family(plan["descriptive_comparisons"], cells, gb, bb, False, p_values=False)}
        for k, rows in fam.items():
            pd.DataFrame(rows).to_csv(out / f"comparisons_{k}.csv", index=False, encoding="utf-8")
        L.append("analysis_completed", n_primary=len(fam["primary"]), n_secondary=len(fam["secondary"]))
        res = {"run_id": auth["run_id"], "seconds_internal": round(time.time() - t0, 1), "timing_s": timing, "n_test_pairs": len(test),
               "selected_unchanged": inv["primary"], "precision": "CPU float32"}
        (out / "internal_run.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        internal_sums = seal_internal(ctx, out, L, inv)
    except Exception as e:  # noqa: BLE001 - every failure after the start record is recorded, then re-raised
        L.append("evaluation_failed", phase="internal", internal_completed=False, error=f"{type(e).__name__}: {e}",
                 traceback_tail=traceback.format_exc()[-1500:],
                 partial_outputs=sorted(p.relative_to(out).as_posix() for p in _output_files(ctx, out)))
        raise
    # =============================================================== EXTERNAL PHASE (after the durable internal boundary)
    ext_dir = out / "external"
    try:
        def sink(name, df):                                     # each completed dataset is persisted immediately
            ext_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(ext_dir / f"{name}_results.csv", index=False, encoding="utf-8")

        if ctx.run_external and ctx.external is not None:
            L.append("external_started")
            ex = ctx.external.run(test, ctx.scorer_factories, sink=sink)
            ext_dir.mkdir(parents=True, exist_ok=True)
            ex["results"].to_csv(out / "external_results.csv", index=False, encoding="utf-8")
            if "boc_overlap_rows" in ex:
                ex["boc_overlap_rows"].to_csv(out / "external_boc_heldout_overlap.csv", index=False, encoding="utf-8")
            summary = {k: v for k, v in ex.items() if k not in ("results", "boc_overlap_rows")}
            (out / "external_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
            ext_status, ext_datasets = ex["status"], ex["datasets"]
            if ext_status == "complete":
                L.append("external_completed", n_rows=len(ex["results"]), datasets=ext_datasets)
            else:
                (out / "external_failures.json").write_text(json.dumps(ex["failures"], indent=1, default=str), encoding="utf-8")
                L.append("external_failed", recoverable=True, failures=ex["failures"], datasets=ext_datasets,
                         prerequisites=ex.get("prerequisites"), n_rows_available=len(ex["results"]),
                         available_outputs=sorted(p.relative_to(out).as_posix() for p in _output_files(ctx, out)
                                                  if p.relative_to(out).as_posix() not in internal_sums))
        else:
            ext_status, ext_datasets = "not_run", {}
            L.append("external_not_run", reason="no external access configured in the evaluation context")
        verify_internal_unchanged(out, internal_sums)
        complete = ext_status == "complete"
        res.update({"seconds": round(time.time() - t0, 1), "internal_evaluation": "complete_and_verified",
                    "external_evaluation": ext_status, "external_datasets": ext_datasets,
                    "completion_status": "complete" if complete else "internal_complete_external_incomplete",
                    "failure_policy": "toxiscan-coordinated-failure-policy-rev2"})
        (out / "coordinated_run.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        outputs = {p.relative_to(out).as_posix(): _sha(p) for p in _output_files(ctx, out)}
        (out / "output_checksums.json").write_text(json.dumps(outputs, indent=1), encoding="utf-8")
        for p in _output_files(ctx, out):
            _fsync(p)
        L.append("evaluation_completed" if complete else "evaluation_completed_external_incomplete",
                 outputs_sha256=outputs, internal_outputs_sha256=internal_sums, **res)
        state = "completed" if complete else "completed_external_incomplete"
        return {"state": state, "outputs": outputs, "internal_outputs": internal_sums, **res, "tables": tabs, "families": fam}
    except Exception as e:  # noqa: BLE001 - fatal after the boundary (integrity / security / unexpected): recorded, re-raised
        L.append("evaluation_failed", phase="external", internal_completed=True, internal_outputs_sha256=internal_sums,
                 error=f"{type(e).__name__}: {e}", traceback_tail=traceback.format_exc()[-1500:],
                 partial_outputs=sorted(p.relative_to(out).as_posix() for p in _output_files(ctx, out)))
        raise
