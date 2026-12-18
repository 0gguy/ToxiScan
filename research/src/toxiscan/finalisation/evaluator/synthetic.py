"""Synthetic fixtures for the coordinated evaluator (no project data, no held-out content).

``make_fixture(tmp)`` builds a complete miniature project tree: a synthetic paired dataset (train + 'test' partitions with invented
Banglish / Bangla strings), split manifest, Model A saved predictions written with Model A's own ``save_scores`` and perturbations
produced by Model A's real generator, a hash-chained Model A ledger, frozen B/C configs, candidate inventory, comparison and
external plans (the REAL frozen comparison / external specs and relative paths), the failure-policy amendment, evaluator manifest,
readiness checkpoint and a valid owner authorisation.
Revision 2: the external stage is the PRODUCTION ``external.ProjectExternal`` (the rev0/rev1 ``SyntheticExternal`` stand-in, which
bypassed artifact loading and therefore missed RD-2, is removed). The fixture writes external artifacts in the exact production
formats - Model C ``external_predictions.npz`` with OBJECT (pickled) ext-id members produced by the writer's own expression
``Series.values.astype("U")`` under pandas 3, Model B's zlib joblib tuple dict, Model A's exclusion and aggregate tables, Model B's
development-overlap table - and builds the compat artifacts with the real ``extcompat.build_compat``. Only the two raw-file dataset
loaders (``EA.load`` / ``EB.load_boc``, fixed project paths) are injected; Model B's real ``overlap`` runs.
Mock B/C scorers are deterministic keyword models. The REAL orchestrator (run.run), guards, data access (incl. Model B's real
Bangla perturbation generator and SpellDict builder), metrics, statistics and external stage then execute end to end.

``stage_synthetic_e2e`` runs the full synthetic evaluation plus every failure / interruption / refusal scenario; ``stage_dev_preflight``
loads the REAL frozen B/C scorer adapters and checks them against saved VALIDATION predictions on a small engineering sample.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .context import APPROVAL_VALUE, AUTH_SCHEMA, COORDINATED_PROTOCOL_ID, READY, SCOPE, Ctx
from .data import LABELS, ProjectData
from .ledger import Ledger

BL_WORDS = ["tumi", "amar", "kharap", "bhalo", "kotha", "manush", "faltu", "shundor", "keno", "ekta", "onek", "kemon", "tomar"]
BN_WORDS = ["তুমি", "আমার", "খারাপ", "ভালো", "কথা", "মানুষ", "ফালতু", "সুন্দর", "কেন", "একটা", "অনেক", "কেমন", "তোমার"]
TOXIC_BL, TOXIC_BN = {"kharap", "faltu"}, {"খারাপ", "ফালতু"}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _dump(obj, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    return _sha(p)


class MockScorer:
    """Deterministic keyword scorer: toxic words raise p; per-model offset; labels follow simple rules."""

    def __init__(self, name: str, offset: float = 0.0, fail_after: int | None = None, exc: type = RuntimeError):
        self.name, self.offset, self.calls, self.fail_after, self.exc = name, offset, 0, fail_after, exc

    def predict(self, texts):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise self.exc(f"synthetic scorer failure in {self.name}")
        n = len(texts)
        pb, Pm = np.zeros(n), np.zeros((n, 9))
        for i, t in enumerate(texts):
            low = str(t).lower()
            hit = sum(w in low for w in TOXIC_BL | TOXIC_BN)
            h = int(hashlib.sha256((self.name + low).encode()).hexdigest()[:6], 16) / 0xFFFFFF
            pb[i] = min(0.99, max(0.01, 0.15 + 0.6 * (hit > 0) + 0.2 * h + self.offset))
            hj = np.array([int(hashlib.sha256(f"{self.name}|{low}|{j}".encode()).hexdigest()[:6], 16) / 0xFFFFFF for j in range(9)])
            Pm[i] = np.clip(0.05 + 0.4 * (hit > 0) * (np.arange(9) % 3 == 0) + 0.45 * hj + self.offset, 0, 1)
        return {"pb": pb, "Pm": Pm, "db": (pb >= 0.5).astype(int), "Dm": (Pm >= 0.4).astype(int), "long": np.array([len(str(t)) > 45 for t in texts])}


def _texts(rng, words, k):
    return " ".join(rng.choice(words, size=k))


def _make_external(tmp: Path, test: pd.DataFrame, plan: dict, opts: dict) -> dict:
    """External artifacts in the exact PRODUCTION formats at the plan's relative paths; returns the injected dataset loaders."""
    import joblib
    rng = np.random.default_rng(11)
    n_tb, n_me, n_boc = 48, 40, 60

    def ds(prefix, n, words, toxic):
        rows = []
        for i in range(n):
            k = int(rng.integers(3, 8))
            w = [words[j] for j in rng.integers(0, len(words), size=k)]
            y = int(any(x in toxic for x in w))
            rows.append({"ext_id": f"{prefix}:{i}", "source": prefix, "text": " ".join(w), "is_toxic_ext": 1 - y if i % 6 == 0 else y})
        return pd.DataFrame(rows)
    tb, me = ds("tb_olid", n_tb, BL_WORDS, TOXIC_BL), ds("mendeley_58sff5bdxd", n_me, BL_WORDS, TOXIC_BL)
    boc = ds("boc", n_boc, BN_WORDS, TOXIC_BN).rename(columns={"is_toxic_ext": "is_toxic"})
    boc["ext_id"] = [f"boc_{i:05d}" for i in range(n_boc)]
    boc.loc[:4, "text"] = test.text_bangla.iloc[:5].values             # held-out overlap, detected by Model B's REAL overlap()
    boc = boc[["ext_id", "text", "is_toxic"]]
    # Model A exclusion table (string flags, like the saved CSV) + aggregate external results
    flags = plan["model_a_exclusion_flags"]
    ax = pd.concat([tb, me], ignore_index=True)[["ext_id", "source", "is_toxic_ext"]]
    for f in flags:
        ax[f] = False
    ax.loc[(ax.source == "tb_olid") & (ax.index % 10 == 0), "exact_toxiscan_test"] = True
    ax.loc[(ax.source == "tb_olid") & (ax.index == 3), "internal_duplicate_or_empty"] = True
    me_rows = ax.source == "mendeley_58sff5bdxd"
    ax.loc[me_rows & (ax.index % 7 == 0), "near_toxiscan_dev"] = True
    if opts.get("mendeley_all_excluded"):
        ax.loc[me_rows, "near_toxiscan_dev"] = True
    for f in flags:
        ax[f] = ax[f].map({True: "True", False: "False"})
    (tmp / plan["model_a_exclusions"]).parent.mkdir(parents=True, exist_ok=True)
    ax.to_csv(tmp / plan["model_a_exclusions"], index=False, encoding="utf-8-sig")
    agg = pd.DataFrame([{"source": s_, "model": m_, "version": v_, "n": 40, "binary_macro_f1": 0.6}
                        for s_ in ("tb_olid", "mendeley_58sff5bdxd") for m_ in ("B4cal", "XLMR") for v_ in ("raw", "N2")])
    agg.to_csv(tmp / plan["model_a_aggregate_results"], index=False, encoding="utf-8-sig")
    # Model B development overlap table
    dev = pd.DataFrame({"ext_id": boc.ext_id, "exact_overlap": False, "normalised_overlap": False, "max_char_tfidf_cosine": 0.1,
                        "near_duplicate": [i % 9 == 8 for i in range(n_boc)]})
    dev["any_overlap"] = dev.near_duplicate
    (tmp / plan["model_b_boc_dev_overlap"]).parent.mkdir(parents=True, exist_ok=True)
    dev.to_csv(tmp / plan["model_b_boc_dev_overlap"], index=False)
    # Model C external predictions: EXACT writer expression -> pickled object ext-id members (RD-2 format)
    kept = {"tb_olid": tb[[i % 13 != 5 for i in range(n_tb)]].reset_index(drop=True),
            "boc": boc[[i % 11 != 6 for i in range(n_boc)]].reset_index(drop=True)}
    preds = {}
    for k in ("C3", "C4", "C3aug", "R9"):
        for d_, df in kept.items():
            sc = MockScorer("ext_" + k).predict(df.text.tolist())
            preds[(k, d_)] = (df.ext_id.values.astype("U"), sc["pb"].astype(np.float32), sc["db"].astype(np.int8))
    pc = tmp / plan["model_c_external_predictions"]
    pc.parent.mkdir(parents=True, exist_ok=True)
    np.savez(pc, **{f"{k}__{d_}__{f}": v[i] for (k, d_), v in preds.items() for i, f in enumerate(("ext_id", "p_toxic", "decision"))})
    # Model B saved BOC predictions: dict of (pb float64, db int64, Dm int64) tuples + ext_id list, zlib joblib (Model B format)
    bj = {"ext_id": kept["boc"].ext_id.tolist()}
    for m in ("R9c", "B2b_aug", "F5c", "F4c"):
        sc = MockScorer("extB_" + m).predict(kept["boc"].text.tolist())
        bj[m] = (sc["pb"].astype(np.float64), sc["db"].astype(np.int64), sc["Dm"].astype(np.int64))
    pb_ = tmp / plan["model_b_boc_predictions"]
    pb_.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bj, pb_, compress=3)
    from ...model_b.phase2 import external as EB
    tables = {"tb_olid": tb, "mendeley_58sff5bdxd": me}
    return {"ea_load": lambda name: tables[name].copy(), "boc_load": lambda: boc.copy(), "boc_overlap": EB.overlap,
            "_object_members": int(sum(1 for (_k, _d), v in preds.items() if v[0].dtype == object))}


def _pin_compat(tmp: Path, plan: dict, cfgd: Path, compat_mutator=None) -> Path:
    from . import extcompat as X
    rec = X.build_compat(tmp, plan, "artifacts/finalisation/pretest/compat", "synthetic")
    if compat_mutator is not None:                       # deliberately contract-violating (or object-member) compat, re-pinned
        r = rec["model_c_external_predictions"]
        cp = tmp / r["compat"]
        arr = dict(np.load(cp, allow_pickle=False))
        arr = compat_mutator(arr)
        np.savez(cp, **arr)
        r["compat_sha256"] = X.sha256(cp)
        r["members"] = {k: {"values_sha256": X.array_sha256(np.asarray(v))} for k, v in arr.items()}
    p = cfgd / "external_compat_rev2.json"
    _dump(rec, p)
    return p


def make_fixture(tmp: Path, n_train=80, n_test=60, n_boot=40, seed=7, scorer_overrides: dict | None = None,
                 loader_overrides: dict | None = None, compat_mutator=None, ext_options: dict | None = None) -> tuple[Ctx, dict]:
    from ...phase3 import perturb as PA
    from ...phase3.io import save_scores
    from .. import protocol as PR
    from ..failpolicy import POLICY
    from .external import ProjectExternal
    tmp = Path(tmp)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_train + n_test):
        k = int(rng.integers(3, 9))
        idx = rng.integers(0, len(BL_WORDS), size=k)
        bl, bn = " ".join(BL_WORDS[j] for j in idx), " ".join(BN_WORDS[j] for j in idx)
        tox = int(any(BL_WORDS[j] in TOXIC_BL for j in idx))
        lab = [int(tox and (j % 3 == (i % 3))) for j in range(9)]
        if tox and not any(lab):
            lab[0] = 1
        rows.append({"pair_id": f"P{i:04d}", "partition": "train" if i < n_train else "test", "group_id": f"G{i // 2:04d}",
                     "source_row": i * 37, "text_banglish": bl, "text_bangla": bn, "is_toxic": int(any(lab)),
                     **dict(zip(LABELS, lab)), "flag_alignment_suspect": False})
    df = pd.DataFrame(rows)
    (tmp / "artifacts/data").mkdir(parents=True, exist_ok=True)
    df.to_csv(tmp / "artifacts/data/paired_dataset_clean.csv", index=False, encoding="utf-8-sig")
    (tmp / "artifacts/splits").mkdir(parents=True, exist_ok=True)
    df[["pair_id", "partition", "group_id"]].to_csv(tmp / "artifacts/splits/split_manifest.csv", index=False, encoding="utf-8-sig")
    test = df[df.partition == "test"].reset_index(drop=True)
    # ---- Model A: real generator perturbations + saved predictions (save_scores) + thresholds + ledger
    A = tmp / "artifacts/phase3/final_test"
    (A / "predictions").mkdir(parents=True, exist_ok=True)
    clusters = {"kharap": ["kharap", "kharaap"], "bhalo": ["bhalo", "valo"]}
    bench = PA.generate(test, PA.Perturber(clusters)).merge(test[["pair_id", "is_toxic"]], on="pair_id")
    bench.to_csv(A / "test_perturbations.csv", index=False, encoding="utf-8-sig")
    # Revision 1: Model A systems with DELIBERATELY DIFFERENT frozen thresholds, written at the registered real relative paths
    # (classical thresholds.json format; ENS ensemble_config.json format with a "thresholds" key and N2-only saved keys).
    from .data import MODEL_A_THRESHOLD_FILES
    A_THR = {"B4cal": (0.50, [0.40] * 9),
             "B3o": (0.62, [0.28 if j % 2 else 0.55 for j in range(9)]),
             "ENS": (0.38, [0.33 + 0.03 * j for j in range(9)])}
    for name, (tb, tm) in A_THR.items():
        t = {"binary_threshold": tb, "multilabel_thresholds": dict(zip(LABELS, tm))}
        _dump({"thresholds": t, "members": {}} if name == "ENS" else t, tmp / MODEL_A_THRESHOLD_FILES[name])
    for name, off in (("B4cal", 0.0), ("B3o", 0.05), ("ENS", 0.02)):
        ms = MockScorer("A_" + name, off)
        b, p = ms.predict(test.text_banglish.tolist()), ms.predict(bench.perturbed.tolist())
        nk = "N2" if name == "ENS" else "N1"
        save_scores(A / "predictions" / f"{name}__base.npz", test.pair_id, orig__pb=b["pb"].astype(np.float32), orig__pm=b["Pm"].astype(np.float32),
                    **{f"orig_{nk}__pb": b["pb"].astype(np.float32), f"orig_{nk}__pm": b["Pm"].astype(np.float32)})
        save_scores(A / "predictions" / f"{name}__bench.npz", bench.pair_id, pert__pb=p["pb"].astype(np.float32), pert__pm=p["Pm"].astype(np.float32),
                    **{f"pert_{nk}__pb": p["pb"].astype(np.float32), f"pert_{nk}__pm": p["Pm"].astype(np.float32)})
    a_led = Ledger(A / "test_access_ledger.jsonl")
    a_led.append("test_access_started")
    outs = {p.relative_to(tmp).as_posix(): _sha(p) for p in sorted(A.rglob("*")) if p.is_file() and p.name != "test_access_ledger.jsonl"}
    a_led.append("test_access_completed", output_sha256=outs)
    # ---- frozen B / C configs (synthetic stand-ins) and Model B's Bangla dictionary reference (real builder)
    from ...model_b.phase2 import spelldict as S
    tr = df[df.partition == "train"]
    sd = S.build(tr.text_bangla.tolist(), tr.text_banglish.tolist())
    _dump({"mapping": sd.mapping}, tmp / "artifacts/model_b/phase2/dictionaries/full_dictionary.json")
    bfz = _dump({"candidates": {"R9c": {}, "B2b_aug": {}, "F5c": {}}}, tmp / "artifacts/model_b/phase2/configs/frozen_candidates.json")
    cfz = _dump({"candidates": {"C3aug": {}, "C4": {}, "R9": {}}}, tmp / "artifacts/model_c/phase2/configs/frozen_candidates.json")
    cfgd = tmp / "artifacts/finalisation/pretest/configs"
    ext_plan = PR.external_plan()
    loaders = _make_external(tmp, test, ext_plan, ext_options or {})
    n_obj = loaders.pop("_object_members")
    for k, v in (loader_overrides or {}).items():         # "<loader>_wrap": f(base) -> loader ; otherwise a replacement
        if k.endswith("_wrap"):
            loaders[k[:-5]] = v(loaders[k[:-5]])
        else:
            loaders[k] = v
    pinned = {**outs,
              ext_plan["model_c_external_predictions"]: _sha(tmp / ext_plan["model_c_external_predictions"]),
              ext_plan["model_b_boc_predictions"]: _sha(tmp / ext_plan["model_b_boc_predictions"]), "artifacts/phase3/final_test/test_perturbations.csv": _sha(A / "test_perturbations.csv"),
              "artifacts/phase2/models/classical_B4cal/thresholds.json": _sha(tmp / "artifacts/phase2/models/classical_B4cal/thresholds.json"),
              "artifacts/data/paired_dataset_clean.csv": _sha(tmp / "artifacts/data/paired_dataset_clean.csv"),
              "artifacts/model_b/phase2/dictionaries/full_dictionary.json": _sha(tmp / "artifacts/model_b/phase2/dictionaries/full_dictionary.json")}
    inv = {"primary": {"model_a": "B4cal", "model_b": "R9c", "model_c": "C3aug"},
           "score": {"model_b": ["R9c", "B2b_aug", "F5c"], "model_c": ["C3aug", "C4", "R9"]},
           "model_a": {"primary": "B4cal", "thresholds": "artifacts/phase2/models/classical_B4cal/thresholds.json",
                       "saved_predictions": {m: {"base": f"artifacts/phase3/final_test/predictions/{m}__base.npz",
                                                 "bench": f"artifacts/phase3/final_test/predictions/{m}__bench.npz"} for m in A_THR}},
           "perturbations": {"banglish_saved": "artifacts/phase3/final_test/test_perturbations.csv",
                             "bangla_dictionary_reference": "artifacts/model_b/phase2/dictionaries/full_dictionary.json"},
           "data": {"paired_dataset": "artifacts/data/paired_dataset_clean.csv", "n_test_pairs": n_test},
           "model_b_frozen_candidates_sha256": bfz, "model_c_frozen_config_sha256": cfz,
           "model_a_test_ledger_sha256": _sha(A / "test_access_ledger.jsonl"),
           "split_manifest_sha256": _sha(tmp / "artifacts/splits/split_manifest.csv"), "pinned_files": pinned}
    h_inv = _dump(inv, cfgd / "candidate_inventory.json")
    cmp_ = {**PR.comparison_plan(), "n_boot": n_boot}
    h_cmp = _dump(cmp_, cfgd / "comparison_plan.json")
    h_ext = _dump(ext_plan, cfgd / "external_overlap_plan.json")
    h_pol = _dump(POLICY, cfgd / "failure_policy_rev2.json")
    h_cmpt = _sha(_pin_compat(tmp, ext_plan, cfgd, compat_mutator))
    h_pro = _dump({"id": COORDINATED_PROTOCOL_ID, "synthetic": True}, cfgd / "coordinated_evaluation_protocol.json")
    (tmp / "src_evaluator_stub.py").write_text("# stands in for the frozen evaluator sources\n", encoding="utf-8")
    man = {"files": {"src_evaluator_stub.py": _sha(tmp / "src_evaluator_stub.py"),
                     **{MODEL_A_THRESHOLD_FILES[n]: _sha(tmp / MODEL_A_THRESHOLD_FILES[n]) for n in A_THR}},
           "configs": {"protocol": h_pro, "candidate_inventory": h_inv, "comparison_plan": h_cmp, "external_overlap_plan": h_ext,
                       "failure_policy": h_pol, "external_compat": h_cmpt}}
    h_man = _dump(man, cfgd / "evaluator_manifest.json")
    h_rdy = _dump({"status": READY, "evaluator_manifest_sha256": h_man, "split_fingerprint": "synthetic-fp"}, cfgd / "readiness_checkpoint.json")
    final = tmp / "artifacts/finalisation/coordinated_final"
    ctx = Ctx(root=tmp, final_dir=final, auth=final / "AUTHORISATION.json", ledger=final / "coordinated_test_ledger.jsonl",
              lock=final / "coordinated_evaluation.lock", protocol=cfgd / "coordinated_evaluation_protocol.json",
              inventory=cfgd / "candidate_inventory.json", comparison_plan=cfgd / "comparison_plan.json",
              external_plan=cfgd / "external_overlap_plan.json", manifest=cfgd / "evaluator_manifest.json",
              readiness=cfgd / "readiness_checkpoint.json", split_manifest=tmp / "artifacts/splits/split_manifest.csv",
              model_a_ledger=A / "test_access_ledger.jsonl", model_b_frozen=tmp / "artifacts/model_b/phase2/configs/frozen_candidates.json",
              model_c_frozen=tmp / "artifacts/model_c/phase2/configs/frozen_candidates.json",
              model_b_final_dir=tmp / "artifacts/model_b/phase2/final_test", model_c_final_dir=tmp / "artifacts/model_c/phase2/final_test",
              n_boot=n_boot, seed=42, run_external=True, failure_policy=cfgd / "failure_policy_rev2.json",
              external_compat=cfgd / "external_compat_rev2.json")
    offs = {"R9c": 0.03, "B2b_aug": -0.02, "F5c": 0.0, "C3aug": 0.01, "C4": -0.01, "R9": 0.02}
    ov = scorer_overrides or {}
    ctx.scorer_factories = {n: (lambda n=n: ov.get(n) or MockScorer(n, offs[n])) for n in offs}
    ctx.normalisers = lambda data: {"B_N1": lambda ts: [str(t).replace("‍", "") for t in ts],
                                    "C_N1": lambda ts: [str(t).replace("kharaap", "kharap") for t in ts]}
    ctx.data = ProjectData(ctx)
    ctx.external = ProjectExternal(ctx, loaders=loaders)          # the PRODUCTION external stage
    ctx.fixture_info = {"model_c_external_object_members": n_obj}           # RD-2 format reproduced (8 expected)
    auth = {"schema": AUTH_SCHEMA, "owner_approval": APPROVAL_VALUE, "owner_name": "synthetic owner", "approval_date": "2026-12-14",
            "owner_approval_date": "2026-12-14", "scope": SCOPE, "run_id": "COORD-20261214-01", "coordinated_protocol": COORDINATED_PROTOCOL_ID,
            "protocol_sha256": h_pro, "comparison_plan_sha256": h_cmp, "external_overlap_plan_sha256": h_ext,
            "candidate_inventory_sha256": h_inv, "evaluator_manifest_sha256": h_man, "readiness_checkpoint_sha256": h_rdy,
            "model_b_frozen_candidates_sha256": bfz, "model_c_frozen_config_sha256": cfz,
            "split_manifest_sha256": inv["split_manifest_sha256"], "split_fingerprint": "synthetic-fp", "failure_policy_sha256": h_pol}
    return ctx, auth


def model_a_threshold_check(ctx: Ctx) -> dict:
    """Recompute every saved Model A system's decisions from MODEL_A_saved.npz with its OWN threshold file (independent of run.py)
    and count how many decisions the v0 behaviour (B4cal thresholds for all) would have produced differently."""
    from .data import load_model_a_thresholds
    z = np.load(ctx.final_dir / "predictions" / "MODEL_A_saved.npz", allow_pickle=False)
    used = json.loads((ctx.final_dir / "model_a_thresholds_used.json").read_text(encoding="utf-8"))
    tb4, tm4 = load_model_a_thresholds(ctx.root, "B4cal")
    out = {}
    for name in sorted({k.split("__")[0] for k in z.files}):
        tb, tm = load_model_a_thresholds(ctx.root, name)
        tags = sorted({k[len(name) + 2:-len("__pb")] for k in z.files if k.startswith(name + "__") and k.endswith("__pb")})
        ok, diff_v0 = True, 0
        for tag in tags:
            pb, Pm = z[f"{name}__{tag}__pb"].astype(float), z[f"{name}__{tag}__Pm"].astype(float)
            ok &= bool((z[f"{name}__{tag}__db"] == (pb >= tb)).all() and (z[f"{name}__{tag}__Dm"] == (Pm >= tm[None, :])).all())
            diff_v0 += int(((pb >= tb4) != (pb >= tb)).sum() + ((Pm >= tm4[None, :]) != (Pm >= tm[None, :])).sum())
        out[name] = {"n_versions": len(tags), "versions_include_normalised": any(("n1_" in t) or ("n2_" in t) for t in tags),
                     "decisions_equal_own_threshold_rule": ok, "thresholds_recorded_correctly":
                     used[name]["binary_threshold"] == tb and np.allclose(list(used[name]["multilabel_thresholds"].values()), tm),
                     "decisions_that_v0_would_have_differed": diff_v0}
    out["ok"] = all(v["decisions_equal_own_threshold_rule"] and v["thresholds_recorded_correctly"] for v in out.values())
    out["v0_defect_reproduced_by_fixture"] = any(v["decisions_that_v0_would_have_differed"] > 0 for k, v in out.items() if k != "B4cal" and isinstance(v, dict))
    return out


def write_auth(ctx: Ctx, auth: dict):
    _dump(auth, ctx.auth)


# ============================================================================ stages
def verify_run_artifacts(ctx: Ctx) -> dict:
    """Ledger chain, single start, terminal-state accuracy and every recorded checksum re-verified against the files on disk."""
    L = Ledger(ctx.ledger)
    ev = L.events()
    names = [e["event"] for e in ev]
    out = {"state": L.state(), "chain_ok": L.verify_chain(), "events": names, "n_evaluation_started": names.count("evaluation_started"),
           "lock_present": ctx.lock.exists()}
    ic = ctx.final_dir / "internal_output_checksums.json"
    if ic.exists():
        sums = json.loads(ic.read_text(encoding="utf-8"))
        out["internal_checksums_verify"] = all((ctx.final_dir / k).is_file() and _sha(ctx.final_dir / k) == h for k, h in sums.items())
        rec = next(e for e in ev if e["event"] == "internal_completed")
        out["internal_ledger_matches_file"] = rec["internal_outputs_sha256"] == sums
    oc = ctx.final_dir / "output_checksums.json"
    if oc.exists():
        sums = json.loads(oc.read_text(encoding="utf-8"))
        out["output_checksums_verify"] = all(_sha(ctx.final_dir / k) == h for k, h in sums.items())
        term = ev[-1]
        out["terminal_records_output_checksums"] = term.get("outputs_sha256") == sums
    cr = ctx.final_dir / "coordinated_run.json"
    if cr.exists():
        out["completion_status"] = json.loads(cr.read_text(encoding="utf-8"))["completion_status"]
    return out


def refusal_check(ctx: Ctx, auth: dict) -> dict:
    """A second invocation must be refused in every state; the ledger must not gain a second start record."""
    from . import run as RUN
    errs, _ = RUN.G.preflight(ctx)
    try:
        RUN.run(ctx, auth, operator="repeat attempt")
        refused = False
    except RUN.Refused:
        refused = True
    return {"preflight_refuses": bool(errs), "run_refused": refused, "reasons": [e for e in errs if "ledger" in e or "lock" in e or "output" in e][:3],
            "still_one_start": [e["event"] for e in Ledger(ctx.ledger).events()].count("evaluation_started") == 1}


class _Wrap:
    """Wraps the production external stage with a deliberate event BEFORE it runs (tamper / interrupt) - test harness only."""

    def __init__(self, inner, before):
        self.inner, self.before = inner, before

    def run(self, test, scorers, sink=None):
        self.before()
        return self.inner.run(test, scorers, sink=sink)


def _dup_first_id(arr):
    a = dict(arr)
    k = "C3aug__tb_olid__ext_id"
    ids = a[k].copy()
    ids[1] = ids[0]
    a[k] = ids
    return a


def _object_member(arr):
    a = dict(arr)
    a["C3aug__tb_olid__ext_id"] = a["C3aug__tb_olid__ext_id"].astype(object)
    return a


def _dup_tb_wrap(base):
    """Wraps the fixture's TB-OLID loader so its table repeats one ext id (documented contract violation -> recoverable)."""
    def f(name):
        df = base(name)
        if name == "tb_olid":
            df.loc[1, "ext_id"] = df.loc[0, "ext_id"]
        return df
    return f


def run_scenario(name: str, fixture_kwargs: dict | None = None, wrap=None) -> dict:
    """One fresh fixture, one authorised run, then outcome / ledger / checksum verification and the repeat-refusal check."""
    from . import run as RUN
    tmp = Path(tempfile.mkdtemp(prefix=f"coord_{name}_"))
    log = {"scenario": name}
    try:
        ctx, auth = make_fixture(tmp, **(fixture_kwargs or {}))
        log["model_c_external_object_members"] = ctx.fixture_info["model_c_external_object_members"]
        write_auth(ctx, auth)
        errs, a = RUN.G.preflight(ctx)
        log["preflight_errors"] = errs
        if wrap is not None:
            ctx.external = _Wrap(ctx.external, wrap(ctx))
        try:
            res = RUN.run(ctx, a, operator=f"synthetic {name}")
            log["returned_state"] = res["state"]
            log["external_datasets"] = res["external_datasets"]
            log["_res"] = res
        except BaseException as e:   # noqa: BLE001 - harness: record what the evaluator raised (incl. KeyboardInterrupt)
            log["raised"] = f"{type(e).__name__}: {str(e)[:160]}"
        log.update(verify_run_artifacts(ctx))
        L = Ledger(ctx.ledger).events()
        fail = [e for e in L if e["event"] in ("evaluation_failed", "external_failed")]
        log["failure_records"] = [{k: e.get(k) for k in ("event", "phase", "internal_completed", "recoverable", "datasets", "error")}
                                  | ({"failures": [{kk: f[kk] for kk in ("stage", "affected_datasets")} for f in e["failures"]]} if e.get("failures") else {})
                                  for e in fail]
        log["partial_outputs_preserved"] = sorted(p.relative_to(ctx.final_dir).as_posix() for p in ctx.final_dir.rglob("*")
                                                  if p.is_file() and p.name not in ("AUTHORISATION.json",))[:60]
        log["refusal"] = refusal_check(ctx, a)
        log["ctx"] = ctx
    finally:
        log["_tmp"] = tmp
    return log


def _cleanup(log):
    shutil.rmtree(log.pop("_tmp"), ignore_errors=True)
    log.pop("ctx", None)
    log.pop("_res", None)


SCENARIOS = {
    # name: (fixture kwargs, wrapper factory, expected terminal / non-terminal state)
    "complete": ({}, None, "completed"),
    "recoverable_dataset_contract": ({"loader_overrides": {"ea_load_wrap": _dup_tb_wrap}}, None, "completed_external_incomplete"),
    "recoverable_prerequisite_contract": ({"compat_mutator": _dup_first_id}, None, "completed_external_incomplete"),
    "recoverable_empty_cohort": ({"ext_options": {"mendeley_all_excluded": True}}, None, "completed_external_incomplete"),
    "internal_failure": ({"scorer_overrides": {"C4": MockScorer("C4", fail_after=1)}}, None, "failed"),
    "external_integrity_failure": ({}, lambda ctx: (lambda: (ctx.root / "artifacts/finalisation/pretest/compat/model_c_external_predictions_compat.npz")
                                                     .write_bytes(b"tampered")), "failed"),
    "external_security_failure": ({"compat_mutator": _object_member}, None, "failed"),
    "internal_output_changed_after_boundary": ({}, lambda ctx: (lambda: (ctx.final_dir / "clean_metrics.csv").write_text("x", encoding="utf-8")), "failed"),
    "unexpected_external_defect": ({"loader_overrides": {"boc_overlap": lambda boc, texts: (_ for _ in ()).throw(TypeError("synthetic defect"))}},
                                   None, "failed"),
    "interrupted_before_boundary": ({"scorer_overrides": {"R9c": MockScorer("R9c", fail_after=1, exc=KeyboardInterrupt)}}, None, "started"),
    "interrupted_after_boundary": ({}, lambda ctx: (lambda: (_ for _ in ()).throw(KeyboardInterrupt("synthetic interrupt"))), "internal_completed"),
}


def stage_synthetic_e2e() -> dict:
    from .. import cfg as F
    from . import run as RUN
    F.ensure_dirs()
    log = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "scenarios": {}}
    # ---------------- main scenario: refusal without authorisation, full run, independent re-computations
    tmp = Path(tempfile.mkdtemp(prefix="coord_synth_"))
    try:
        ctx, auth = make_fixture(tmp)
        log["model_c_external_object_members_in_fixture"] = ctx.fixture_info["model_c_external_object_members"]
        log["refused_without_auth"] = bool(RUN.G.preflight(ctx)[0])
        write_auth(ctx, auth)
        errs, a = RUN.G.preflight(ctx)
        log["preflight_errors_with_valid_auth"] = errs
        t0 = time.time()
        res = RUN.run(ctx, a, operator="synthetic e2e")
        log["run_seconds"] = round(time.time() - t0, 1)
        log["state_after"] = Ledger(ctx.ledger).state()
        log["returned_state"] = res["state"]
        log["ledger_chain_ok"] = Ledger(ctx.ledger).verify_chain()
        log["ledger_events"] = [e["event"] for e in Ledger(ctx.ledger).events()]
        log["access_order"] = [list(x) for x in ctx.access_log]
        log["n_outputs"] = len(res["outputs"])
        log["outputs"] = sorted(res["outputs"])
        log["artifact_verification"] = verify_run_artifacts(ctx)
        li = res["tables"]["long_input"]
        log["long_input_sensitivity"] = {"n_common_long_pairs_excluded": int(li.n_common_long_pairs_excluded.max()),
                                         "within_limit_columns_present": bool("ml_macro_f1_within_limit" in li.columns
                                                                              and li.ml_macro_f1_within_limit.notna().all())}
        log["primary_family"] = [{k: r[k] for k in ("id", "estimate", "group_ci_low", "group_ci_high", "p_two_sided_boot", "p_holm")}
                                 for r in res["families"]["primary"]]
        from sklearn.metrics import f1_score
        z = np.load(ctx.final_dir / "predictions" / "C3aug.npz", allow_pickle=False)
        lab = np.load(ctx.final_dir / "test_labels_pair_aligned.npz", allow_pickle=False)
        assert list(z["banglish__CLEAN__clean__pair_id"]) == list(lab["pair_id"])
        sk = f1_score(lab["labels"], z["banglish__CLEAN__clean__Dm"], average="macro", zero_division=0)
        tab = res["tables"]["clean"]
        ours = tab[(tab.system == "C3aug") & (tab.script == "banglish")].ml_macro_f1.iloc[0]
        log["independent_sklearn_check"] = {"sklearn": float(sk), "evaluator": float(ours), "equal": bool(abs(sk - ours) < 1e-12)}
        ids = list(lab["pair_id"])
        Yall = dict(zip(ids, lab["labels"]))
        za, zb = np.load(ctx.final_dir / "predictions" / "MODEL_A_saved.npz", allow_pickle=False), np.load(ctx.final_dir / "predictions" / "R9c.npz", allow_pickle=False)

        def f1(zz, tag, sys_prefix=""):
            pid = list(zz[f"{sys_prefix}{tag}__pair_id"])
            return f1_score(np.stack([Yall[q] for q in pid]), zz[f"{sys_prefix}{tag}__Dm"], average="macro", zero_division=0)
        ind = {"P1": f1(z, "banglish__CLEAN__clean") - f1(za, "banglish__CLEAN__clean", "B4cal__"),
               "P2": f1(z, "bangla__CLEAN__clean") - f1(zb, "bangla__CLEAN__clean"),
               "P4": (f1(z, "banglish__SYN-S2__clean") - f1(z, "banglish__SYN-S2__pert"))
               - (f1(za, "banglish__SYN-S2__clean", "B4cal__") - f1(za, "banglish__SYN-S2__pert", "B4cal__"))}
        got = {r["id"]: r["estimate"] for r in res["families"]["primary"]}
        log["independent_primary_check"] = {k: {"sklearn": float(v), "evaluator": float(got[k]), "equal": bool(abs(v - got[k]) < 1e-9)}
                                            for k, v in ind.items()}
        log["model_a_per_system_thresholds"] = model_a_threshold_check(ctx)
        log["independent_external_check"] = external_independent_check(ctx)
        no_text = all("text" not in k.lower() or k.endswith("pair_id") for k in z.files)
        log["prediction_files_contain_no_text_arrays"] = bool(no_text)
        log["repeat_refusal"] = refusal_check(ctx, a)
        log["repeat_refused"] = log["repeat_refusal"]["run_refused"] and log["repeat_refusal"]["preflight_refuses"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # ---------------- failure / interruption / refusal scenarios (each on a fresh fixture)
    for name, (kw, wrap, expect) in SCENARIOS.items():
        sc = run_scenario(name, dict(kw), wrap)
        sc["expected_state"] = expect
        sc["state_as_expected"] = sc.get("state") == expect
        _cleanup(sc)
        log["scenarios"][name] = sc
    log["old_vs_new_external_loading"] = rd2_regression_demo()
    # the deliberate after-boundary tamper must be DETECTED (internal checksums no longer verify); everywhere else they must verify
    sc_ok = all(v["state_as_expected"] and v["chain_ok"] and v["refusal"]["preflight_refuses"] and v["refusal"]["run_refused"]
                and v["refusal"]["still_one_start"] and v.get("output_checksums_verify", True)
                and v.get("internal_checksums_verify", True) == (k != "internal_output_changed_after_boundary")
                for k, v in log["scenarios"].items())
    log["all_scenarios_ok"] = sc_ok
    log["ok"] = bool(log.get("state_after") == "completed" and log.get("repeat_refused") and sc_ok
                     and log["independent_sklearn_check"]["equal"] and log["independent_external_check"]["ok"]
                     and all(v["equal"] for v in log.get("independent_primary_check", {}).values()) and log["refused_without_auth"]
                     and log["model_a_per_system_thresholds"]["ok"] and log["model_a_per_system_thresholds"]["v0_defect_reproduced_by_fixture"]
                     and log["long_input_sensitivity"]["within_limit_columns_present"] and not log["preflight_errors_with_valid_auth"]
                     and log["model_c_external_object_members_in_fixture"] == 8 and log["old_vs_new_external_loading"]["ok"]
                     and log["artifact_verification"]["output_checksums_verify"] and log["artifact_verification"]["internal_checksums_verify"])
    (F.EVIDENCE / f"synthetic_e2e_{F.REVISION}.json").write_text(json.dumps(log, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    return log


def external_independent_check(ctx: Ctx) -> dict:
    """Recompute two external rows independently (sklearn + plain numpy) from the fixture's ORIGINAL artifacts."""
    from sklearn.metrics import f1_score

    from . import extcompat as X
    plan = json.loads(ctx.external_plan.read_text(encoding="utf-8"))
    res = pd.read_csv(ctx.final_dir / "external_results.csv")
    arr, _ = X.decode_model_c_npz(ctx.root / plan["model_c_external_predictions"])          # readiness decoder, test only
    ax = pd.read_csv(ctx.root / plan["model_a_exclusions"], encoding="utf-8-sig", keep_default_na=False)
    excl = ax[plan["model_a_exclusion_flags"]].apply(lambda s_: s_.astype(str).str.lower().isin(["true", "1"])).any(axis=1)
    keep = ax[(ax.source == "tb_olid") & ~excl]
    ids = arr["C3aug__tb_olid__ext_id"].tolist()
    pos = {e: i for i, e in enumerate(ids)}
    coh = [e for e in keep.ext_id if e in pos]
    y = keep.set_index("ext_id").loc[coh, "is_toxic_ext"].astype(int).values
    d = arr["C3aug__tb_olid__decision"][[pos[e] for e in coh]]
    sk = f1_score(y, d, average="macro", zero_division=0)
    row = res[(res.dataset == "tb_olid") & (res.model == "C3aug")].iloc[0]
    summ = json.loads((ctx.final_dir / "external_summary.json").read_text(encoding="utf-8"))
    return {"tb_olid_C3aug": {"sklearn": float(sk), "evaluator": float(row.binary_macro_f1), "n": int(row.n), "n_expected": len(coh)},
            "boc_heldout_overlap_detected": summ["overlap"]["boc"]["n_heldout_overlap"],
            "ok": bool(abs(sk - row.binary_macro_f1) < 1e-12 and int(row.n) == len(coh) and summ["overlap"]["boc"]["n_heldout_overlap"] >= 5)}


def rd2_regression_demo() -> dict:
    """RD-2: the rev1 external stage (history copy) FAILS on the exact Model C object-id format; the rev2 stage completes."""
    import importlib.util
    import sys

    from .. import cfg as F
    out = {}
    hist = F.PRE / "history" / "rev1" / "external.py.rev1"
    tmp = Path(tempfile.mkdtemp(prefix="coord_rd2_"))
    try:
        ctx, _auth = make_fixture(tmp)
        test = pd.read_csv(tmp / "artifacts/data/paired_dataset_clean.csv", encoding="utf-8-sig", keep_default_na=False,
                           dtype={"text_bangla": str})
        test = test[test.partition == "test"]
        # --- rev1 implementation, loaded from the preserved history copy inside the package namespace
        import importlib.machinery
        name = "toxiscan.finalisation.evaluator._external_rev1"
        spec = importlib.util.spec_from_loader(name, importlib.machinery.SourceFileLoader(name, str(hist)))
        old = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = old
        spec.loader.exec_module(old)
        from ...model_b.phase2 import external as EB
        from ...phase3 import external as EA
        saved = (EA.load, EB.load_boc)
        L = ctx.external.loaders()
        EA.load, EB.load_boc = L["ea_load"], L["boc_load"]           # synthetic tables in place of the fixed-path raw files
        try:
            old.ProjectExternal(ctx).run(test, ctx.scorer_factories)
            out["rev1"] = {"completed": True}
        except ValueError as e:
            out["rev1"] = {"completed": False, "error": f"{type(e).__name__}: {e}"}
        finally:
            EA.load, EB.load_boc = saved
            sys.modules.pop(spec.name, None)
        # --- rev2 implementation on the SAME fixture
        new = ctx.external.run(test, ctx.scorer_factories)
        out["rev2"] = {"status": new["status"], "datasets": new["datasets"], "n_rows": int(len(new["results"]))}
        out["fixture_object_members"] = ctx.fixture_info["model_c_external_object_members"]
        out["ok"] = bool(not out["rev1"]["completed"] and "Object arrays cannot be loaded" in out["rev1"].get("error", "")
                         and new["status"] == "complete" and out["fixture_object_members"] == 8)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def stage_dev_preflight(n_pairs: int = 16) -> dict:
    """REAL frozen B/C adapters on a small engineering sample of VALIDATION pairs, compared with their SAVED validation predictions.
    Not an official validation batch; no metric table is produced."""
    import joblib

    from .. import cfg as F
    from ...model_b import mb_config as C1
    from ...model_b.phase2 import devstages as DS
    from ...model_c import data as DC
    from ...model_c.phase2 import val as CV
    from . import scoring as SC
    F.ensure_dirs()
    out = {"n_pairs": n_pairs, "note": "engineering verification only: probabilities compared with saved validation predictions"}
    dB = DS._data()
    valB = dB["val"].reset_index(drop=True)
    pick = valB.pair_id.iloc[:n_pairs].tolist()
    jb = joblib.load(F.B_P2 / "predictions/validation_batch_predictions.joblib")      # trusted Model B artifact
    for n in SC.MODEL_B:
        t0 = time.time()
        sc = SC.BScorer(n)
        P = sc.predict(valB[C1.TEXT].iloc[:n_pairs].tolist())
        pb_saved = np.asarray(jb[(n, "clean")][0])[:n_pairs]
        out[n] = {"max_abs_diff_p_toxic": float(np.max(np.abs(P["pb"] - pb_saved))),
                  "decisions_equal": bool((P["db"] == np.asarray(jb[(n, "clean")][2])[:n_pairs]).all()),
                  "seconds": round(time.time() - t0, 1)}
        del sc
    dC = DC.load()
    valC = dC["val"]
    sub = valC[valC.pair_id.isin(pick)]
    if sub.empty:                               # Model B / Model C pair-id formats differ: fall back to the first pairs
        sub = valC[valC.pair_id.isin(valC.pair_id.drop_duplicates().iloc[:n_pairs])]
    for n in SC.MODEL_C:
        t0 = time.time()
        sc = SC.CScorer(n, F.ROOT)
        P = sc.predict(sub.text.tolist())
        z = CV.clean_preds(n)
        if z is not None:
            pos = {iid: i for i, iid in enumerate(z["instance_id"])}
            saved = np.asarray(z["p_toxic"])[[pos[i] for i in sub.instance_id]]
            dsaved = np.asarray(z["decision_toxic"])[[pos[i] for i in sub.instance_id]]
        else:
            pool = CV.pool_preds(n)
            idx = {t: i for i, t in enumerate(pool["text_id"])}
            j = [idx[CV.tid(t)] for t in sub.text]
            saved, dsaved = np.asarray(pool["p_toxic"])[j], np.asarray(pool["decision_toxic"])[j]
        out[n] = {"n_instances": len(sub), "max_abs_diff_p_toxic": float(np.max(np.abs(P["pb"] - saved))),
                  "decisions_equal": bool((P["db"].astype(int) == np.asarray(dsaved).astype(int)).all()), "seconds": round(time.time() - t0, 1)}
        del sc
    out["ok"] = all(v["decisions_equal"] and v["max_abs_diff_p_toxic"] < 1e-4 for k, v in out.items() if isinstance(v, dict))
    (F.EVIDENCE / "dev_preflight_adapters.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
