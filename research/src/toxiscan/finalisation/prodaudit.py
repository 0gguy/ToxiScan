"""Readiness revision 2 - production-stage audit of the coordinated evaluator (preflight -> terminal event).

Writes artifacts/finalisation/pretest/evidence/production_stage_audit_rev2.json:
  * COVERAGE: every production stage, how its REAL logic is exercised (synthetic end-to-end on production-format fixtures,
    development / validation data, metadata only) and what, if anything, remains mocked;
  * dynamic checks that read NO held-out text, label, perturbation or prediction value: .npy HEADERS (dtype / shape) of every
    pinned npz (Model A held-out predictions included - headers only, values never deserialised), external table headers and key
    rows, plan / context bootstrap settings, the real normaliser adapters on a few VALIDATION texts.
"""
from __future__ import annotations

import json
import time
import zipfile

import numpy.lib.format as NF

from . import cfg as F

COVERAGE = [
    # stage, production code, how the real logic is tested, remaining mock / gap
    ("authorisation + integrity guards", "evaluator/guards.py", "synthetic fixtures (pytest: every refusal reason) + real metadata-only "
     "preflight against the owner's rev1 authorisation (must refuse)", "none"),
    ("ledger + exclusive lock", "evaluator/ledger.py", "pytest (chain edit, lock race, every state incl. inconsistent) + 11 end-to-end "
     "scenarios", "a real OS crash / power loss is simulated by KeyboardInterrupt (no terminal record), not by killing the process"),
    ("held-out data loading contracts", "evaluator/data.py", "synthetic end-to-end (real code; test pairs, split manifest, dictionary, "
     "perturbation 'original' checks); real file headers verified in rev1 opening checks", "real held-out values never opened before the run"),
    ("pair ids and ordering", "data.py / run.py / phase3.io.load_scores", "synthetic (pair-id order verified by load_scores) + real npz "
     "headers: every Model A pair_id member is '<U6' (no pickle), base 1,534 / bench 26,078 rows", "none"),
    ("Model A: 8 systems, own thresholds, clean / perturbed / N1 / N2", "run._model_a_into_store, data.load_model_a_thresholds",
     "rev1 regression tests (B4cal, B3o, ENS formats incl. N2-only) + real threshold registry == phase3.analysis.thresholds()", "none"),
    ("Model B / C inference adapters", "evaluator/scoring.py", "real adapters on VALIDATION texts vs saved validation predictions "
     "(dev_preflight_adapters.json, v0; scoring.py unchanged since) ", "synthetic runs use MockScorer (inference is expensive); the "
     "downstream processing of adapter outputs is real"),
    ("normalisers (B_N1, C_N1)", "scoring.real_normalisers", "real adapters on validation texts (this audit)", "synthetic runs use "
     "simple lambdas"),
    ("prediction shapes / category order", "run.Store, scoring.Pred", "LABELS order verified identical across A/B/C (inference_contracts.json) "
     "and asserted by Model C's bundle loader; Store refuses object dtypes (rev2)", "none"),
    ("perturbation generation + caching", "data.bangla_perturbations (Model B generator), saved Banglish set", "synthetic end-to-end with "
     "the REAL generators and SpellDict builder; per-model text cache (score_unique)", "none"),
    ("internal metrics + statistics", "metrics.py, stats.py", "independent sklearn recomputation of clean F1 and P1 / P2 / P4 estimands; "
     "Holm reference; cluster-bootstrap invariants", "none"),
    ("long-input sensitivity", "run.metrics_tables", "synthetic (common within-limit cohort)", "real long flags come from the adapters"),
    ("external prediction loading", "evaluator/extcompat.py", "real compat artifacts loaded by the evaluation-time loaders; synthetic "
     "fixtures in the exact production formats (object-id npz, zlib joblib); RD-2 regression (rev1 fails / rev2 passes)", "none"),
    ("external overlap + cohorts", "evaluator/external.py", "PRODUCTION ProjectExternal on synthetic fixtures with Model B's REAL "
     "overlap(); contract failures (missing / duplicate ids, missing columns, empty cohort, shapes, prerequisites)", "the two raw-file "
     "dataset loaders (EA.load / EB.load_boc) are injected with synthetic tables; Mendeley NEW scoring uses MockScorer"),
    ("output serialisation", "run.Store.save_model, np.savez", "every output npz re-read with allow_pickle=False at the internal boundary "
     "(production code) and in pytest", "none"),
    ("checksums", "run.seal_internal, output_checksums.json", "every scenario re-verifies internal + output checksums against the files and "
     "the ledger", "none"),
    ("completion / failure handling", "run.run (failure policy rev2)", "11 scenarios: complete, 3 recoverable, internal failure, external "
     "integrity, security, internal tamper after boundary, unexpected external defect, interruption before / after the boundary", "none"),
    ("report-generation compatibility", "coordinated_run.json completion_status, terminal ledger event", "fields asserted in every "
     "scenario; no report generator exists yet (Finalisation Prompt 2 must read completion_status)", "report generator not yet written"),
    ("CLI outcome mapping", "scripts/coordinated_final_evaluate.py", "metadata-only --preflight-only run on the real project", "the full-run "
     "exit codes 0 / 3 / 1 are not executed (would start the real one-shot evaluation)"),
]


def _headers(p):
    out = []
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            with z.open(n) as f:
                v = NF.read_magic(f)
                shape, _fo, dt = (NF.read_array_header_1_0 if v == (1, 0) else NF.read_array_header_2_0)(f)
                out.append((n, dt.str, list(shape), bool(dt.hasobject)))
    return out


def stage_production_audit() -> dict:
    import pandas as pd
    F.ensure_dirs()
    c = F.CONFIGS
    inv = json.loads((c / "candidate_inventory.json").read_text(encoding="utf-8"))
    plan = json.loads((c / "comparison_plan.json").read_text(encoding="utf-8"))
    ext = json.loads((c / "external_overlap_plan.json").read_text(encoding="utf-8"))
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "revision": F.REVISION, "held_out_values_accessed": False,
           "coverage": [dict(zip(("stage", "code", "real_logic_tested_by", "remaining_mock_or_gap"), r)) for r in COVERAGE]}
    # npz headers only (no values)
    a = {}
    for name, rec in inv["model_a"]["saved_predictions"].items():
        for k in ("base", "bench"):
            h = _headers(F.ROOT / rec[k])
            a[f"{name}/{k}"] = {"n_members": len(h), "object_members": [n for n, *_r, o in h if o],
                                "pair_id": [(d, s) for n, d, s, _o in h if n.startswith("pair_id")]}
    out["model_a_saved_prediction_headers"] = a
    pinned_npz = [p for p in inv["pinned_files"] if p.endswith(".npz")]
    obj = {p: [n for n, *_r, o in _headers(F.ROOT / p) if o] for p in pinned_npz}
    out["pinned_npz_object_members"] = {p: v for p, v in obj.items() if v}
    out["only_rd2_artifact_has_object_members"] = set(out["pinned_npz_object_members"]) == {ext["model_c_external_predictions"]}
    # external tables: headers and key rows only
    agg = pd.read_csv(F.ROOT / ext["model_a_aggregate_results"], encoding="utf-8-sig", usecols=["source", "model", "version"])
    out["model_a_aggregate_b4cal_raw_rows"] = agg[(agg.model == "B4cal") & (agg.version == "raw")].groupby("source").size().to_dict()
    ax = pd.read_csv(F.ROOT / ext["model_a_exclusions"], encoding="utf-8-sig", usecols=["ext_id", "source"])
    out["model_a_exclusion_table"] = {"rows_by_source": ax.source.value_counts().to_dict(), "duplicate_ids": int(ax.ext_id.duplicated().sum())}
    # bootstrap settings
    from .evaluator.context import Ctx
    dflt = Ctx.__dataclass_fields__
    out["bootstrap_settings"] = {"plan_n_boot": plan["n_boot"], "plan_seed": plan["seed"], "context_default_n_boot": dflt["n_boot"].default,
                                 "context_default_seed": dflt["seed"].default}
    # real normaliser adapters on VALIDATION texts (development data only)
    from ..model_b.phase2 import spelldict as S
    from ..model_c import data as DC
    from .evaluator import scoring as SC
    d = DC.load()
    tr, va = d["pairs_train"], d["pairs_val"]

    class _Stub:
        _bn_dict = S.build(tr["text_bangla"].astype(str).tolist(), tr["text_banglish"].astype(str).tolist())
    norms = SC.real_normalisers(_Stub())
    smp = {"B_N1": va.text_bangla.astype(str).tolist()[:12], "C_N1": va.text_banglish.astype(str).tolist()[:12] + va.text_bangla.astype(str).tolist()[:12]}
    res = {}
    for k, texts in smp.items():
        o = list(norms[k](texts))
        res[k] = {"n_in": len(texts), "n_out": len(o), "all_str": all(isinstance(x, str) for x in o),
                  "n_changed": int(sum(a_ != b_ for a_, b_ in zip(texts, o)))}
    out["real_normalisers_on_validation"] = res
    out["ok"] = bool(not any(v["object_members"] for v in a.values()) and all(v["pair_id"][0][0].startswith("<U") for v in a.values())
                     and out["only_rd2_artifact_has_object_members"]
                     and out["model_a_aggregate_b4cal_raw_rows"] == {"mendeley_58sff5bdxd": 1, "tb_olid": 1}
                     and out["model_a_exclusion_table"]["duplicate_ids"] == 0
                     and plan["n_boot"] == dflt["n_boot"].default and plan["seed"] == dflt["seed"].default
                     and all(v["n_in"] == v["n_out"] and v["all_str"] for v in res.values()))
    (F.EVIDENCE / "production_stage_audit_rev2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return {k: v for k, v in out.items() if k != "coverage"} | {"n_coverage_rows": len(COVERAGE)}
