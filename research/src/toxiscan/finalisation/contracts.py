"""Inference-contract comparison of the three selected offline exports and Model C standalone verification (section 7).

Only SYNTHETIC inputs written here are scored (no dataset text). Exports and their runtime modules are used read-only; nothing
is moved, renamed or modified. Model C's standalone test runs in child processes with (a) a filesystem audit hook that denies
every project artifact except the Model C bundle, and (b) an isolated temporary copy containing only src/ code and the Model C
bundle (no Model A/B weights exist there at all).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import cfg as F

SYNTH = {
    "banglish_neutral": "apnar kotha ta valo laglo",
    "banglish_insult": "tui ekta faltu manush",
    "bangla_neutral": "আপনার কথাটা ভালো লাগলো",
    "bangla_insult": "তুমি একটা ফালতু মানুষ",
    "mixed_script": "ভাই তুমি ki bolcho re",
    "english": "this is a really nice video thanks",
    "emoji_only": "😡😡😡",
    "empty": "",
    "whitespace": "   ",
    "other_script": "Привет как дела друг",
    "too_long": "a " * 1100,
    "long_bangla_many_tokens": "আপনার কথাটা ভালো লাগলো " * 40,
    "long_banglish_many_tokens": "apnar kotha ta valo laglo " * 40,
    "zwj_bangla": "তুমি‍একটা ফালতু",
    "non_string": 42,
}


def _keys(o, depth=2, pre=""):
    out = []
    if isinstance(o, dict) and depth:
        for k, v in o.items():
            out.append(pre + k)
            if k not in ("categories",):
                out += _keys(v, depth - 1, pre + k + ".")
    return out


def _load(name):
    if name == "A":
        from ..phase3.inference import ToxiScanA
        return ToxiScanA()
    if name == "B":
        from ..model_b.phase2.export_runtime import ToxiScanB
        return ToxiScanB()
    from ..model_c.phase2.export_runtime import ToxiScanC
    return ToxiScanC()


def stage_contracts() -> dict:
    F.ensure_dirs()
    res, table = {}, {}
    for name in ("A", "B", "C"):
        t0 = time.time()
        m = _load(name)
        load_s = time.time() - t0
        items = list(SYNTH.items())
        singles = {k: m.predict(v) for k, v in items}
        batch = m.predict([v for _, v in items]) if hasattr(m, "predict") else None
        if name == "A" and not isinstance(batch, list):
            batch = m.predict_batch([v for _, v in items])
        same = [json.dumps(singles[k], sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
                for (k, _), b in zip(items, batch)]
        ex = singles["bangla_insult"] if name != "A" else singles["banglish_insult"]
        res[name] = {"class": type(m).__module__ + "." + type(m).__name__, "load_seconds": round(load_s, 2),
                     "labels": list(m.labels), "top_level_keys": sorted(ex.keys()), "key_paths_depth2": sorted(set(_keys(ex))),
                     "status_by_input": {k: v.get("input_status", v.get("status")) for k, v in singles.items()},
                     "warnings_by_input": {k: v.get("input_warnings", v.get("warnings")) for k, v in singles.items()},
                     "batch_equals_single": dict(zip([k for k, _ in items], same)),
                     "example_output": ex, "outputs": singles}
        del m
    keys = sorted(set().union(*[set(r["key_paths_depth2"]) for r in res.values()]))
    table = [{"field": k, **{f"model_{n}": (k in res[n]["key_paths_depth2"]) for n in res}} for k in keys]
    statuses = sorted({str(s) for r in res.values() for s in r["status_by_input"].values()})
    rep = {"labels_identical_all_three": res["A"]["labels"] == res["B"]["labels"] == res["C"]["labels"] == F.LABELS,
           "label_order": F.LABELS, "status_values_observed": statuses,
           "status_matrix": {k: {n: res[n]["status_by_input"][k] for n in res} for k in SYNTH},
           "batch_equals_single_all": {n: all(r["batch_equals_single"].values()) for n, r in res.items()},
           "field_presence": table, "per_model": {n: {k: v for k, v in r.items() if k != "outputs"} for n, r in res.items()}}
    (F.EVIDENCE / "inference_contracts.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (F.EVIDENCE / "inference_contract_outputs_synthetic.json").write_text(
        json.dumps({n: r["outputs"] for n, r in res.items()}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return {k: v for k, v in rep.items() if k not in ("per_model", "field_presence")} | {
        "n_fields": len(table), "fields_not_in_all": [r for r in table if not all(v for k, v in r.items() if k != "field")]}


CHILD = r"""
import json, sys, os, socket
cfg = json.loads(sys.argv[1])
ALLOW = [os.path.normcase(a) for a in cfg["allow"]]
DENY = [os.path.normcase(d) for d in cfg["deny"]]
denied, opened = [], set()
def hook(ev, args):
    if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        if any(p.startswith(a) for a in ALLOW):
            opened.add(p); return
        for d in DENY:
            if p.startswith(d):
                denied.append(p); raise PermissionError("finalisation standalone guard: " + p)
        if os.sep + "artifacts" + os.sep in p:
            opened.add(p)
sys.addaudithook(hook)
def nosock(*a, **k): raise OSError("network disabled")
socket.socket.connect = nosock; socket.create_connection = nosock
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, cfg["src"])
res = {"mode": cfg["mode"], "denied_attempts": denied}
try:
    from toxiscan.model_c.phase2.export_runtime import ToxiScanC
    m = ToxiScanC()
    res["outputs"] = m.predict(json.loads(sys.stdin.read()))
    res["ok"] = True
except Exception as e:
    res["ok"] = False; res["error"] = f"{type(e).__name__}: {e}"
mods = sorted(k for k in sys.modules if k.startswith("toxiscan"))
res.update({"artifact_files_opened": sorted(opened), "toxiscan_modules_loaded": mods, "torch_loaded": "torch" in sys.modules,
            "config_root": str(sys.modules["toxiscan.config"].ROOT) if "toxiscan.config" in sys.modules else None,
            "classifier_modules_A_B_loaded": [k for k in mods if k in ("toxiscan.phase3.inference", "toxiscan.model_b.phase2.export_runtime",
                                              "toxiscan.phase2.inference", "toxiscan.model_b.inference", "toxiscan.phase3.scoring")]})
json.dump(res, open(cfg["out"], "w", encoding="utf-8"), ensure_ascii=False, default=str)
"""

# Model A / Model B trained-model locations (weights, classifier bundles, exports, checkpoints) - denied in run (a).
AB_WEIGHT_DIRS = ["artifacts/model_b", "artifacts/phase2", "artifacts/phase3", "artifacts/models",   # every Model A / Model B artifact
                  "artifacts/model_c"]                                                            # + Model C except the allowed bundle


def _run_child(child, cfg, texts, cwd):
    import os
    p = subprocess.run([sys.executable, str(child), json.dumps(cfg)], input=json.dumps(texts), capture_output=True, text=True,
                       encoding="utf-8", cwd=str(cwd), env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"})
    d = json.loads(Path(cfg["out"]).read_text(encoding="utf-8")) if Path(cfg["out"]).exists() else {"ok": False}
    d["returncode"], d["stderr_tail"] = p.returncode, p.stderr[-800:]
    return d


def stage_standalone() -> dict:
    import os
    F.ensure_dirs()
    child = F.EVIDENCE / "standalone_child.py"
    child.write_text(CHILD, encoding="utf-8")
    texts = [v for v in SYNTH.values() if isinstance(v, str)]
    sep = os.sep
    bundle = str(F.C_P2 / "export" / "modelC_v1") + sep
    from ..model_c.phase2.export_runtime import ToxiScanC
    ref = ToxiScanC().predict(texts)
    res = {}
    # (a) in project: every Model A/B trained-model location denied; everything else recorded
    o = F.EVIDENCE / "standalone_a_ab_weights_denied.json"
    o.unlink(missing_ok=True)
    res["a_in_project_AB_weights_denied"] = _run_child(child, {"mode": "a", "src": str(F.ROOT / "src"), "out": str(o), "allow": [bundle],
                                                               "deny": [str(F.ROOT / d) + sep for d in AB_WEIGHT_DIRS]}, texts, F.ROOT)
    needed = [Path(p) for p in res["a_in_project_AB_weights_denied"].get("artifact_files_opened", [])
              if not os.path.normcase(p).startswith(os.path.normcase(bundle))]
    # (b) strict isolated copy: src/ + Model C bundle only; the original project tree is denied
    # (c) minimal isolated copy: (b) + exactly the non-bundle artifact files run (a) opened
    for key, extra in (("b_isolated_code_plus_bundle_only", []), ("c_isolated_minimal_package", needed)):
        tmp = Path(tempfile.mkdtemp(prefix="toxiscanC_iso_"))
        try:
            shutil.copytree(F.ROOT / "src" / "toxiscan", tmp / "src" / "toxiscan", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(F.C_P2 / "export" / "modelC_v1", tmp / "artifacts/model_c/phase2/export/modelC_v1")
            for f in extra:
                rel = Path(os.path.relpath(f, F.ROOT))
                (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, tmp / rel)
            o = F.EVIDENCE / f"standalone_{key}.json"
            o.unlink(missing_ok=True)
            ch = tmp / "child.py"
            shutil.copy2(child, ch)
            d = _run_child(ch, {"mode": key, "src": str(tmp / "src"), "out": str(tmp / "result.json"), "allow": [str(tmp) + sep],
                                "deny": [str(F.ROOT / "artifacts") + sep, str(F.ROOT / "src") + sep]}, texts, tmp)
            o.write_text(json.dumps(d, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
            d["copied_files"] = sorted(x.relative_to(tmp).as_posix() for x in (tmp / "artifacts").rglob("*") if x.is_file())
            d["config_root_is_temp_copy"] = bool(d.get("config_root")) and Path(d["config_root"]).resolve() == tmp.resolve()
            res[key] = d
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    for k, d in res.items():
        if d.get("outputs") is not None:
            d["outputs_identical_to_reference"] = json.dumps(d["outputs"], sort_keys=True, default=str) == json.dumps(ref, sort_keys=True, default=str)
            d["has_primary_prediction"] = all("binary" in r for r in d["outputs"])
            d["has_advisory_normalisation"] = all("normalised_text" in r for r in d["outputs"])
            d["complete_json"] = bool(json.dumps(d["outputs"]))
        d.pop("outputs", None)
    mods = res["a_in_project_AB_weights_denied"].get("toxiscan_modules_loaded", [])
    res["code_modules_outside_model_c"] = sorted(m for m in mods if not m.startswith("toxiscan.model_c"))
    res["non_bundle_artifacts_required"] = sorted(Path(os.path.relpath(f, F.ROOT)).as_posix() for f in needed)
    res["unpinned_code_note"] = ("the manifest pins the bundle files (incl. both normaliser dictionaries) and package versions; "
                                 "export_pins.json pins export_runtime.py; the other imported toxiscan source modules and the "
                                 "non-bundle artifact files above are NOT hash-pinned by the bundle")
    a = res["a_in_project_AB_weights_denied"]
    res["verdict"] = {
        "works_with_AB_weights_denied": bool(a.get("ok") and a.get("outputs_identical_to_reference") and not a.get("denied_attempts")),
        "loads_AB_classifier_modules": bool(a.get("classifier_modules_A_B_loaded")),
        "standalone_code_plus_bundle_only": bool(res["b_isolated_code_plus_bundle_only"].get("ok")),
        "standalone_minimal_package": bool(res["c_isolated_minimal_package"].get("ok") and
                                           res["c_isolated_minimal_package"].get("outputs_identical_to_reference"))}
    (F.EVIDENCE / "model_c_standalone_verification.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return {k: ({kk: vv for kk, vv in v.items() if kk not in ("toxiscan_modules_loaded",)} if isinstance(v, dict) else v)
            for k, v in res.items()}
