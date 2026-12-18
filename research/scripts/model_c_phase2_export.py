r"""Model C Prompt 2 export (protocol section 24) and offline verification (section 25).

    .venv\Scripts\python.exe scripts\model_c_phase2_export.py export    # build export/modelC_v1 (+ alternatives) and pin manifests
    .venv\Scripts\python.exe scripts\model_c_phase2_export.py verify    # fresh CPU subprocess, network blocked, latency + memory

Exports the PROVISIONAL recommendation frozen in configs/provisional_model_selection.json as modelC_v1 and the classical / neural
alternatives as modelC_v1_alt_<candidate>. Source bundles are copied, never modified. Validation texts only (never test data).
"""
from __future__ import annotations

import importlib.metadata as md
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from toxiscan.model_c.phase2 import cfg as C  # noqa: E402
from toxiscan.model_c.phase2.io import load_json, save_json, sha  # noqa: E402

RUNTIME = ROOT / "src/toxiscan/model_c/phase2/export_runtime.py"
DEPS = ["torch", "transformers", "tokenizers", "safetensors", "scikit-learn", "numpy", "scipy", "pandas", "regex", "emoji", "joblib"]
LICENCE_CLASSICAL = """Model C classical bundle (scikit-learn TF-IDF + logistic regression / linear SVM), project code.
scikit-learn: BSD-3-Clause. No pretrained weights are included.
Training data: ToxiScan dataset (Mendeley DOI 10.17632/23dp3t88vk.1, CC BY 4.0), both text_banglish and text_bangla columns
(the Bangla column is a transliteration of the romanised Banglish comments). Augmentation variants are synthetic.
Normaliser dictionaries: built from training text only (Model A dict_full_train, Model B SpellDict rebuilt on training pairs).

Outputs are advisory only; a human moderator decides. Research prototype (CSE 466 academic project)."""
LICENCE_NEURAL = """Model C neural bundle fine-tuned from FacebookAI/xlm-roberta-base (MIT licence; Conneau et al., ACL 2020).
No BanglaBERT weights. Training data: ToxiScan dataset (Mendeley DOI 10.17632/23dp3t88vk.1, CC BY 4.0), both scripts.

Outputs are advisory only; a human moderator decides. Research prototype (CSE 466 academic project)."""


def _copy_bundle(src: Path, dst: Path) -> dict:
    cfg = json.loads((src / "model_config.json").read_text(encoding="utf-8"))
    for p in src.rglob("*"):
        if p.is_file() and p.name != "WEIGHTS_REFERENCE.json":
            q = dst / p.relative_to(src)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
    if cfg["arch"] != "classical":
        ref = json.loads((src / "WEIGHTS_REFERENCE.json").read_text(encoding="utf-8"))
        w = ROOT / ref["weights"]
        assert sha(w) == ref["sha256"], "source weights checksum mismatch"
        shutil.copy2(w, dst / "model.safetensors")
        (dst / "WEIGHTS_REFERENCE.json").write_text(json.dumps({
            "weights": (dst / "model.safetensors").relative_to(ROOT).as_posix(), "sha256": ref["sha256"], "bytes": ref["bytes"],
            "source": ref["weights"]}, indent=1), encoding="utf-8")
    return cfg


def build(name: str, key: str, bundle: str, status: str) -> str:
    out = C.EXPORT / name
    if out.exists():
        shutil.rmtree(out)
    (out / "model").mkdir(parents=True)
    cfg = _copy_bundle(ROOT / bundle, out / "model")
    nz = (out / "normaliser")
    nz.mkdir()
    full = load_json(C.DICTIONARIES / "scriptnorm_full.json")
    shutil.copy2(ROOT / "artifacts/phase3/dictionaries/dict_full_train.json", nz / "banglish_dictionary.json")
    assert sha(nz / "banglish_dictionary.json") == full["banglish_dictionary_sha256"]
    (nz / "bangla_dictionary.json").write_text(json.dumps({"mapping": full["bangla_mapping"], "clusters": full["bangla_clusters"],
                                                           "meta": full["bangla_meta"]}, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "LICENSE_AND_ATTRIBUTION.txt").write_text(LICENCE_CLASSICAL if cfg["arch"] == "classical" else LICENCE_NEURAL, encoding="utf-8")
    pol = load_json(C.CONFIGS / "dev_protocol.json").get("input_policy", {})
    (out / "README.md").write_text(f"""# ToxiScan Model C export `{name}` ({status})

Unified dual-script (romanised Banglish + Bangla script) toxicity classifier: binary toxic decision + nine independent categories.
Candidate `{key}` (`{cfg['model_version']}`), CPU fp32, offline.

```python
from toxiscan.model_c.phase2.export_runtime import ToxiScanC
m = ToxiScanC({'' if name == 'modelC_v1' else f'"artifacts/model_c/phase2/export/{name}"'})
m.predict("tui ekta faltu")        # one dict
m.predict(["...", "..."])          # list of dicts
```

* Decision path: original text. N1 script-aware spelling normalisation is reported as an advisory second path only.
* Input policy: {json.dumps(pol, ensure_ascii=False)}
* Mixed-script text is accepted but flagged: Model C was trained on single-script texts only; the mixed-script evidence is a
  constructed diagnostic, not natively collected data.
* Calibration: {cfg.get('description', '')}; see model/calibration.json. Thresholds: model/thresholds.json.
* Validation data are reused development data; test results do not exist yet. Human linguistic review and fresh mixed-script
  data are pending. **Advisory only - a human moderator decides; no automatic sanctions.**
""", encoding="utf-8")
    files = {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    man = {"export_version": "modelC-export-1.0", "bundle": name, "candidate": key, "model_version": cfg["model_version"],
           "arch": cfg["arch"], "labels": C.LABELS, "binary_definition": "1 if any of the nine toxic labels is 1",
           "text_input": "one comment, Banglish or Bangla script (mixed accepted, flagged)",
           "runtime": "toxiscan.model_c.phase2.export_runtime.ToxiScanC", "device": "cpu", "precision": "fp32",
           "split_fingerprint": C.SPLIT_FINGERPRINT, "selection_status": status, "source_bundle": bundle,
           "pinned_dependencies": {d: md.version(d) for d in DEPS}, "files": files}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    return sha(out / "manifest.json")


def export():
    sel = load_json(C.CONFIGS / "provisional_model_selection.json")
    fr = load_json(C.CONFIGS / "validation_batch_freeze.json")
    rec = sel["recommended"]
    plan = [("modelC_v1", rec, "PROVISIONAL recommendation (human review and fresh mixed-script data pending)")]
    for role in ("classical_alternative", "neural_alternative"):
        k = sel["roles"].get(role)
        if k and k != rec:
            plan.append((f"modelC_v1_alt_{k}", k, f"ALTERNATIVE ({role.replace('_', ' ')}); not the recommendation"))
    pins = {}
    for name, k, status in plan:
        pins[name] = build(name, k, fr["models"][k]["bundle"], status)
    src = RUNTIME.read_text(encoding="utf-8")
    block = "PINNED_MANIFEST_SHA256 = {\n" + "".join(f'    "{n}": "{h}",\n' for n, h in pins.items()) + \
            "}   # PINS-BEGIN (written by scripts/model_c_phase2_export.py)\n# PINS-END"
    src = re.sub(r"PINNED_MANIFEST_SHA256 = \{.*?# PINS-END", lambda _: block, src, count=1, flags=re.S)
    RUNTIME.write_text(src, encoding="utf-8")
    rep = {"exported_at": time.strftime("%Y-%m-%d %H:%M:%S"), "bundles": [{"bundle": n, "candidate": k, "status": s, "manifest_sha256": pins[n]}
                                                                       for n, k, s in plan],
           "runtime_sha256": sha(RUNTIME), "selection_sha256": sha(C.CONFIGS / "provisional_model_selection.json")}
    save_json(rep, C.EXPORT / "export_pins.json")
    print(json.dumps(rep, indent=1))


CHILD = r"""
import json, os, socket, sys, time, statistics, threading
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
class _NoNet(socket.socket):
    def connect(self, *a, **k): raise RuntimeError("network blocked during offline verification")
socket.socket = _NoNet
sys.path.insert(0, sys.argv[1] + "/src")
import psutil
proc = psutil.Process(); peak = [proc.memory_info().rss]
def _watch():
    while True:
        peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.01)
threading.Thread(target=_watch, daemon=True).start()
rss0 = proc.memory_info().rss
t0 = time.perf_counter()
from toxiscan.model_c.phase2.export_runtime import ToxiScanC
m = ToxiScanC(sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None)
load_s = time.perf_counter() - t0
texts = json.load(open(sys.argv[3], encoding="utf-8"))
import torch
assert not torch.cuda.is_available()
for t in texts[:5]: m.predict(t)
lat = []
for t in texts:
    a = time.perf_counter(); m.predict(t); lat.append(1000 * (time.perf_counter() - a))
a = time.perf_counter(); bo = m.predict(texts); batch_ms = 1000 * (time.perf_counter() - a) / len(texts)
edge = {k: m.predict(v)["input_status"] for k, v in {"empty": "", "spaces": "   ", "emoji_only": "😂😂", "digits": "12345",
        "too_long": "a" * 2001, "other_script": "Привет как дела", "english": "you are a very bad person"}.items()}
try: m.predict(123); edge["int"] = "no_error"
except Exception as e: edge["int"] = "error:" + type(e).__name__
out = {"load_seconds": load_s, "single_median_ms": statistics.median(lat), "single_p95_ms": sorted(lat)[int(0.95 * len(lat)) - 1],
       "batch_per_item_ms": batch_ms, "rss_start_mib": rss0 / 2**20, "peak_rss_mib": peak[0] / 2**20, "n": len(texts), "edge_status": edge,
       "torch_cuda_available": torch.cuda.is_available(), "decisions": [o["binary"]["decision"] if o["binary"] else None for o in bo],
       "probs": [o["binary"]["probability"] if o["binary"] else None for o in bo]}
print("RESULT" + json.dumps(out))
"""


def _reference(k, sample):
    """Saved CPU-fp32 validation predictions of the source bundle for the sampled texts."""
    import numpy as np
    from toxiscan.model_c.phase2.val import clean_preds, pool_preds, tid
    z = clean_preds(k)
    if z is not None:
        idx = {i: j for j, i in enumerate(z["instance_id"])}
        j = [idx[i] for i in sample.instance_id]
    else:
        z = pool_preds(k)
        idx = {i: j for j, i in enumerate(z["text_id"])}
        j = [idx[tid(t)] for t in sample.text]
    return np.asarray(z["p_toxic"])[j], np.asarray(z["decision_toxic"])[j].astype(bool)


def verify():
    import os

    import numpy as np
    from toxiscan.model_c import data as D
    pins = load_json(C.EXPORT / "export_pins.json")
    val = D.load()["val"]
    sample = pd_concat([val[val.script == s].sample(100, random_state=C.SEED) for s in C.SCRIPTS])
    tp = C.EXPORT / "verify_texts.json"
    tp.write_text(json.dumps(sample.text.tolist(), ensure_ascii=False), encoding="utf-8")
    child = C.EXPORT / "_verify_child.py"
    child.write_text(CHILD, encoding="utf-8")
    res = {}
    for b in pins["bundles"]:
        arg = "" if b["bundle"] == "modelC_v1" else str(C.EXPORT / b["bundle"])
        r = subprocess.run([sys.executable, str(child), str(ROOT), arg, str(tp)], capture_output=True, text=True, encoding="utf-8",
                           env={**os.environ, "PYTHONIOENCODING": "utf-8", "CUDA_VISIBLE_DEVICES": "-1"}, timeout=3600)
        line = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
        if not line:
            res[b["bundle"]] = {"error": r.stderr[-3000:]}
            continue
        o = json.loads(line[0][6:])
        rp, rd = _reference(b["candidate"], sample)
        ep, ed = np.array(o.pop("probs"), float), np.array(o.pop("decisions"), bool)
        o["max_abs_prob_diff_vs_saved_validation"] = float(np.max(np.abs(ep - rp)))
        o["decision_flips_vs_saved_validation"] = int((ed != rd).sum())
        o["bundle_mib"] = sum(p.stat().st_size for p in (C.EXPORT / b["bundle"]).rglob("*") if p.is_file()) / 2**20
        o["candidate"] = b["candidate"]
        res[b["bundle"]] = o
    child.unlink()
    save_json({"verified_at": time.strftime("%Y-%m-%d %H:%M:%S"), "texts": "200 official-validation texts (100 per script, seed 42)",
               "network": "socket.connect blocked; HF_HUB_OFFLINE=1; CUDA hidden; fresh subprocess", "results": res},
              C.EXPORT / "offline_verification.json")
    print(json.dumps(res, indent=1))


def pd_concat(x):
    import pandas as pd
    return pd.concat(x, ignore_index=True)


if __name__ == "__main__":
    {"export": export, "verify": verify}[sys.argv[1]]()
