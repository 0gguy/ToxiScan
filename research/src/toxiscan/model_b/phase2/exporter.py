"""Builds the offline Model B export (protocol s16) and verifies it (s23-style checks)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ...utils import sha256_file
from .. import mb_config as C1
from . import cfg as C
from . import devstages as DS

BUNDLES = {"modelB_v1": "R9c", "modelB_v1_fallback_classical": "B2b_aug", "modelB_v1_fallback_xlmr": "F5c"}

LICENCE_TXT = {
    "R9c": """Model weights fine-tuned from csebuetnlp/banglabert (revision 9ce791f3...).
BanglaBERT licence: CC BY-NC-SA 4.0 (Bhattacharjee et al., "BanglaBERT: Language Model Pretraining and
Benchmarks for Low-Resource Language Understanding Evaluation in Bangla", Findings of NAACL 2022).
Use: NON-COMMERCIAL ACADEMIC use only (authorised by the project owner). Commercial deployment is NOT authorised.
Derivative weights must be shared under the same licence (ShareAlike) if redistributed.
Training data: ToxiScan dataset (Mendeley DOI 10.17632/23dp3t88vk.1, CC BY 4.0), text_bangla column
(a transliteration of romanised Banglish comments).""",
    "F5c": """Model weights fine-tuned from FacebookAI/xlm-roberta-base (MIT licence).
Training data: ToxiScan dataset (Mendeley DOI 10.17632/23dp3t88vk.1, CC BY 4.0), text_bangla column.""",
    "B2b_aug": """Classical char 2-5 TF-IDF + logistic regression (scikit-learn), trained by this project.
Training data: ToxiScan dataset (Mendeley DOI 10.17632/23dp3t88vk.1, CC BY 4.0), text_bangla column, plus
one seeded synthetic spelling/typing variant per training comment.""",
}


def _src_dirs(name):
    if name == "B2b_aug":
        return C.MODELS / "B2b_aug", None
    rb = C.MODELS / name
    cfg = json.loads((rb / "model_config.json").read_text(encoding="utf-8"))
    return rb, C.ROOT / cfg["source_bundle"]


def build_bundle(bname, cand, sd_full, sel):
    out = C.EXPORT / bname
    if out.exists():
        shutil.rmtree(out)                      # only Prompt 2-owned export output is ever replaced
    (out / "model").mkdir(parents=True)
    rb, src = _src_dirs(cand)
    for f in ("model_config.json", "calibration.json", "thresholds.json"):
        shutil.copy2(rb / f, out / "model" / f)
    if src is None:
        for f in ("binary.joblib", "multilabel.joblib"):
            shutil.copy2(rb / f, out / "model" / f)
    else:
        shutil.copy2(src / "model.safetensors", out / "model" / "model.safetensors")
        assert sha256_file(out / "model" / "model.safetensors") == json.loads((rb / "model_config.json").read_text(encoding="utf-8"))["weights_sha256"]
        for sub in ("encoder_config", "tokenizer"):
            shutil.copytree(src / sub, out / "model" / sub)
    (out / "normaliser").mkdir()
    DS._save_json({"meta": sd_full.meta, "mapping": sd_full.mapping, "clusters": sd_full.clusters,
                   "mode": "N1", "role": "advisory (not primary; DEV decision MB2-DEC-N-primary)"}, out / "normaliser" / "dictionary.json")
    (out / "LICENSE_AND_ATTRIBUTION.txt").write_text(LICENCE_TXT[cand] + "\n\nOutputs are advisory only; a human moderator decides.\n", encoding="utf-8")
    (out / "README.md").write_text(
        f"# {bname} ({cand}) - PROVISIONAL\n\n```python\nfrom toxiscan.model_b.phase2.export_runtime import ToxiScanB\n"
        f"m = ToxiScanB({'' if bname == 'modelB_v1' else 'EXPORT_ROOT / ' + repr(bname)})\nm.predict('...')\n```\n\n"
        f"Role: {'recommended academic model' if bname == 'modelB_v1' else 'fallback'}; selection {sel['status']}.\n"
        "CPU fp32, offline. Inputs: Bangla script only, <= 2,000 characters; > 128 tokens are chunked (stride 64, max-pooled).\n"
        "Not test-evaluated: the held-out test split is reserved for a coordinated B/C evaluation.\n", encoding="utf-8")
    files = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
    man = {"export_version": "modelB-export-1.0", "bundle": bname, "candidate": cand,
           "model_version": f"modelB-{cand}-{time.strftime('%Y%m%d')}", "labels": C1.LABELS, "text_input": C1.TEXT,
           "runtime": "toxiscan.model_b.phase2.export_runtime.ToxiScanB", "device": "cpu", "precision": "fp32",
           "split_fingerprint": C1.SPLIT_FINGERPRINT, "selection_status": sel["status"],
           "pinned_dependencies": _deps(), "files": files}
    (out / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    return sha256_file(out / "manifest.json")


def _deps():
    import importlib.metadata as md
    return {p: md.version(p) for p in ("torch", "transformers", "tokenizers", "safetensors", "scikit-learn", "numpy",
                                       "scipy", "pandas", "regex", "emoji", "joblib")}


def stage_export():
    sel = json.loads((C.CONFIGS / "provisional_model_selection.json").read_text(encoding="utf-8"))
    assert sel["recommended_academic_model"] == BUNDLES["modelB_v1"], "export must contain the recommended model"
    assert sel["lightweight_classical_fallback"] == BUNDLES["modelB_v1_fallback_classical"]
    from . import spelldict as S
    d = DS._data()
    sd_full = S.build(d["train"][C1.TEXT], d["train"][C1.PAIR_TEXT])
    pins = {b: build_bundle(b, c, sd_full, sel) for b, c in BUNDLES.items()}
    rt = Path(__file__).with_name("export_runtime.py")
    s = rt.read_text(encoding="utf-8")
    for b, h in pins.items():
        s = re.sub(rf'("{b}": )"[0-9a-fA-F]+"|("{b}": )"PENDING"', lambda m, b=b, h=h: f'"{b}": "{h}"', s)
    rt.write_text(s, encoding="utf-8")
    DS._save_json({"built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "pins": pins, "bundles": BUNDLES}, C.EXPORT / "export_pins.json")
    return pins


# ------------------------------------------------------------------ verification (fresh subprocesses)
_VERIFY = r'''
import json, os, socket, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
def _blocked(*a, **k): raise RuntimeError("network access attempted")
socket.socket.connect = _blocked; socket.create_connection = _blocked
sys.path.insert(0, sys.argv[1])
import psutil
p = psutil.Process(); r0 = p.memory_info().rss
t0 = time.perf_counter()
from toxiscan.model_b.phase2.export_runtime import ToxiScanB, EXPORT_ROOT
m = ToxiScanB(EXPORT_ROOT / sys.argv[2])
load = time.perf_counter() - t0
texts = json.loads(open(sys.argv[3], encoding="utf-8").read())
m.predict(texts[:2])
lat = []
for t in texts[:60]:
    s = time.perf_counter(); m.predict(t); lat.append((time.perf_counter() - s) * 1000)
lat.sort()
edge = {k: m.predict(v)["input_status"] for k, v in {"empty": "  ", "latin_only": "tui ekta faltu", "too_long": "ক" * 2001,
        "non_str": 5, "emoji_only": "\U0001F602"}.items()}
res = m.predict(texts)
print(json.dumps({"bundle": sys.argv[2], "load_seconds": load, "median_ms": lat[len(lat)//2], "p95_ms": lat[int(len(lat)*0.95)],
                  "rss_mib": p.memory_info().rss / 2**20, "rss_delta_mib": (p.memory_info().rss - r0) / 2**20,
                  "edge_statuses": edge, "n_ok": sum(o["input_status"] == "ok" for o in res),
                  "pb": [o["raw"]["probability_toxic"] if o["raw"] else None for o in res],
                  "json_serialisable": bool(json.dumps(res)), "network_blocked": True}))
'''


def stage_verify_export():
    from . import dev as V
    from . import valstages as VS
    d = DS._data()
    ds = d["dev_sel"]
    texts = [str(t) for t in ds[C1.TEXT]]
    tmp = C.LOGS / "verify_texts.json"
    tmp.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    script = C.LOGS / "verify_export_child.py"
    script.write_text(_VERIFY, encoding="utf-8")
    out = {}
    for b, cand in BUNDLES.items():
        r = subprocess.run([sys.executable, str(script), str(C.ROOT / "src"), b, str(tmp)], capture_output=True, text=True,
                           encoding="utf-8", env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"})
        if r.returncode != 0:
            out[b] = {"error": r.stderr[-2000:]}
            continue
        res = json.loads(r.stdout.strip().splitlines()[-1])
        sc, post = VS.load(cand, device="cpu")
        ref = V.predict(sc, post, texts)[0]
        pb = np.array(res.pop("pb"), float)
        res["agreement_vs_dev_scorer"] = {"max_abs_dp": float(np.nanmax(np.abs(pb - ref))),
                                          "binary_decision_changes": int(((pb >= post.t_bin) != (ref >= post.t_bin)).sum())}
        if cand != "B2b_aug":
            res["chunking_on_dev"] = chunk_agreement(sc, post, [str(t) for t in d["train"][C1.TEXT]], b)
        out[b] = res
    tmp.unlink()
    DS._save_json(out, C.METRICS / "export_verification.json")
    return out


def chunk_agreement(sc, post, texts, bname):
    """Development agreement of the declared chunking policy vs plain truncation, on training-partition texts > 128
    tokens (texts only; labels unused)."""
    from .export_runtime import EXPORT_ROOT, ToxiScanB
    m = ToxiScanB(EXPORT_ROOT / bname)
    pre = m._prep2.preprocess_many(texts, m.prep, m.emoji)
    long_ = [t for t, p in zip(texts, pre) if len(m.tok(p, add_special_tokens=False)["input_ids"]) > 126]
    if not long_:
        return {"n_long": 0}
    pb_c, _, _ = m._proba(long_)
    pb_t = post.apply(*sc.logits(long_))[0]
    return {"n_long": len(long_), "binary_decision_agreement": float(((pb_c >= m.t_bin) == (pb_t >= m.t_bin)).mean()),
            "mean_abs_dp": float(np.abs(pb_c - pb_t).mean())}
