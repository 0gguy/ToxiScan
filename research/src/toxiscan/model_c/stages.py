"""Model C Prompt 1 stage registry: ``python scripts/model_c_phase1.py <stage>`` calls ``stage_<stage>``."""
from __future__ import annotations

import hashlib
import json

from . import cfg as C
from . import declog as L


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def stage_protocol():
    from .protocol import PROTOCOL
    C.ensure_dirs()
    md, js = C.CONFIGS / "DEV_PROTOCOL.md", C.CONFIGS / "dev_protocol.json"
    prev = L.read("protocol_freeze.jsonl")
    if prev:
        raise SystemExit(f"REFUSED: protocol already frozen at {prev[0]['timestamp']} (changes go to deviations.jsonl)")
    assert md.exists(), "DEV_PROTOCOL.md must be written first"
    save_json(PROTOCOL, js)
    rec = L._append("protocol_freeze.jsonl", {"event": "protocol_frozen", "DEV_PROTOCOL.md": _sha(md),
                                               "dev_protocol.json": _sha(js), "models_fitted_before_freeze": 0})
    return rec


def stage_data():
    from . import data as D
    d = D.load()
    rep, lp = D.verify(d)
    save_json(rep, C.AUDIT / "combined_dataset_verification.json")
    lp.to_csv(C.DATA / "label_rates_pair_vs_instance.csv", index=False, encoding="utf-8")
    rep["index_hashes"] = D.save_index(d)
    assert rep["all_ok"], rep["checks"]
    return {k: rep[k] for k in ("pairs", "instances", "all_ok", "max_abs_rate_difference_pair_vs_instance")}


def get(name):
    g = globals()
    if f"stage_{name}" in g:
        return g[f"stage_{name}"]
    import importlib
    for mod in ("eda", "tokan", "classical", "postcal", "valstage", "analysis", "mixed", "diag", "latency", "figs",
                "prompt2"):
        try:
            m = importlib.import_module(f".{mod}", __package__)
        except ModuleNotFoundError as e:
            if e.name and e.name.endswith(mod):
                continue
            raise
        if hasattr(m, f"stage_{name}"):
            return getattr(m, f"stage_{name}")
    raise SystemExit(f"unknown stage {name}")
