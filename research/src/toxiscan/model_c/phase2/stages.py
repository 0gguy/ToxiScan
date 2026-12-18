"""Prompt 2 stage registry: ``python scripts/model_c_phase2.py <stage>`` calls ``stage_<stage>`` from any module."""
from __future__ import annotations

import importlib

MODULES = ("audit_stages", "protocol", "review_p1", "build_aug", "post", "latency2", "val", "va", "pert", "mixed2", "norm", "dev", "val", "stats", "diag",
           "external", "fresh", "compare", "humanreview", "selection", "export", "freeze", "figs")


def get(name):
    for mod in MODULES:
        try:
            m = importlib.import_module(f".{mod}", __package__)
        except ModuleNotFoundError as e:
            if e.name and e.name.endswith(mod):
                continue
            raise
        if hasattr(m, f"stage_{name}"):
            return getattr(m, f"stage_{name}")
    raise SystemExit(f"unknown stage {name}")
