"""Prompt 2 BanglaBERT training: reuses the frozen Prompt 1 loop (model_b.training) WITHOUT editing it.

Two module globals of ``model_b.training`` are redirected at runtime, inside this process only:
* ``training.C``  -> a namespace identical to ``mb_config`` except that MODELS / PREDICTIONS / METRICS /
  CHECKPOINTS point to ``artifacts/model_b/phase2`` (Prompt 1 artifacts can never be overwritten);
* ``training.U``  -> ``phase2.prep2`` (adds the official-normaliser preprocessing ``PO``).
CUDA is mandatory (the loop raises otherwise) and device checks are recorded per epoch.
"""
from __future__ import annotations

import types

from .. import mb_config as C1
from .. import training as T
from . import cfg as C
from . import prep2


def _patch():
    ns = types.SimpleNamespace(**{k: getattr(C1, k) for k in dir(C1) if not k.startswith("__")})
    ns.MODELS, ns.PREDICTIONS, ns.METRICS, ns.CHECKPOINTS = C.MODELS, C.PREDICTIONS, C.METRICS, C.CHECKPOINTS
    T.C = ns
    T.U = prep2
    for d in (C.MODELS, C.PREDICTIONS, C.METRICS, C.CHECKPOINTS):
        d.mkdir(parents=True, exist_ok=True)


def run_cfg(prep="P2", emoji="E0", seed=42, max_epochs=16, patience=4) -> T.RunConfig:
    return T.RunConfig(name=f"mb2_banglabert_{prep}{emoji}_pw-none_s{seed}_ep{max_epochs}", arch="transformer",
                       hf_key="banglabert", prep=prep, emoji=emoji, seed=seed, max_len=128, lr=2e-5,
                       pos_weight="none", max_epochs=max_epochs, patience=patience)


def train(cfg: T.RunConfig, d: dict, log=print) -> dict:
    _patch()
    assert T.C.MODELS == C.MODELS and T.U is prep2
    return T.train_run(cfg, d, log)
