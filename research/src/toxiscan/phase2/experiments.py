"""Pre-declared neural experiment plan (written BEFORE any neural result was observed).

Stage N1 (architecture comparison, seed 42, E0, unweighted loss):
    C1  charcnn_E0_pw-none         character CNN baseline
    T1  xlmr_E0_pw-none            XLM-R base
    T2  muril_E0_pw-none           MuRIL base
Stage N2 (loss weighting, for each of the CharCNN and the better Transformer from N1):
    C2  charcnn_E0_pw-sqrt         moderated positive weights sqrt(neg/pos)
    T3  <best>_E0_pw-sqrt
Stage N3 (emoji ablation with the selected configuration of each architecture):
    C3, C4  charcnn E1 / E2
    T4, T5  <best transformer config> E1 / E2
Stage N4 (repeated seeds for the leading transformer configuration): seeds 17 and 123.

Selection rule at every stage (declared in advance): highest DEV_SEL multi-label macro-F1 (at the
DEV_SEL-best global threshold, protocol v2) of the restored best checkpoint; if two candidates are within 0.005, prefer the simpler one
(unweighted loss over weighted; E0 over E1/E2). DEV_CAL and official validation are not used for selection.
Upper budget: 12 full neural runs (4 cheap CharCNN + 8 Transformer).
"""
from __future__ import annotations

from .train import RunConfig

CHARCNN_BASE = dict(arch="charcnn", lr=2e-3, weight_decay=0.01, warmup_ratio=0.05, batch_size=64,
                    max_epochs=40, patience=6, dropout=0.4, bf16=False, max_len=400, eval_batch_size=256)
TRANSFORMER_BASE = dict(arch="transformer", lr=2e-5, weight_decay=0.01, warmup_ratio=0.06, batch_size=16,
                        max_epochs=8, patience=2, dropout=0.1, bf16=True, max_len=192, eval_batch_size=64)


def charcnn(pre="E0", pw="none", seed=42) -> RunConfig:
    return RunConfig(name=f"charcnn_{pre}_pw-{pw}_s{seed}", preprocessing=pre, pos_weight=pw, seed=seed,
                     **CHARCNN_BASE)


def transformer(key: str, pre="E0", pw="none", seed=42, lr=2e-5) -> RunConfig:
    lr_tag = "" if lr == 2e-5 else f"_lr{lr:g}"
    return RunConfig(name=f"{key}_{pre}_pw-{pw}{lr_tag}_s{seed}", hf_key=key, preprocessing=pre,
                     pos_weight=pw, seed=seed, **{**TRANSFORMER_BASE, "lr": lr})


# ------------------------------------------------------------------------------------------
# Mechanical application of the pre-declared selection rule (DEV_SEL only)
# ------------------------------------------------------------------------------------------
TIE_MARGIN = 0.005


def dev_sel_score(run_name: str) -> float:
    import json
    from . import p2config as C
    r = json.loads((C.METRICS / f"run__{run_name}.json").read_text(encoding="utf-8"))
    return float(r["dev_sel_final"]["ml_macro_f1_bestglobal"])


def select(candidates_simplest_first: list[str]) -> tuple[str, dict]:
    """Candidates must be listed from simplest to most complex. Returns the simplest candidate whose
    DEV_SEL score is within TIE_MARGIN of the best, plus all scores."""
    scores = {c: dev_sel_score(c) for c in candidates_simplest_first}
    best = max(scores.values())
    for c in candidates_simplest_first:
        if scores[c] >= best - TIE_MARGIN:
            return c, scores
    raise RuntimeError("no candidate")
