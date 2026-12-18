"""Prompt 2 development machinery: scorers (classical / neural, any device & precision), DEV_CAL post-processing,
matched-cohort robustness (A/B/C/D) and helpers shared by the dev, validation and export stages.

Neural inputs always pass through the run's own preprocessing (P2 / PO + emoji policy) inside ``Encoder``;
perturbation and normalisation operate on P1 (NFC) text BEFORE that, exactly as a deployment would.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ...phase2 import postproc as pp
from ...phase3 import robust as R
from .. import classical as K
from .. import mb_config as C1
from .. import unicode_prep as U
from . import cfg as C
from . import train2

B2B_SPEC = {"family": "B2b", "prep": "P1", "emoji": "E2",
            "binary": (16.0, None), "multilabel": (16.0, "balanced")}         # Prompt 1 selected config (MB-DEC-1/2, grid)
B3_SPEC = {"family": "B3", "prep": "P1", "emoji": "E2", "binary": (16.0, "balanced"), "multilabel": (4.0, "balanced")}


def _h(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


# ============================================================================== scorers
class ClassicalScorer:
    kind = "classical"

    def __init__(self, pipes: dict, spec: dict, name: str):
        self.pipes, self.spec, self.name = pipes, spec, name
        self.score_type = "log_odds"

    @classmethod
    def fit(cls, df: pd.DataFrame, spec=B2B_SPEC, name="B2b_fit", texts=None):
        d = df if texts is None else df.assign(**{C1.TEXT: list(texts)})
        pipes = {t: K.fit_full(d, spec["family"], t, *spec[t], spec["prep"], spec["emoji"])[0] for t in ("binary", "multilabel")}
        return cls(pipes, spec, name)

    def logits(self, texts):
        X = np.array(U.preprocess_many([str(t) for t in texts], self.spec["prep"], self.spec["emoji"]), dtype=object)
        return (np.asarray(K.raw_scores(self.pipes["binary"], X, self.spec["family"]), float),
                np.asarray(K.raw_scores(self.pipes["multilabel"], X, self.spec["family"]), float))


class NeuralScorer:
    kind = "neural"
    score_type = "logit"

    def __init__(self, bundle_dir, device="cuda", precision="fp32", batch_size=64):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        from .. import training as T
        from ..neural import JointEncoder
        train2._patch()                                    # PO preprocessing available to Encoder
        self.dir = Path(bundle_dir)
        self.cfg = json.loads((self.dir / "model_config.json").read_text(encoding="utf-8"))
        assert self.cfg["labels"] == C1.LABELS and self.cfg["text_input"] == C1.TEXT
        rc = T.RunConfig(**self.cfg["train_config"])
        mc = self.cfg["model_config"]
        self.model = JointEncoder.from_saved_config(mc["hf_key"], self.dir / "encoder_config", mc["dropout"], mc["n_labels"])
        self.model.load_state_dict(load_file(str(self.dir / "model.safetensors")), strict=True)
        self.device, self.precision, self.bs = device, precision, batch_size
        if device == "cuda":
            assert torch.cuda.is_available(), "CUDA requested but unavailable (no silent CPU fallback)"
        self.model.to(device).eval()
        assert next(self.model.parameters()).device.type == device
        self.encoder = T.Encoder(rc, tokenizer=AutoTokenizer.from_pretrained(self.dir / "tokenizer"))
        self.rc, self._T, self._torch = rc, T, torch
        self.name = self.cfg.get("model_version", self.dir.name)
        self._cache: dict[str, tuple] = {}

    def logits(self, texts):
        texts = [str(t) for t in texts]
        keys = [_h(t) for t in texts]
        todo = [i for i, k in enumerate(keys) if k not in self._cache]
        if todo:
            uniq = list(dict.fromkeys(texts[i] for i in todo))
            seqs = self.encoder.encode(uniq)
            dev = self._torch.device(self.device)
            amp = self.precision == "bf16"
            self._torch.backends.cuda.matmul.allow_tf32 = False      # true fp32 unless bf16 is requested
            self._torch.backends.cudnn.allow_tf32 = False
            with self._torch.inference_mode():
                sb, sm = self._T.predict_logits(self.model, seqs, self.encoder.pad_id, dev, self.bs, amp)
            for t, b, m in zip(uniq, sb, sm):
                self._cache[_h(t)] = (float(b), np.asarray(m, float))
        sb = np.array([self._cache[k][0] for k in keys])
        sm = np.stack([self._cache[k][1] for k in keys]) if keys else np.zeros((0, len(C1.LABELS)))
        return sb, sm


# ============================================================================== post-processing
class Post:
    """DEV_CAL-fitted calibrator + thresholds (frozen)."""

    def __init__(self, res: dict):
        self.res = res
        self.cal = pp.calibrator_from_dict(res["calibrator"])
        t = res["thresholds"]
        self.t_bin = float(t["binary_threshold"])
        self.t_ml = np.array([t["multilabel_thresholds"][l] for l in C1.LABELS], float)

    @classmethod
    def fit(cls, scorer, dc: pd.DataFrame, texts=None):
        sb, sm = scorer.logits(dc[C1.TEXT] if texts is None else texts)
        method = "temperature" if scorer.kind == "neural" else "platt"
        res = pp.assess_and_fit(sb, dc[C1.BINARY].values, sm, dc[C1.LABELS].values, pp.calibration_parts(dc), method,
                                scorer.score_type)
        return cls(res)

    def apply(self, sb, sm):
        pb, Pm = pp.apply_calibrator(self.cal, sb, sm)
        return pb, Pm, (pb >= self.t_bin).astype(int), (Pm >= self.t_ml[None, :]).astype(int)


def predict(scorer, post: Post, texts):
    return post.apply(*scorer.logits(texts))


def metrics(df: pd.DataFrame, out) -> dict:
    pb, Pm, db, Dm = out
    return R.full_metrics(df[C1.BINARY].values, df[C1.LABELS].values, pb, Pm, db, Dm)


# ============================================================================== robustness on matched cohorts
def _rob(fa, fb, fc=None, fd=None) -> dict:
    out = {}
    for key, pre in (("ml_macro_f1", "ml_"), ("binary_macro_f1", "bin_")):
        r = R.robustness(fa[key], fb[key], None if fc is None else fc[key], None if fd is None else fd[key])
        out.update({pre + k: v for k, v in r.items()})
    return out


def robustness_table(model_name, scorer, post, base_df, pert: pd.DataFrame, normalisers: dict | None = None,
                     min_n: int = 30) -> tuple[pd.DataFrame, dict]:
    """pert: generator output (condition, pair_id, original, perturbed, status). normalisers: {"N1": fn, ...}
    mapping list[str] -> list[str]. Returns one row per (condition, normaliser) on the matched eligible cohort."""
    lab = base_df.set_index("pair_id")
    rows, raw = [], {}
    for cond, g in pert.groupby("condition", sort=False):
        g = g[g.status != "unchanged"]
        n = len(g)
        row0 = {"model": model_name, "condition": cond, "n_eligible": n, "n_total": int((pert.condition == cond).sum())}
        if n < min_n:
            rows.append({**row0, "normaliser": "none", "estimable": False})
            continue
        sub = lab.loc[g.pair_id].reset_index()
        A = predict(scorer, post, g.original)
        B = predict(scorer, post, g.perturbed)
        fa, fb = metrics(sub, A), metrics(sub, B)
        ch = R.change_metrics(sub[C1.BINARY].values, A[0], B[0], A[2], B[2], A[3], B[3], sub[C1.LABELS].values)
        rb = _rob(fa, fb)
        raw[(cond, "none")] = {"pair_id": list(g.pair_id), "A": A, "B": B}
        rows.append({**row0, "normaliser": "none", "estimable": True,
                     **{f"A_{k}": fa[k] for k in ("binary_macro_f1", "ml_macro_f1", "binary_ece")},
                     **{f"B_{k}": fb[k] for k in ("binary_macro_f1", "ml_macro_f1", "binary_ece")},
                     **rb, **ch})
        for nname, fn in (normalisers or {}).items():
            Cn = predict(scorer, post, fn(list(g.original)))
            Dn = predict(scorer, post, fn(list(g.perturbed)))
            fc, fd = metrics(sub, Cn), metrics(sub, Dn)
            raw[(cond, nname)] = {"pair_id": list(g.pair_id), "A": A, "B": B, "C": Cn, "D": Dn}
            rows.append({**row0, "normaliser": nname, "estimable": True,
                         **{f"A_{k}": fa[k] for k in ("binary_macro_f1", "ml_macro_f1")},
                         **{f"B_{k}": fb[k] for k in ("binary_macro_f1", "ml_macro_f1")},
                         **{f"C_{k}": fc[k] for k in ("binary_macro_f1", "ml_macro_f1")},
                         **{f"D_{k}": fd[k] for k in ("binary_macro_f1", "ml_macro_f1")},
                         **_rob(fa, fb, fc, fd)})
    return pd.DataFrame(rows), raw


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t0
