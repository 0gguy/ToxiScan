"""Uniform, cached probability scoring for every Phase 3 candidate.

Each scorer returns *calibrated* probabilities (binary vector, n x 9 label matrix) and exposes its frozen
thresholds. XLM-R runs in float32 (review correction E): GPU float32 for development speed, CPU float32
for the final test.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..phase2.inference import ToxiScanPredictor
from ..phase2.postproc import apply_calibrator, calibrator_from_dict
from . import p3config as C


class Scorer:
    name: str
    t_bin: float
    t_ml: np.ndarray

    def __init__(self):
        self._cache: dict[str, tuple[float, np.ndarray]] = {}

    def _compute(self, texts: list[str]):
        raise NotImplementedError

    def proba(self, texts) -> tuple[np.ndarray, np.ndarray]:
        texts = list(texts)
        todo = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if todo:
            pb, Pm = self._compute(todo)
            for t, b, m in zip(todo, pb, Pm):
                self._cache[t] = (float(b), np.asarray(m, float))
        pb = np.array([self._cache[t][0] for t in texts])
        Pm = np.vstack([self._cache[t][1] for t in texts]) if texts else np.zeros((0, len(C.LABELS)))
        return pb, Pm

    def decide(self, pb, Pm):
        return (np.asarray(pb) >= self.t_bin).astype(int), (np.asarray(Pm) >= self.t_ml[None, :]).astype(int)


class P2BundleScorer(Scorer):
    """A frozen Phase 2 bundle (classical or neural). ``device`` only matters for neural bundles."""

    def __init__(self, bundle: str | Path, device: str = "cpu", fp32: bool = True):
        super().__init__()
        self.p = ToxiScanPredictor(bundle, device=device)
        self.name = Path(bundle).name
        self.t_bin, self.t_ml = self.p.t_bin, self.p.t_ml
        self.device, self.fp32 = device, fp32
        if self.p.arch != "classical":
            assert next(self.p.model.parameters()).device.type == device.split(":")[0]

    def _compute(self, texts):
        if self.p.arch == "classical":
            return self.p.predict_proba(texts)
        import torch

        from ..phase2.train import predict_logits
        seqs = self.p.encoder.encode(texts)
        lb, lm = predict_logits(self.p.model, seqs, self.p.encoder.pad_id, torch.device(self.device), 64,
                                bf16=not self.fp32)
        return apply_calibrator(self.p.calibrator, lb, lm)


class NormalisedScorer(Scorer):
    """Frozen model applied to normaliser output (inference-only normalisation: conditions C / D)."""

    def __init__(self, base: Scorer, normaliser, name=None):
        super().__init__()
        self.base, self.norm = base, normaliser
        self.name = name or f"{base.name}+{normaliser.mode}"
        self.t_bin, self.t_ml = base.t_bin, base.t_ml

    def _compute(self, texts):
        return self.base.proba(self.norm.many(texts))


class P3ClassicalScorer(Scorer):
    """Phase 3 classical bundle (B3n / B3aug): optional built-in normaliser + Platt calibration."""

    def __init__(self, bundle: str | Path):
        super().__init__()
        import joblib

        from ..phase2.classical import raw_scores
        from .dictionary import load as load_dict
        from .normalise import Normaliser
        self.dir = Path(bundle)
        self.cfg = json.loads((self.dir / "model_config.json").read_text(encoding="utf-8"))
        assert self.cfg["labels"] == C.LABELS
        self.models = {t: joblib.load(self.dir / f"{t}.joblib") for t in ("binary", "multilabel")}
        self.cal = calibrator_from_dict(json.loads((self.dir / "calibration.json").read_text(encoding="utf-8")))
        thr = json.loads((self.dir / "thresholds.json").read_text(encoding="utf-8"))
        self.t_bin = float(thr["binary_threshold"])
        self.t_ml = np.array([thr["multilabel_thresholds"][l] for l in C.LABELS])
        nm = self.cfg.get("normaliser")
        self.norm = (Normaliser(load_dict(self.dir / nm["dictionary_file"]), nm["mode"]) if nm else None)
        self.name = self.dir.name
        self._raw = raw_scores

    def _compute(self, texts):
        if self.norm is not None:
            texts = self.norm.many(texts)
        fam = self.cfg["family"]
        sb, _ = self._raw(self.models["binary"], list(texts), fam)
        sm, _ = self._raw(self.models["multilabel"], list(texts), fam)
        return apply_calibrator(self.cal, np.asarray(sb, float), np.asarray(sm, float))


class EnsembleScorer(Scorer):
    def __init__(self, a: Scorer, b: Scorer, cfg: dict, name="ENS"):
        super().__init__()
        self.a, self.b, self.cfg, self.name = a, b, cfg, name
        self.t_bin = float(cfg["thresholds"]["binary_threshold"])
        self.t_ml = np.array([cfg["thresholds"]["multilabel_thresholds"][l] for l in C.LABELS])

    def _compute(self, texts):
        pa, Pa = self.a.proba(texts)
        pb, Pb = self.b.proba(texts)
        ab, am = self.cfg["alpha_binary"], self.cfg["alpha_multilabel"]
        return ab * pa + (1 - ab) * pb, am * Pa + (1 - am) * Pb
