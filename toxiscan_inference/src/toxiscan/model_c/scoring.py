"""Raw scoring for Model C candidates (classical and neural), post-processing and the long-input policy.

Neural long-input policy (no silent truncation): a text whose encoding exceeds ``max_len`` (tokens incl. special
tokens for transformers; code points for CharCNN) is split into overlapping windows (stride = half a window), every
window is scored, and each output takes the MAXIMUM logit over windows. ``n_windows`` is returned so callers can
flag chunked inputs. Texts within the limit are encoded exactly as in training. The same scorer is used for
DEV_CAL calibration, official validation and the development predictor, so calibration matches deployment.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..model_b import classical as KB
from ..phase2 import postproc as pp
from . import cfg as C
from . import textprep as TP

KB_FAMILY = {"C1": "B1", "C2a": "B2a", "C2b": "B2b", "C3": "B3", "C4": "B4"}   # identical vectoriser + classifier specs


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ============================================================================ classical
class ClassicalScorer:
    kind, score_type = "classical", "log_odds"

    def __init__(self, pipes: dict, family: str, prep: str, emoji: str):
        self.pipes, self.family, self.prep, self.emoji = pipes, family, prep, emoji
        self.score_type = "margin" if KB.ALL_FAMILIES[KB_FAMILY[family]]["clf"] == "svm" else "log_odds"

    @classmethod
    def fit(cls, texts, yb, Ym, family: str, hp: dict, prep: str, emoji: str):
        X = np.array(TP.preprocess_many(texts, prep, emoji), dtype=object)
        pipes = {}
        for task, y in (("binary", yb), ("multilabel", Ym)):
            Cv, cw = hp[task]
            p = KB.build_pipeline(KB_FAMILY[family], Cv, cw, task)
            p.fit(X, y)
            pipes[task] = KB.strip(p)
        return cls(pipes, family, prep, emoji)

    def logits(self, texts):
        X = np.array(TP.preprocess_many([str(t) for t in texts], self.prep, self.emoji), dtype=object)
        kb = KB_FAMILY[self.family]
        return (np.asarray(KB.raw_scores(self.pipes["binary"], X, kb), float),
                np.asarray(KB.raw_scores(self.pipes["multilabel"], X, kb), float), np.ones(len(X), int))


# ============================================================================ neural
class NeuralScorer:
    kind, score_type = "neural", "logit"

    def __init__(self, ckpt_dir, device: str = "cpu", precision: str = "fp32", batch_size: int = 32,
                 weights_sha256: str | None = None, weights_path=None):
        import torch
        from safetensors.torch import load_file
        self.dir = Path(ckpt_dir)
        self.cfg = json.loads((self.dir / "model_config.json").read_text(encoding="utf-8"))
        assert self.cfg["labels"] == C.LABELS, "label order mismatch"
        w = Path(weights_path) if weights_path is not None else self.dir / "model.safetensors"
        if weights_sha256 is not None and sha256(w) != weights_sha256:
            raise ValueError("weights checksum mismatch - untrusted bundle")
        mc = self.cfg["model_config"]
        self.arch, self.max_len = self.cfg["arch"], int(self.cfg["max_len"])
        self.prep, self.emoji = self.cfg["prep"], self.cfg["emoji"]
        if self.arch == "transformer":
            from transformers import AutoTokenizer
            from ..model_b.neural import JointEncoder
            self.tok = AutoTokenizer.from_pretrained(self.dir / "tokenizer")
            self.model = JointEncoder.from_saved_config(mc["hf_key"], self.dir / "encoder_config", mc["dropout"], mc["n_labels"])
            self.pad_id = self.tok.pad_token_id
            _sp = self.tok("", add_special_tokens=True)["input_ids"]     # e.g. [<s>, </s>]
            self.n_special, self._pre, self._post = len(_sp), _sp[:1], _sp[1:]
        else:
            from ..phase2.models import CharCNN, CharVocab
            self.vocab = CharVocab.from_json((self.dir / "char_vocab.json").read_text(encoding="utf-8"))
            self.model = CharCNN(**{k: v for k, v in mc.items()})
            self.pad_id = 0
        self.model.load_state_dict(load_file(str(w)), strict=True)
        if device == "cuda":
            assert torch.cuda.is_available(), "CUDA requested but unavailable (no silent CPU fallback)"
        self.device, self.precision, self.bs, self._torch = device, precision, batch_size, torch
        self.model.to(device).eval()
        assert next(self.model.parameters()).device.type == device
        self.name = self.cfg.get("model_version", self.dir.name)

    def _windows(self, text: str) -> list[list[int]]:
        if self.arch == "transformer":
            ids = self.tok(text, add_special_tokens=False, truncation=False)["input_ids"]
            body = self.max_len - self.n_special
            if len(ids) <= body:
                return [self._pre + ids + self._post]
            step = body // 2
            starts = list(range(0, len(ids) - body + 1, step))
            if starts[-1] + body < len(ids):
                starts.append(len(ids) - body)
            return [self._pre + ids[s:s + body] + self._post for s in starts]
        ids = [self.vocab.stoi.get(c, 1) for c in self.vocab.normalise(text, self.vocab.lowercase)] or [1]
        if len(ids) <= self.max_len:
            return [ids]
        step = self.max_len // 2
        starts = list(range(0, len(ids) - self.max_len + 1, step))
        if starts[-1] + self.max_len < len(ids):
            starts.append(len(ids) - self.max_len)
        return [ids[s:s + self.max_len] for s in starts]

    def logits(self, texts):
        from ..model_b.training import predict_logits
        torch = self._torch
        texts = TP.preprocess_many([str(t) for t in texts], self.prep, self.emoji)
        wins, owner = [], []
        for i, t in enumerate(texts):
            w = self._windows(t)
            wins.extend(w)
            owner.extend([i] * len(w))
        owner = np.asarray(owner)
        torch.backends.cuda.matmul.allow_tf32 = False          # true fp32 unless bf16 is requested
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode():
            wb, wm = predict_logits(self.model, wins, self.pad_id, torch.device(self.device), self.bs, self.precision == "bf16")
        sb = np.full(len(texts), -np.inf)
        sm = np.full((len(texts), wm.shape[1]), -np.inf)
        np.maximum.at(sb, owner, wb.astype(np.float64))
        np.maximum.at(sm, owner, wm.astype(np.float64))
        return sb, sm, np.bincount(owner, minlength=len(texts))


# ============================================================================ post-processing
class Post:
    """Frozen calibrator + thresholds (K0: one shared policy; K1: per routed script)."""

    def __init__(self, res: dict):
        self.res = res
        self.policy = res.get("policy", "K0")
        self.parts = {k: _Part(v) for k, v in (res["per_script"].items() if self.policy == "K1" else [("all", res)])}

    def apply(self, sb, sm, route=None):
        pb, Pm = np.zeros(len(sb)), np.zeros_like(sm, dtype=float)
        db, Dm = np.zeros(len(sb), int), np.zeros_like(sm, dtype=int)
        groups = {"all": np.ones(len(sb), bool)} if self.policy == "K0" else {s: np.asarray(route) == s for s in C.SCRIPTS}
        for k, m in groups.items():
            if m.any():
                pb[m], Pm[m], db[m], Dm[m] = self.parts[k].apply(sb[m], sm[m])
        return pb, Pm, db, Dm


class _Part:
    def __init__(self, r):
        self.cal = pp.calibrator_from_dict(r["calibrator"])
        t = r["thresholds"]
        self.t_bin = float(t["binary_threshold"])
        self.t_ml = np.array([t["multilabel_thresholds"][l] for l in C.LABELS], float)

    def apply(self, sb, sm):
        pb, Pm = pp.apply_calibrator(self.cal, sb, sm)
        return pb, Pm, (pb >= self.t_bin).astype(int), (Pm >= self.t_ml[None, :]).astype(int)


def load_bundle_scorer(bundle_dir, device: str = "cpu", precision: str = "fp32"):
    """Trusted local Model C development bundle -> (scorer, Post, model_config). Classical joblib files are loaded only
    from inside artifacts/model_c (trusted local path); neural weights are checked against WEIGHTS_REFERENCE.json."""
    b = Path(bundle_dir).resolve()
    if C.MC.resolve() not in b.parents:
        raise ValueError(f"untrusted bundle location {b} (must be inside {C.MC})")
    cfg = json.loads((b / "model_config.json").read_text(encoding="utf-8"))
    if cfg["labels"] != C.LABELS:
        raise ValueError("label order mismatch")
    post = Post({**json.loads((b / "calibration.json").read_text(encoding="utf-8")),
                 "thresholds": json.loads((b / "thresholds.json").read_text(encoding="utf-8"))})
    if cfg["arch"] == "classical":
        import joblib
        pipes = {t: joblib.load(b / f"{t}.joblib") for t in ("binary", "multilabel")}
        return ClassicalScorer(pipes, cfg["family"], cfg["prep"], cfg["emoji"]), post, cfg
    ref = json.loads((b / "WEIGHTS_REFERENCE.json").read_text(encoding="utf-8"))
    return NeuralScorer(b, device, precision, weights_sha256=ref["sha256"], weights_path=C.ROOT / ref["weights"]), post, cfg
