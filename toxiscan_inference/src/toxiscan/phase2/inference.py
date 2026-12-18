"""Local inference interface for saved Model A bundles (preparation for later Django use).

    from toxiscan.phase2.inference import ToxiScanPredictor
    p = ToxiScanPredictor("artifacts/phase2/models/<bundle>")
    p.predict("Tumi amar best friend")

Returns, per comment: binary toxicity probability (calibrated) and decision, nine category
probabilities and decisions, the model version, and any binary/category disagreement.
Raw calibrated outputs are always returned unchanged; no reconciliation rule is applied
(the disagreement is flagged for a human moderator instead).
The input text is not normalised beyond the model's own documented preprocessing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import p2config as C
from .postproc import apply_calibrator, calibrator_from_dict


class ToxiScanPredictor:
    def __init__(self, bundle_dir, device: str = "cpu"):
        self.dir = Path(bundle_dir)
        self.cfg = json.loads((self.dir / "model_config.json").read_text(encoding="utf-8"))
        self.labels = self.cfg["labels"]
        assert self.labels == C.LABELS, "label order mismatch"
        self.calibrator = calibrator_from_dict(json.loads((self.dir / "calibration.json").read_text(encoding="utf-8")))
        self.thr = json.loads((self.dir / "thresholds.json").read_text(encoding="utf-8"))
        self.t_bin = float(self.thr["binary_threshold"])
        self.t_ml = np.array([self.thr["multilabel_thresholds"][l] for l in self.labels])
        self.version = self.cfg["model_version"]
        self.arch = self.cfg["arch"]
        self.device = device
        if self.arch == "classical":
            import joblib
            self.models = {t: joblib.load(self.dir / f"{t}.joblib") for t in ("binary", "multilabel")}
        else:
            self._load_neural()

    # --------------------------------------------------------------------------------------
    def _load_neural(self):
        import torch
        from safetensors.torch import load_file

        from .models import CharCNN, CharVocab, JointTransformer
        from .train import Encoder, RunConfig
        tc = self.cfg["train_config"]
        rc = RunConfig(**tc)
        if self.arch == "charcnn":
            vocab = CharVocab.from_json((self.dir / "char_vocab.json").read_text(encoding="utf-8"))
            mc = dict(self.cfg["model_config"])
            self.model = CharCNN(**mc)
            self.encoder = Encoder(rc, vocab=vocab)
        else:
            from transformers import AutoConfig, AutoModel, AutoTokenizer
            mc = self.cfg["model_config"]
            enc_cfg = AutoConfig.from_pretrained(self.dir / "encoder_config")
            encoder = AutoModel.from_config(enc_cfg, add_pooling_layer=False)
            self.model = JointTransformer(mc["hf_id"], mc["revision"], mc["dropout"], mc["n_labels"], encoder=encoder)
            tok = AutoTokenizer.from_pretrained(self.dir / "tokenizer")
            self.encoder = Encoder(rc, tokenizer=tok)
        state = load_file(str(self.dir / "model.safetensors"))
        self.model.load_state_dict(state, strict=True)       # raises on any missing / unexpected key
        self.model.to(self.device).eval()
        self._torch = torch

    # --------------------------------------------------------------------------------------
    def raw_scores(self, texts: list[str]):
        """Uncalibrated scores: neural logits, LR log-odds or SVM margins."""
        if self.arch == "classical":
            from .classical import raw_scores
            fam = self.cfg["family"]
            sb, _ = raw_scores(self.models["binary"], list(texts), fam)
            sm, _ = raw_scores(self.models["multilabel"], list(texts), fam)
            return np.asarray(sb, float), np.asarray(sm, float)
        from .train import predict_logits
        seqs = self.encoder.encode(list(texts))
        dev = self._torch.device(self.device)
        use_amp = dev.type == "cuda" and self.cfg["train_config"].get("bf16", False) and self.arch == "transformer"
        return predict_logits(self.model, seqs, self.encoder.pad_id, dev, 64, use_amp)

    def predict_proba(self, texts: list[str]):
        sb, sm = self.raw_scores(texts)
        return apply_calibrator(self.calibrator, sb, sm)

    def decide(self, pb, Pm):
        return (np.asarray(pb) >= self.t_bin).astype(int), (np.asarray(Pm) >= self.t_ml[None, :]).astype(int)

    @staticmethod
    def disagreement(bin_dec: int, cat_dec) -> str | None:
        if bin_dec == 0 and np.sum(cat_dec) > 0:
            return "binary_non_toxic_but_categories_predicted"
        if bin_dec == 1 and np.sum(cat_dec) == 0:
            return "binary_toxic_but_no_category_above_threshold"
        return None

    def predict(self, texts):
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        for t in texts:
            if not isinstance(t, str):
                raise TypeError(f"input must be a string, got {type(t).__name__}")
        valid = [i for i, t in enumerate(texts) if t.strip()]
        out = [None] * len(texts)
        for i, t in enumerate(texts):
            if i not in valid:
                out[i] = {"input_text": t, "status": "empty_input", "model_version": self.version,
                          "binary_probability": None, "binary_decision": None,
                          "category_probabilities": None, "category_decisions": None, "disagreement": None}
        if valid:
            pb, Pm = self.predict_proba([texts[i] for i in valid])
            db, Dm = self.decide(pb, Pm)
            for k, i in enumerate(valid):
                out[i] = {"input_text": texts[i], "status": "ok", "model_version": self.version,
                          "binary_probability": float(pb[k]), "binary_decision": int(db[k]),
                          "binary_threshold": self.t_bin,
                          "category_probabilities": {l: float(Pm[k, j]) for j, l in enumerate(self.labels)},
                          "category_decisions": {l: int(Dm[k, j]) for j, l in enumerate(self.labels)},
                          "disagreement": self.disagreement(int(db[k]), Dm[k]),
                          "note": "Decision support for a human moderator; not an automatic sanction."}
        return out[0] if single else out
