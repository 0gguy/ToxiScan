"""Local DEVELOPMENT inference interface for Model B bundles (not the final deployment export).

    from toxiscan.model_b.inference import ToxiScanBDevelopmentPredictor
    p = ToxiScanBDevelopmentPredictor("artifacts/model_b/phase1/models/<bundle>", device="cpu")
    p.predict("তুমি কেমন আছ?")            # one dict
    p.predict(["...", "..."])               # list of dicts

Safety rules
* Bundles are loaded ONLY from inside the trusted project folder ``artifacts/model_b/phase1/models``.
  joblib/pickle files from anywhere else are refused (pickle can execute code).
* Neural weights are safetensors (no pickle).
* Output is advisory decision support for a human moderator, never an automatic sanction.

Input policy (documented, never silent)
* non-string -> status "invalid_type"; empty/whitespace -> "empty"; > 2,000 characters -> "too_long" (refused,
  not truncated); otherwise "ok".
* warnings: "no_bangla_script", "latin_script_present", "emoji_only", "contains_line_breaks",
  "truncated_to_model_max_length" (neural models: text beyond max_len tokens/characters is not seen).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from ..phase2.postproc import apply_calibrator, calibrator_from_dict
from . import mb_config as C
from . import unicode_prep as U

TRUSTED_ROOT = C.MODELS.resolve()
_BENG = re.compile(r"[ঀ-৿]")
_LATIN = re.compile(r"[A-Za-z]")
REVIEW_MARGIN = 0.10


class UntrustedBundleError(RuntimeError):
    pass


class ToxiScanBDevelopmentPredictor:
    def __init__(self, bundle_dir, device: str = "cpu"):
        self.dir = Path(bundle_dir).resolve()
        if TRUSTED_ROOT not in self.dir.parents:
            raise UntrustedBundleError(f"refusing to load a bundle outside {TRUSTED_ROOT}")
        self.cfg = json.loads((self.dir / "model_config.json").read_text(encoding="utf-8"))
        self.labels = self.cfg["labels"]
        if self.labels != C.LABELS:
            raise ValueError("label order mismatch")
        if self.cfg.get("text_input") != C.TEXT:
            raise ValueError("bundle is not a Model B (text_bangla) bundle")
        self.calibrator = calibrator_from_dict(json.loads((self.dir / "calibration.json").read_text(encoding="utf-8")))
        self.thr = json.loads((self.dir / "thresholds.json").read_text(encoding="utf-8"))
        self.t_bin = float(self.thr["binary_threshold"])
        self.t_ml = np.array([self.thr["multilabel_thresholds"][l] for l in self.labels], dtype=float)
        self.version = self.cfg["model_version"]
        self.arch = self.cfg["arch"]
        self.device = device
        if self.arch == "classical":
            import joblib
            self.models = {t: joblib.load(self.dir / f"{t}.joblib") for t in ("binary", "multilabel")}
            self.prep, self.emoji, self.max_len = self.cfg["preprocessing"], self.cfg["emoji"], None
        else:
            self._load_neural()

    def _load_neural(self):
        import torch
        from safetensors.torch import load_file

        from .neural import CharCNN, CharVocab, JointEncoder
        from .training import Encoder, RunConfig
        rc = RunConfig(**self.cfg["train_config"])
        if self.arch == "charcnn":
            vocab = CharVocab.from_json((self.dir / "char_vocab.json").read_text(encoding="utf-8"))
            self.model = CharCNN(**self.cfg["model_config"])
            self.encoder = Encoder(rc, vocab=vocab)
        else:
            from transformers import AutoTokenizer
            mc = self.cfg["model_config"]
            self.model = JointEncoder.from_saved_config(mc["hf_key"], self.dir / "encoder_config", mc["dropout"], mc["n_labels"])
            self.encoder = Encoder(rc, tokenizer=AutoTokenizer.from_pretrained(self.dir / "tokenizer"))
        self.model.load_state_dict(load_file(str(self.dir / "model.safetensors")), strict=True)
        self.model.to(self.device).eval()
        self.prep, self.emoji, self.max_len = rc.prep, rc.emoji, rc.max_len
        self._torch = torch
        self._rc = rc

    # ------------------------------------------------------------------------------------------
    def raw_scores(self, texts):
        texts = list(texts)
        if self.arch == "classical":
            from .classical import raw_scores
            X = U.preprocess_many(texts, self.prep, self.emoji)
            fam = self.cfg["family"]
            return (np.asarray(raw_scores(self.models["binary"], X, fam), float),
                    np.asarray(raw_scores(self.models["multilabel"], X, fam), float))
        from .training import predict_logits
        seqs = self.encoder.encode(texts)
        dev = self._torch.device(self.device)
        amp = dev.type == "cuda" and self._rc.bf16 and self.arch == "transformer"
        return predict_logits(self.model, seqs, self.encoder.pad_id, dev, 64, amp)

    def predict_proba(self, texts):
        sb, sm = self.raw_scores(texts)
        return apply_calibrator(self.calibrator, sb, sm)

    def decide(self, pb, Pm):
        return (np.asarray(pb) >= self.t_bin).astype(int), (np.asarray(Pm) >= self.t_ml[None, :]).astype(int)

    @staticmethod
    def disagreement(bin_dec: int, cat_dec) -> str | None:
        if bin_dec == 0 and int(np.sum(cat_dec)) > 0:
            return "binary_non_toxic_but_categories_predicted"
        if bin_dec == 1 and int(np.sum(cat_dec)) == 0:
            return "binary_toxic_but_no_category_above_threshold"
        return None

    def _status(self, t):
        if not isinstance(t, str):
            return "invalid_type", []
        if not t.strip():
            return "empty", []
        if len(t) > C.MAX_INPUT_CHARS:
            return "too_long", []
        w = []
        if not _BENG.search(t):
            w.append("no_bangla_script")
        if _LATIN.search(t):
            w.append("latin_script_present")
        if U.has_emoji(t) and not U.remove_emoji(t).strip():
            w.append("emoji_only")
        if "\n" in t or "\r" in t:
            w.append("contains_line_breaks")
        if self.arch != "classical" and self.encoder.n_truncated([t]) > 0:
            w.append("truncated_to_model_max_length")
        return "ok", w

    def predict(self, texts):
        single = isinstance(texts, str) or not isinstance(texts, (list, tuple))
        items = [texts] if single else list(texts)
        out, ok = [], []
        for i, t in enumerate(items):
            st, warn = self._status(t)
            rec = {"input_status": st, "warnings": warn, "model_version": self.version,
                   "policy": "advisory_only", "binary_probability": None, "binary_decision": None,
                   "category_probabilities": None, "category_decisions": None, "disagreement": None,
                   "human_review_recommended": st == "too_long", "review_reasons": [],
                   "note": "Decision support for a human moderator; never an automatic removal, ban or sanction."}
            if st == "too_long":
                rec["review_reasons"] = [f"input exceeds {C.MAX_INPUT_CHARS} characters; not scored"]
            out.append(rec)
            if st == "ok":
                ok.append(i)
        if ok:
            pb, Pm = self.predict_proba([items[i] for i in ok])
            db, Dm = self.decide(pb, Pm)
            for k, i in enumerate(ok):
                rec = out[i]
                dis = self.disagreement(int(db[k]), Dm[k])
                reasons = []
                if db[k] == 1:
                    reasons.append("predicted_toxic")
                if abs(pb[k] - self.t_bin) <= REVIEW_MARGIN:
                    reasons.append("probability_near_threshold")
                if dis:
                    reasons.append(dis)
                if rec["warnings"]:
                    reasons.append("input_warnings")
                rec.update({"binary_probability": float(pb[k]), "binary_decision": int(db[k]),
                            "binary_threshold": self.t_bin,
                            "category_probabilities": {l: float(Pm[k, j]) for j, l in enumerate(self.labels)},
                            "category_decisions": {l: int(Dm[k, j]) for j, l in enumerate(self.labels)},
                            "category_thresholds": {l: float(self.t_ml[j]) for j, l in enumerate(self.labels)},
                            "disagreement": dis, "human_review_recommended": bool(reasons), "review_reasons": reasons})
        return out[0] if single else out
