"""ToxiScan Model B - offline CPU inference interface (Prompt 2 export, PROVISIONAL).

    from toxiscan.model_b.phase2.export_runtime import ToxiScanB
    model = ToxiScanB()                       # loads artifacts/model_b/phase2/export/modelB_v1 (pinned manifest)
    model.predict("তুমি একটা ফালতু")          # -> dict (JSON-serialisable, Model A-compatible structure)
    model.predict(["...", "..."])             # -> list of dicts

Design rules
* Advisory only. Output never triggers a sanction; a human moderator decides.
* DECISION path = the frozen model on the original Bangla-script text. The N1 spelling-normalised path is
  INFORMATIONAL (normalisation was not adopted as primary on development data).
* Trusted artifacts only: bundle inside the project export folder, every file matching the manifest checksums,
  and the manifest hash pinned in this module. No network access (HF_HUB_OFFLINE=1, local files only).
* Inputs > 2,000 characters are refused (no truncation). Transformer inputs > 128 tokens are CHUNKED into
  overlapping 128-token windows (stride 64); calibrated probabilities are max-pooled; a warning is attached.
* Inputs without Bangla script get status "unsupported_script" and no prediction (Banglish -> Model A).
* Licence: BanglaBERT weights are CC BY-NC-SA 4.0 - non-commercial academic use only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

EXPORT_ROOT = Path(__file__).resolve().parents[4] / "artifacts" / "model_b" / "phase2" / "export"
DEFAULT_BUNDLE = EXPORT_ROOT / "modelB_v1"
PINNED_MANIFEST_SHA256 = {
    "modelB_v1": "111194dc4e954c4cc755b591601ec700bc9ecc233590300d614f7a82eb0e5bd0",
    "modelB_v1_fallback_classical": "d739a5def7cc2542f4994610f7ca3bbfc00032e9dee5206d5a68717fd7c9b8b2",
    "modelB_v1_fallback_xlmr": "bb6557a81d8fcbc05c057490286125d5aeb339a1efd42e50c58c8c47a5b27f17",
}   # written by the export stage (scripts/model_b_phase2.py export)
EXPORT_VERSION = "modelB-export-1.0"
MAX_CHARS = 2000
WINDOW, STRIDE = 128, 64
REVIEW_BAND = 0.10
POLICY = "advisory_only: no automatic removal, ban or sanction; a human moderator decides"
_BANGLA = re.compile(r"[ঀ-৿]")
_LATIN = re.compile(r"[A-Za-z]")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class UntrustedArtifactError(RuntimeError):
    pass


class ToxiScanB:
    def __init__(self, bundle_dir: str | Path | None = None, pinned_manifest_sha256: str | None = None):
        d = Path(bundle_dir or DEFAULT_BUNDLE).resolve()
        if EXPORT_ROOT.resolve() not in d.parents:
            raise UntrustedArtifactError(f"bundle must be inside {EXPORT_ROOT}; refusing {d}")
        man_p = d / "manifest.json"
        pin = pinned_manifest_sha256 or PINNED_MANIFEST_SHA256.get(d.name)
        if not pin or _sha(man_p) != pin:
            raise UntrustedArtifactError("manifest.json does not match the pinned checksum")
        self.manifest = json.loads(man_p.read_text(encoding="utf-8"))
        for rel, h in self.manifest["files"].items():
            p = (d / rel).resolve()
            if d not in p.parents or _sha(p) != h:
                raise UntrustedArtifactError(f"checksum mismatch or path escape: {rel}")
        self.dir, self.labels = d, list(self.manifest["labels"])
        cfg = json.loads((d / "model" / "model_config.json").read_text(encoding="utf-8"))
        self.arch = cfg["arch"]
        from ...phase2.postproc import calibrator_from_dict
        self.cal = calibrator_from_dict(json.loads((d / "model" / "calibration.json").read_text(encoding="utf-8")))
        thr = json.loads((d / "model" / "thresholds.json").read_text(encoding="utf-8"))
        self.t_bin = float(thr["binary_threshold"])
        self.t_ml = np.array([thr["multilabel_thresholds"][l] for l in self.labels], float)
        if self.arch == "classical":
            import joblib
            from .. import unicode_prep as U
            self._U = U
            self.pipes = {t: joblib.load(d / "model" / f"{t}.joblib") for t in ("binary", "multilabel")}
            self.prep, self.emoji, self.family = cfg["preprocessing"], cfg["emoji"], cfg["family"]
        else:
            self._load_transformer(d / "model", cfg)
        from .spelldict import SpellDict
        nd = json.loads((d / "normaliser" / "dictionary.json").read_text(encoding="utf-8"))
        self.normaliser = SpellDict({}, nd["mapping"], [], nd["clusters"], nd["meta"])
        self.version = self.manifest["model_version"]
        self.versions = {"export_version": EXPORT_VERSION, "model_version": self.version, "candidate": self.manifest["candidate"],
                         "normaliser": "N1 (advisory)", "manifest_sha256": pin}
        self.thresholds = {"binary": self.t_bin, "categories": dict(zip(self.labels, map(float, self.t_ml)))}

    def _load_transformer(self, m, cfg):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        from ..neural import JointEncoder
        from . import prep2
        torch.backends.cuda.matmul.allow_tf32 = False
        mc = cfg["model_config"]
        self.model = JointEncoder.from_saved_config(mc["hf_key"], m / "encoder_config", mc["dropout"], mc["n_labels"])
        self.model.load_state_dict(load_file(str(m / "model.safetensors")), strict=True)
        self.model.to("cpu").eval().float()
        self.tok = AutoTokenizer.from_pretrained(m / "tokenizer", local_files_only=True)
        tc = cfg["train_config"]
        self.prep, self.emoji, self._prep2, self._torch = tc["prep"], tc["emoji"], prep2, torch

    # ------------------------------------------------------------------ scoring
    def _windows(self, text):
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        n = WINDOW - 2
        if len(ids) <= n:
            return [ids], False
        starts = list(range(0, len(ids) - n + STRIDE, STRIDE))
        return [ids[s:s + n] for s in starts if s < len(ids)], True

    def _proba(self, texts):
        from ...phase2.postproc import apply_calibrator
        if self.arch == "classical":
            from ..classical import raw_scores
            X = np.array(self._U.preprocess_many(texts, self.prep, self.emoji), dtype=object)
            sb = np.asarray(raw_scores(self.pipes["binary"], X, self.family), float)
            sm = np.asarray(raw_scores(self.pipes["multilabel"], X, self.family), float)
            pb, pm = apply_calibrator(self.cal, sb, sm)
            return pb, pm, [False] * len(texts)
        from ..training import predict_logits
        pre = self._prep2.preprocess_many(texts, self.prep, self.emoji)
        seqs, owner, chunked = [], [], []
        for i, t in enumerate(pre):
            ws, c = self._windows(t)
            chunked.append(c)
            for w in ws:
                seqs.append([self.tok.cls_token_id] + w + [self.tok.sep_token_id])
                owner.append(i)
        with self._torch.inference_mode():
            sb, sm = predict_logits(self.model, seqs, self.tok.pad_token_id, self._torch.device("cpu"), 32, False)
        wb, wm = apply_calibrator(self.cal, sb, sm)
        owner = np.array(owner)
        pb = np.array([wb[owner == i].max() for i in range(len(texts))])
        pm = np.stack([wm[owner == i].max(0) for i in range(len(texts))])
        return pb, pm, chunked

    # ------------------------------------------------------------------ API
    @staticmethod
    def check_input(text):
        if not isinstance(text, str):
            return "invalid_type", [f"expected str, got {type(text).__name__}"]
        if not text.strip():
            return "empty", ["empty or whitespace-only input"]
        if len(text) > MAX_CHARS:
            return "too_long", [f"{len(text)} characters > {MAX_CHARS}; not scored (no truncation)"]
        if not _BANGLA.search(text):
            return "unsupported_script", ["unsupported_script: no Bangla script; route romanised Banglish to Model A"]
        warn = []
        if _LATIN.search(text):
            warn.append("latin_script_present")
        if any(unicodedata.category(c) == "So" for c in text):
            warn.append("contains emoji/symbols")
        if "\n" in text or "\r" in text:
            warn.append("contains_line_breaks")
        return "ok", warn

    def _path(self, pb, pm):
        return {"probability_toxic": float(pb), "is_toxic": int(pb >= self.t_bin),
                "category_probabilities": {l: float(p) for l, p in zip(self.labels, pm)},
                "category_decisions": {l: int(p >= t) for l, p, t in zip(self.labels, pm, self.t_ml)}}

    def _empty(self, text, status, warn):
        return {"input_status": status, "status": status, "warnings": warn, "original_text": text if isinstance(text, str) else None,
                "normalised_text": None, "applied_changes": [], "raw": None, "normalised_path": None, "binary": None,
                "categories": None, "delta_due_to_normalisation": None, "disagreement_flag": None, "decision_change_flag": None,
                "human_review": {"recommended": status not in ("empty",), "reasons": [status]},
                "versions": self.versions, "thresholds": self.thresholds, "policy": POLICY}

    def predict_batch(self, texts):
        texts = list(texts)
        checks = [self.check_input(t) for t in texts]
        out = [self._empty(t, s, w) if s != "ok" else None for t, (s, w) in zip(texts, checks)]
        ok = [i for i, (s, _) in enumerate(checks) if s == "ok"]
        if ok:
            orig = [texts[i] for i in ok]
            norm = [self.normaliser.normalise(t, "N1") for t in orig]
            pb, pm, ch = self._proba(orig)
            nb, nm = pb.copy(), pm.copy()
            changed = [j for j, n in enumerate(norm) if n["n_changes"] > 0]   # advisory pass only where N1 changes text
            if changed:
                cb, cm, _ = self._proba([norm[j]["normalised"] for j in changed])
                nb[changed], nm[changed] = cb, cm
            for j, i in enumerate(ok):
                raw, npth = self._path(pb[j], pm[j]), self._path(nb[j], nm[j])
                n_cat = sum(raw["category_decisions"].values())
                dis = (raw["is_toxic"] == 1 and n_cat == 0) or (raw["is_toxic"] == 0 and n_cat > 0)
                change = raw["is_toxic"] != npth["is_toxic"] or raw["category_decisions"] != npth["category_decisions"]
                warn = list(checks[i][1]) + (["chunked_input: >128 tokens scored as overlapping windows (max-pooled)"] if ch[j] else [])
                reasons = []
                if abs(raw["probability_toxic"] - self.t_bin) < REVIEW_BAND:
                    reasons.append("probability close to the decision threshold")
                if dis:
                    reasons.append("binary decision and category decisions disagree")
                if change:
                    reasons.append("spelling normalisation changes the decision")
                if raw["category_decisions"].get("Threat-based"):
                    reasons.append("threat category predicted (high severity)")
                if ch[j]:
                    reasons.append("long input scored in chunks")
                out[i] = {"input_status": "ok", "status": "ok", "warnings": warn, "original_text": texts[i],
                          "normalised_text": norm[j]["normalised"],
                          "applied_changes": [{k: c[k] for k in ("start", "from", "to", "step")} for c in norm[j]["changes"]],
                          "raw": raw, "normalised_path": npth,
                          "binary": {"is_toxic": raw["is_toxic"], "probability_toxic": raw["probability_toxic"]},
                          "categories": {l: {"probability": raw["category_probabilities"][l], "decision": raw["category_decisions"][l]}
                                         for l in self.labels},
                          "delta_due_to_normalisation": {
                              "probability_toxic": npth["probability_toxic"] - raw["probability_toxic"],
                              "categories": {l: npth["category_probabilities"][l] - raw["category_probabilities"][l] for l in self.labels}},
                          "disagreement_flag": bool(dis), "decision_change_flag": bool(change),
                          "human_review": {"recommended": bool(reasons) or raw["is_toxic"] == 1,
                                           "reasons": reasons or (["predicted toxic: confirm before any action"] if raw["is_toxic"] else [])},
                          "versions": self.versions, "thresholds": self.thresholds, "policy": POLICY}
        return out

    def predict(self, text):
        if isinstance(text, (list, tuple)):
            return self.predict_batch(text)
        return self.predict_batch([text])[0]
