"""ToxiScan Model A - Django-compatible inference interface (Phase 3 export).

    from toxiscan.phase3.inference import ToxiScanA
    model = ToxiScanA()                      # loads the trusted export bundle shipped with the project
    model.predict("tui ekta faltu")          # -> dict (JSON-serialisable)
    model.predict_batch(["...", "..."])      # -> list of dicts, identical to calling predict one by one

Design rules
* The DECISION path is the raw model on the original text (the frozen, test-evaluated configuration).
  The normalised path (spelling normaliser N2 + the same model) is INFORMATIONAL: it is reported with
  its difference so a moderator can see whether a spelling variant changed the outcome.
* Advisory only: the output never triggers a sanction. Uncertain, inconsistent, too-long or unusual
  inputs are flagged for human review.
* Trusted artifacts only: the bundle directory must be inside the project's export folder and every
  file must match the SHA-256 checksums in the manifest, whose own hash is pinned in this module.
  joblib files are never loaded from user-supplied locations.
* No silent truncation: inputs longer than MAX_CHARS are not scored (status "too_long").
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

EXPORT_ROOT = Path(__file__).resolve().parents[3] / "artifacts" / "phase3" / "export"
DEFAULT_BUNDLE = EXPORT_ROOT / "modelA_v1"
PINNED_MANIFEST_SHA256 = "9a47681b258e40c2fd8b510a84ad7fa045cead2c549e60886e3bdb66c44340f2"   # written by scripts/p3_export.py
EXPORT_VERSION = "modelA-export-1.0"
MAX_CHARS = 2000                             # training/validation maximum was 1,517 characters
REVIEW_BAND = 0.10                           # |p - threshold| < band -> uncertain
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


class ToxiScanA:
    def __init__(self, bundle_dir: str | Path | None = None, pinned_manifest_sha256: str | None = None):
        d = Path(bundle_dir or DEFAULT_BUNDLE).resolve()
        if EXPORT_ROOT.resolve() not in d.parents:
            raise UntrustedArtifactError(f"bundle must be inside {EXPORT_ROOT}; refusing {d}")
        man_p = d / "manifest.json"
        pin = pinned_manifest_sha256 or PINNED_MANIFEST_SHA256
        if _sha(man_p) != pin:
            raise UntrustedArtifactError("manifest.json does not match the pinned checksum")
        self.manifest = json.loads(man_p.read_text(encoding="utf-8"))
        for rel, h in self.manifest["files"].items():
            p = (d / rel).resolve()
            if d not in p.parents or _sha(p) != h:
                raise UntrustedArtifactError(f"checksum mismatch or path escape: {rel}")
        # only now is anything deserialised
        from ..phase2.inference import ToxiScanPredictor
        from .dictionary import load as load_dict
        from .normalise import Normaliser
        self.dir = d
        self.model = ToxiScanPredictor(d / "model", device="cpu")
        self.labels = list(self.model.labels) if hasattr(self.model, "labels") else self.manifest["labels"]
        assert self.labels == self.manifest["labels"]
        self.normaliser = Normaliser(load_dict(d / "normaliser" / "dictionary.json"), self.manifest["normaliser"]["mode"])
        self.versions = {"export_version": EXPORT_VERSION, "model_version": self.manifest["model_version"],
                         "model_candidate": self.manifest["candidate"],
                         "normaliser_version": self.normaliser.normalise("").get("normaliser_version"),
                         "normaliser_mode": self.manifest["normaliser"]["mode"],
                         "dictionary_sha256": self.manifest["files"]["normaliser/dictionary.json"],
                         "manifest_sha256": pin}
        self.thresholds = {"binary": float(self.model.t_bin),
                           "categories": {l: float(t) for l, t in zip(self.labels, self.model.t_ml)}}

    @classmethod
    def load(cls, **kw) -> "ToxiScanA":
        return cls(**kw)

    # ---------------------------------------------------------------------------------------------
    @staticmethod
    def check_input(text) -> tuple[str, list[str]]:
        if not isinstance(text, str):
            return "invalid_type", [f"expected str, got {type(text).__name__}"]
        if not text.strip():
            return "empty", ["empty or whitespace-only input"]
        if len(text) > MAX_CHARS:
            return "too_long", [f"{len(text)} characters > {MAX_CHARS}; not scored (no truncation)"]
        warn = []
        if _BANGLA.search(text):
            share = len(_BANGLA.findall(text)) / max(1, len(_BANGLA.findall(text)) + len(_LATIN.findall(text)))
            warn.append(f"contains Bangla script ({share:.0%} of letters); Model A was trained on romanised Banglish")
        if not _LATIN.search(text):
            warn.append("no Latin letters; prediction relies on symbols/emoji only")
        if any(unicodedata.category(c) == "So" for c in text):
            warn.append("contains emoji/symbols")
        return "ok", warn

    def _empty(self, text, status, warn) -> dict:
        return {"input_status": status, "warnings": warn,
                "original_text": text if isinstance(text, str) else None,
                "normalised_text": None, "applied_changes": [], "raw": None, "normalised_path": None,
                "delta_due_to_normalisation": None, "disagreement_flag": None, "decision_change_flag": None,
                "human_review": {"recommended": status != "empty", "reasons": [status]},
                "versions": self.versions, "thresholds": self.thresholds, "policy": POLICY}

    def _path(self, pb, pm) -> dict:
        cats = {l: float(p) for l, p in zip(self.labels, pm)}
        cdec = {l: int(p >= self.thresholds["categories"][l]) for l, p in cats.items()}
        return {"probability_toxic": float(pb), "is_toxic": int(pb >= self.thresholds["binary"]),
                "category_probabilities": cats, "category_decisions": cdec}

    def predict_batch(self, texts) -> list[dict]:
        texts = list(texts)
        checks = [self.check_input(t) for t in texts]
        ok = [i for i, (s, _) in enumerate(checks) if s == "ok"]
        out: list[dict | None] = [None] * len(texts)
        for i, (s, w) in enumerate(checks):
            if s != "ok":
                out[i] = self._empty(texts[i], s, w)
        if ok:
            orig = [texts[i] for i in ok]
            norm = [self.normaliser.normalise(t) for t in orig]
            pb, pm = self.model.predict_proba(orig)
            nb, nm = self.model.predict_proba([n["normalised"] for n in norm])
            for j, i in enumerate(ok):
                raw, npth = self._path(pb[j], pm[j]), self._path(nb[j], nm[j])
                dis = (raw["is_toxic"] == 1 and sum(raw["category_decisions"].values()) == 0) or \
                      (raw["is_toxic"] == 0 and sum(raw["category_decisions"].values()) > 0)
                change = raw["is_toxic"] != npth["is_toxic"] or raw["category_decisions"] != npth["category_decisions"]
                reasons = []
                if abs(raw["probability_toxic"] - self.thresholds["binary"]) < REVIEW_BAND:
                    reasons.append("probability close to the decision threshold")
                if dis:
                    reasons.append("binary decision and category decisions disagree")
                if change:
                    reasons.append("spelling normalisation changes the decision")
                if raw["category_decisions"].get("Threat-based"):
                    reasons.append("threat category predicted (high severity)")
                if checks[i][1] and any("Bangla script" in w for w in checks[i][1]):
                    reasons.append("outside the training script")
                out[i] = {"input_status": "ok", "warnings": checks[i][1], "original_text": texts[i],
                          "normalised_text": norm[j]["normalised"],
                          "applied_changes": [{k: c[k] for k in ("start", "end", "from", "to", "evidence")}
                                              for c in norm[j]["changes"]],
                          "raw": raw, "normalised_path": npth,
                          "delta_due_to_normalisation": {
                              "probability_toxic": npth["probability_toxic"] - raw["probability_toxic"],
                              "categories": {l: npth["category_probabilities"][l] - raw["category_probabilities"][l]
                                             for l in self.labels}},
                          "disagreement_flag": bool(dis), "decision_change_flag": bool(change),
                          "human_review": {"recommended": bool(reasons) or raw["is_toxic"] == 1,
                                           "reasons": reasons or (["predicted toxic: confirm before any action"]
                                                                  if raw["is_toxic"] else [])},
                          "versions": self.versions, "thresholds": self.thresholds, "policy": POLICY}
        return out  # type: ignore[return-value]

    def predict(self, text):
        """str -> dict; list/tuple -> list of dicts (same as predict_batch)."""
        if isinstance(text, (list, tuple)):
            return self.predict_batch(text)
        return self.predict_batch([text])[0]
