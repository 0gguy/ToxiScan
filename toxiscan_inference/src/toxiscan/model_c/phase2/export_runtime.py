"""ToxiScan Model C - offline CPU inference interface (Prompt 2 export, PROVISIONAL, advisory only).

    from toxiscan.model_c.phase2.export_runtime import ToxiScanC
    model = ToxiScanC()                          # loads artifacts/model_c/phase2/export/modelC_v1 (pinned manifest)
    model.predict("tui ekta faltu")              # Banglish  -> dict (JSON-serialisable)
    model.predict("তুমি একটা ফালতু")              # Bangla    -> dict
    model.predict(["ভাই tumi ki bolcho", "..."]) # list      -> list of dicts (mixed-script accepted, flagged)

Design rules
* Advisory only. No output triggers a sanction; a human moderator decides.
* One unified classifier for both scripts; no routing to Model A or Model B; never needs the paired counterpart.
* DECISION path = the frozen model on the original text. The script-aware N1 spelling-normalised path is INFORMATIONAL only
  (normalisation-aware training was not adopted on development data); it is reported with its probability deltas and a
  decision-change flag.
* Trusted artifacts only: bundle inside the project export folder, every file matching the manifest checksums, the manifest
  hash pinned in this module. No network access (HF_HUB_OFFLINE=1, local files only; classical bundles need no Hugging Face).
* Input policy (identical to the Model C development predictor): invalid type / empty / > 2,000 characters / no letters /
  other-script -> no decision; possible English-only text is scored but flagged; mixed-script text is scored and flagged;
  long neural inputs are scored with overlapping windows (max over windows) and flagged - never silently truncated.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

EXPORT_ROOT = Path(__file__).resolve().parents[4] / "artifacts" / "model_c" / "phase2" / "export"
DEFAULT_BUNDLE = EXPORT_ROOT / "modelC_v1"
PINNED_MANIFEST_SHA256 = {
    "modelC_v1": "5e76a97a02e223c8be5c112f54fcc4571a8ff5c242a315b380331bc0453f9928",
    "modelC_v1_alt_C4": "eb3915c67d73d65db789648223436c061b2d482f5f7371117ccda819b0e9fd22",
    "modelC_v1_alt_R9": "1c192371adff901a2552b2f70cbb6ec02341b8b6806153f9548b755cc4ac72ea",
}   # PINS-BEGIN (written by scripts/model_c_phase2_export.py)
# PINS-END
EXPORT_VERSION = "modelC-export-1.0"
OUTPUT_SCHEMA_VERSION = "modelC-output-1.0"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class UntrustedArtifactError(RuntimeError):
    pass


class ToxiScanC:
    def __init__(self, bundle_dir: str | Path | None = None, pinned_manifest_sha256: str | None = None):
        d = Path(bundle_dir or DEFAULT_BUNDLE).resolve()
        if EXPORT_ROOT.resolve() not in d.parents:
            raise UntrustedArtifactError(f"bundle must be inside {EXPORT_ROOT}; refusing {d}")
        man_p = d / "manifest.json"
        pin = pinned_manifest_sha256 or PINNED_MANIFEST_SHA256.get(d.name)
        if not man_p.exists() or not pin or _sha(man_p) != pin:
            raise UntrustedArtifactError("manifest.json missing or not matching the pinned checksum")
        self.manifest = json.loads(man_p.read_text(encoding="utf-8"))
        for rel, h in self.manifest["files"].items():
            p = (d / rel).resolve()
            if d not in p.parents or not p.exists() or _sha(p) != h:
                raise UntrustedArtifactError(f"checksum mismatch, missing file or path escape: {rel}")
        from ..predictor import ToxiScanCDevelopmentPredictor
        self._pred = ToxiScanCDevelopmentPredictor(d / "model", "cpu")
        from ...model_b.phase2.spelldict import SpellDict
        from ...phase3 import dictionary as DA
        from .norm import ScriptAwareNormaliser
        nd = json.loads((d / "normaliser" / "bangla_dictionary.json").read_text(encoding="utf-8"))
        self.normaliser = ScriptAwareNormaliser(DA.load(d / "normaliser" / "banglish_dictionary.json"),
                                                SpellDict({}, nd["mapping"], [], nd["clusters"], nd["meta"]), "N1")
        self.dir, self.labels = d, list(self.manifest["labels"])
        self.versions = {"export_version": EXPORT_VERSION, "output_schema": OUTPUT_SCHEMA_VERSION,
                         "model_version": self.manifest["model_version"], "candidate": self.manifest["candidate"],
                         "normaliser": f"N1 advisory ({self.normaliser.version})", "manifest_sha256": pin}

    def predict(self, text_or_list):
        single = not isinstance(text_or_list, (list, tuple))
        items = [text_or_list] if single else list(text_or_list)
        raw = self._pred.predict(items)
        ok = [i for i, r in enumerate(raw) if r["binary"] is not None]
        norm = {i: self.normaliser.normalise(items[i]) for i in ok}
        changed = [i for i in ok if norm[i]["n_changes"] > 0]
        alt = dict(zip(changed, self._pred.predict([norm[i]["normalised"] for i in changed]))) if changed else {}
        out = []
        for i, r in enumerate(raw):
            r = {**r, "versions": self.versions}
            if r["binary"] is None:
                r.update(normalised_text=None, applied_changes=[], normalised_path=None, delta_due_to_normalisation=None,
                         decision_change_flag=None, human_review_reasons=[r["input_status"]])
                out.append(r)
                continue
            a = alt.get(i, r)
            dec_change = (a["binary"]["decision"] != r["binary"]["decision"]
                          or any(a["categories"][l]["decision"] != r["categories"][l]["decision"] for l in self.labels))
            reasons = list(r["input_warnings"])
            p = r["binary"]["probability"]
            if 0.35 < p < 0.65:
                reasons.append("probability in the uncertainty band")
            if r["binary_category_disagreement"]:
                reasons.append("binary decision and category decisions disagree")
            if dec_change:
                reasons.append("spelling normalisation (N1, advisory) changes a decision")
            if r["categories"]["Threat-based"]["decision"]:
                reasons.append("threat category predicted (high severity)")
            if r["binary"]["decision"] and not reasons:
                reasons.append("predicted toxic: confirm before any action")
            r.update(normalised_text=norm[i]["normalised"], applied_changes=norm[i]["changes"],
                     normalised_path={"binary_probability": a["binary"]["probability"], "binary_decision": a["binary"]["decision"],
                                      "category_decisions": {l: a["categories"][l]["decision"] for l in self.labels}},
                     delta_due_to_normalisation={"binary_probability": a["binary"]["probability"] - p,
                                                 "categories": {l: a["categories"][l]["probability"] - r["categories"][l]["probability"]
                                                                for l in self.labels}},
                     decision_change_flag=bool(dec_change), human_review_recommended=bool(reasons), human_review_reasons=reasons)
            out.append(r)
        json.dumps(out)
        return out[0] if single else out

    predict_batch = predict
