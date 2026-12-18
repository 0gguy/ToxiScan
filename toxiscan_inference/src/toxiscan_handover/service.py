"""Unified, JSON-serialisable front door to the three frozen ToxiScan runtimes.

    from toxiscan_handover import ToxiScanService
    svc = ToxiScanService(models=("A", "C"))        # load ONCE per process (e.g. at Django start-up)
    result = svc.predict("some comment", model_id="C")

What this adapter does and does NOT do
* It only RESHAPES the output of the frozen runtimes (toxiscan.phase3.inference.ToxiScanA,
  toxiscan.model_b.phase2.export_runtime.ToxiScanB, toxiscan.model_c.phase2.export_runtime.ToxiScanC).
* It never recomputes a decision, never changes a threshold, never calibrates again, never infers a field the
  runtime did not supply (such fields are null) and never hides a runtime warning.
* It does not route between models: the caller chooses model_id explicitly. There is no script router here.
* The decision path is the runtime's raw-text path. The spelling-normalised path is reported separately as
  "normalisation_advisory" (informational only) and is never promoted to the decision.
* Unsupported / empty / invalid / too-long input is returned as scored=false with null predictions; it is never
  converted into a "non-toxic" result.
* Output is advisory: a human moderator decides.
"""
from __future__ import annotations

import importlib
import logging
import sys
import threading
from pathlib import Path

ADAPTER_VERSION = "toxiscan-handover-adapter-1.0"
CATEGORY_ORDER = ["Vulgar-based", "Religious-Hostility", "Troll-based", "Insult-based", "Loathe-based",
                  "Threat-based", "Race-based", "Sexual-based", "Political-Chaos"]
SELECTED_CANDIDATE = {"A": "B4cal", "B": "R9c", "C": "C3aug"}
_RUNTIMES = {
    "A": ("toxiscan.phase3.inference", "ToxiScanA"),
    "B": ("toxiscan.model_b.phase2.export_runtime", "ToxiScanB"),
    "C": ("toxiscan.model_c.phase2.export_runtime", "ToxiScanC"),
}
APPLICATION_ADVISORY = [
    "advisory_only: model output must not trigger automatic removal, ban or sanction; a human moderator decides",
]
_log = logging.getLogger("toxiscan_handover")
PKG_SRC = Path(__file__).resolve().parents[1]          # <package>/src


class ModelLoadError(RuntimeError):
    pass


def _bool(x):
    return None if x is None else bool(x)


class ToxiScanService:
    def __init__(self, models=("A", "B", "C"), lazy: bool = False):
        for m in models:
            if m not in _RUNTIMES:
                raise ValueError(f"unknown model_id {m!r}; expected one of {sorted(_RUNTIMES)}")
        self._models: dict[str, object] = {}
        self._locks = {m: threading.Lock() for m in _RUNTIMES}
        self._wanted = tuple(models)
        self.check_layout()
        if not lazy:
            for m in self._wanted:
                self._load(m)

    # ------------------------------------------------------------------ loading
    @staticmethod
    def check_layout():
        """Make sure 'toxiscan' is imported from THIS package (not from a research checkout on sys.path)."""
        import toxiscan
        paths = [Path(p).resolve() for p in toxiscan.__path__]
        if not any(PKG_SRC in p.parents or p == PKG_SRC / "toxiscan" for p in paths):
            raise ModelLoadError("the 'toxiscan' package on sys.path is not the one shipped in this handover package; "
                                 f"put {PKG_SRC} first on sys.path")

    def _load(self, m):
        if m in self._models:
            return self._models[m]
        mod, cls = _RUNTIMES[m]
        try:
            self._models[m] = getattr(importlib.import_module(mod), cls)()
        except Exception as e:                           # noqa: BLE001
            _log.exception("could not load model %s", m)
            raise ModelLoadError(f"model {m} could not be loaded ({type(e).__name__}); see the server log; "
                                 "check that its bundle is staged (see scripts/stage_from_research.py)") from None
        return self._models[m]

    def loaded_models(self):
        return sorted(self._models)

    def model_info(self, model_id):
        r = self._load(model_id)
        return {"model_id": model_id, "selected_candidate": SELECTED_CANDIDATE[model_id],
                "native_manifest_candidate": r.manifest.get("candidate"), "model_version": r.manifest.get("model_version"),
                "manifest_sha256": getattr(r, "versions", {}).get("manifest_sha256"), "labels": list(r.labels)}

    # ------------------------------------------------------------------ prediction
    def predict(self, text, model_id: str, include_native: bool = False) -> dict:
        return self.predict_batch([text], model_id, include_native)[0]

    def predict_batch(self, texts, model_id: str, include_native: bool = False) -> list[dict]:
        if model_id not in _RUNTIMES:
            raise ValueError(f"unknown model_id {model_id!r}; expected one of {sorted(_RUNTIMES)}")
        texts = list(texts)
        rt = self._load(model_id)
        try:
            with self._locks[model_id]:
                native = rt.predict(texts)
            if not isinstance(native, list):
                native = [native]
            return [self._adapt(model_id, rt, n, include_native) for n in native]
        except Exception:                                # noqa: BLE001
            _log.exception("inference failed (model %s, %d texts)", model_id, len(texts))
            return [self._error(model_id) for _ in texts]

    # ------------------------------------------------------------------ mapping native -> contract
    def _base(self, m):
        return {"adapter_version": ADAPTER_VERSION, "model_id": m, "selected_candidate": SELECTED_CANDIDATE[m],
                "category_order": list(CATEGORY_ORDER)}

    def _error(self, m):
        return {**self._base(m), "status": "error", "scored": False, "input_script": {"detected": None, "available": False},
                "binary": None, "categories": None, "warnings": {"model": [], "application_advisory": list(APPLICATION_ADVISORY)},
                "human_review": {"recommended": True, "reasons": ["inference_error"], "origin": "adapter"},
                "normalisation_advisory": None, "versions": None,
                "error": {"type": "InferenceError", "message": "inference failed; details are in the server log"}}

    def _adapt(self, m, rt, n, include_native):
        status = n.get("input_status", "unknown")
        if m == "C":
            scored = n.get("binary") is not None
            warns = list(n.get("input_warnings") or [])
            ds = n.get("detected_script")
            script = {"detected": ds.get("script"), "bengali_letter_share": ds.get("bengali_letter_share"), "available": True} if ds else {"detected": None, "available": False}
            if scored:
                b = n["binary"]
                binary = {"is_toxic": bool(b["decision"]), "probability": float(b["probability"]), "threshold": float(b["threshold"])}
                cats = {l: {"probability": float(n["categories"][l]["probability"]), "decision": bool(n["categories"][l]["decision"]),
                            "threshold": float(n["categories"][l]["threshold"])} for l in CATEGORY_ORDER}
            else:
                binary = cats = None
            hr = {"recommended": _bool(n.get("human_review_recommended")), "reasons": list(n.get("human_review_reasons") or []), "origin": "model_runtime"}
            np_ = n.get("normalised_path")
            norm = None if np_ is None else {
                "informational_only": True, "normalised_text": n.get("normalised_text"), "n_changes": len(n.get("applied_changes") or []),
                "decision_change_flag": _bool(n.get("decision_change_flag")),
                "binary": {"is_toxic": bool(np_["binary_decision"]), "probability": float(np_["binary_probability"])},
                "category_decisions": {l: bool(np_["category_decisions"][l]) for l in CATEGORY_ORDER}}
            extras = {"binary_category_disagreement": _bool(n.get("binary_category_disagreement")), "decision_confidence": n.get("decision_confidence")}
        else:                                           # A and B share one native structure
            raw = n.get("raw")
            scored = raw is not None
            warns = list(n.get("warnings") or [])
            script = {"detected": None, "available": False}
            th = rt.thresholds
            if scored:
                binary = {"is_toxic": bool(raw["is_toxic"]), "probability": float(raw["probability_toxic"]), "threshold": float(th["binary"])}
                cats = {l: {"probability": float(raw["category_probabilities"][l]), "decision": bool(raw["category_decisions"][l]),
                            "threshold": float(th["categories"][l])} for l in CATEGORY_ORDER}
            else:
                binary = cats = None
            h = n.get("human_review") or {}
            hr = {"recommended": _bool(h.get("recommended")), "reasons": list(h.get("reasons") or []), "origin": "model_runtime"}
            np_ = n.get("normalised_path")
            norm = None if np_ is None else {
                "informational_only": True, "normalised_text": n.get("normalised_text"), "n_changes": len(n.get("applied_changes") or []),
                "decision_change_flag": _bool(n.get("decision_change_flag")),
                "binary": {"is_toxic": bool(np_["is_toxic"]), "probability": float(np_["probability_toxic"])},
                "category_decisions": {l: bool(np_["category_decisions"][l]) for l in CATEGORY_ORDER}}
            extras = {"binary_category_disagreement": _bool(n.get("disagreement_flag")), "decision_confidence": None}
        out = {**self._base(m), "status": status, "scored": bool(scored), "input_script": script, "binary": binary, "categories": cats,
               "warnings": {"model": warns, "application_advisory": list(APPLICATION_ADVISORY)}, "human_review": hr,
               "normalisation_advisory": norm, "extras": extras, "versions": n.get("versions"), "error": None}
        if include_native:
            out["native"] = n
        return out
