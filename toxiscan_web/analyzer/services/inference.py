"""The ONLY module of the web application that talks to the existing inference package.

It uses the documented front door  toxiscan_handover.ToxiScanService  and nothing else:

    ToxiScanService(models=(...), lazy=True).predict(text, model_id="A" | "B" | "C")

Rules kept here (from toxiscan_inference/INTEGRATION_GUIDE.md and API_CONTRACT.md):
* the service is created once per process and models load lazily on first use (Model B is large);
* the caller always chooses the model explicitly - there is no routing;
* the text is passed on unchanged: never truncated, never "cleaned";
* results from the service are returned UNCHANGED (probabilities, decisions, thresholds, warnings);
* an unscored result stays unscored: it is never turned into "non-toxic";
* raw text is never logged, and exception details never reach the user.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path

from django.conf import settings

log = logging.getLogger("toxiscan_web.inference")

ALL_MODELS = ("A", "B", "C")
ADVISORY = ("advisory_only: model output must not trigger automatic removal, ban or sanction; "
            "a human moderator decides")

_MESSAGES = {
    "model_disabled": "This model is switched off in this installation.",
    "model_unavailable": "This model could not be loaded. Please try another model or contact the administrator.",
    "error": "The analysis could not be completed. Details are in the server log.",
}

_state_lock = threading.Lock()
_model_locks = {m: threading.Lock() for m in ALL_MODELS}
_service = None
_warmed: set[str] = set()


def _ensure_import_path() -> None:
    """Put <inference dir>/src FIRST on sys.path (the package refuses to run if another 'toxiscan' wins)."""
    src = Path(settings.TOXISCAN_INFERENCE_DIR) / "src"
    if not (src / "toxiscan_handover").is_dir():
        raise RuntimeError("inference package not found at the configured location")
    src_str = str(src)
    if sys.path[:1] != [src_str]:
        if src_str in sys.path:
            sys.path.remove(src_str)
        sys.path.insert(0, src_str)


def get_service():
    """Create the ToxiScanService once per process (models themselves load lazily)."""
    global _service
    if _service is None:
        with _state_lock:
            if _service is None:
                _ensure_import_path()
                from toxiscan_handover import ToxiScanService   # noqa: E402  (needs the path set above)
                _service = ToxiScanService(models=tuple(settings.TOXISCAN_MODELS), lazy=True)
    return _service


def _warm(service, model_id: str) -> None:
    """Load a model exactly once, even if several requests arrive together (the service's own loader is not locked)."""
    if model_id in _warmed:
        return
    with _model_locks[model_id]:
        if model_id not in _warmed:
            service.model_info(model_id)        # public call; loads the model on first use
            _warmed.add(model_id)


def app_result(model_id: str, status: str) -> dict:
    """Application-level 'not analysed' result. Same keys the UI already handles; never a prediction."""
    return {
        "adapter_version": None, "model_id": model_id, "selected_candidate": None, "category_order": [],
        "status": status, "scored": False,
        "input_script": {"detected": None, "available": False},
        "binary": None, "categories": None,
        "warnings": {"model": [], "application_advisory": [ADVISORY]},
        "human_review": {"recommended": True, "reasons": [status], "origin": "application"},
        "normalisation_advisory": None, "extras": None, "versions": None,
        "error": {"type": "ApplicationError", "message": _MESSAGES[status]},
    }


def analyse(text, model_id: str) -> dict:
    """Run one explicit-model analysis and return the service's result dict (or an unscored application result)."""
    if model_id not in ALL_MODELS:
        raise ValueError(f"unknown model_id {model_id!r}; expected one of {list(ALL_MODELS)}")
    started = time.perf_counter()

    if model_id not in settings.TOXISCAN_MODELS:
        result = app_result(model_id, "model_disabled")
    else:
        try:
            service = get_service()
            _warm(service, model_id)
        except Exception:                                   # noqa: BLE001 - details go to the log only
            log.exception("model %s could not be loaded", model_id)
            result = app_result(model_id, "model_unavailable")
        else:
            try:
                result = service.predict(text, model_id=model_id)
            except Exception:                               # noqa: BLE001 - predict() normally never raises
                log.exception("model %s: unexpected failure during predict", model_id)
                result = app_result(model_id, "error")

    log.info("analysis model=%s status=%s scored=%s chars=%s ms=%d",
             model_id, result.get("status"), result.get("scored"),
             len(text) if isinstance(text, str) else None, (time.perf_counter() - started) * 1000)
    return result


def reset_for_tests() -> None:
    """Forget the cached service (used by tests only)."""
    global _service
    with _state_lock:
        _service = None
        _warmed.clear()
