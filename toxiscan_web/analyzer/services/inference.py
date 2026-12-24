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

import importlib
import logging
import os
import sys
import tempfile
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
_root_lock = threading.Lock()
_service = None
_warmed: set[str] = set()
_package_ready = False

# The frozen package decides its project root once, when `toxiscan.config` is first imported, by walking UP from the
# process's current working directory until a folder holds BOTH of these files (toxiscan_inference/src/toxiscan/config.py).
# If this repository sits inside the research workspace, that walk finds the workspace instead of the package, and
# Model C then refuses its own bundle as "untrusted". See prepare_package().
_ROOT_MARKERS = ("Banglish.xlsx", "Bangla.xlsx")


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


def _has_root_markers(folder: Path) -> bool:
    """The same test the frozen package uses to recognise a project root (so we can steer clear of such folders)."""
    return all((folder / name).exists() for name in _ROOT_MARKERS)


def _neutral_directory() -> Path:
    """A folder that is NOT inside any folder holding the research workbooks (itself and every parent checked)."""
    inference_dir = Path(settings.TOXISCAN_INFERENCE_DIR).resolve()
    for candidate in (Path(tempfile.gettempdir()), Path(inference_dir.anchor)):
        try:
            candidate = candidate.resolve()
        except OSError:
            continue
        if candidate.is_dir() and not any(_has_root_markers(d) for d in (candidate, *candidate.parents)):
            return candidate
    raise RuntimeError("no neutral working directory is available for importing the inference package")


def prepare_package() -> None:
    """Make the frozen package use ITS OWN folder as its project root, whatever the server's working directory is.

    `toxiscan.config` fixes its root at first import from the current working directory. Here that import is done once,
    with the working directory briefly set to a neutral folder, so the package falls back to its own location
    (toxiscan_inference). Afterwards the root is verified; anything else stops model loading with a clear error.

    * Only that one import runs inside the temporary directory change; the previous directory is always restored.
    * It runs under a lock, and at start-up (AnalyzerConfig.ready) before any request is served. get_service() calls it
      again as an idempotent fallback.
    * The package's own trusted-location checks are untouched: bundles outside the package are still rejected.
    """
    global _package_ready
    if _package_ready:
        return
    with _root_lock:
        if _package_ready:
            return
        _ensure_import_path()
        expected = Path(settings.TOXISCAN_INFERENCE_DIR).resolve()
        if "toxiscan.config" not in sys.modules:
            neutral = _neutral_directory()
            try:
                previous = os.getcwd()
            except OSError:                                  # the current directory no longer exists
                previous = None
            os.chdir(neutral)
            try:
                importlib.import_module("toxiscan.config")
            finally:
                if previous is not None:
                    os.chdir(previous)
        root = Path(sys.modules["toxiscan.config"].ROOT).resolve()
        if root != expected:
            raise RuntimeError(f"the inference package resolved its root to {root}, expected {expected}; "
                               "it was probably imported before the web application could set it up")
        _package_ready = True


def get_service():
    """Create the ToxiScanService once per process (models themselves load lazily)."""
    global _service
    if _service is None:
        with _state_lock:
            if _service is None:
                prepare_package()                           # also puts the package source first on sys.path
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


def analyse_many(texts: list, model_id: str) -> list[dict]:
    """Batch version of analyse(): one result dict per text, in order, through the adapter's predict_batch().

    Nothing is invented: if the model is off or cannot load, every row gets an unscored application result (never a
    prediction); an unexpected failure in one chunk affects only that chunk. Texts are passed on unchanged."""
    if model_id not in ALL_MODELS:
        raise ValueError(f"unknown model_id {model_id!r}; expected one of {list(ALL_MODELS)}")
    started = time.perf_counter()
    if model_id not in settings.TOXISCAN_MODELS:
        return [app_result(model_id, "model_disabled") for _ in texts]
    try:
        service = get_service()
        _warm(service, model_id)
    except Exception:                                       # noqa: BLE001 - details go to the log only
        log.exception("model %s could not be loaded for a batch", model_id)
        return [app_result(model_id, "model_unavailable") for _ in texts]
    results: list[dict] = []
    step = max(1, int(getattr(settings, "TOXISCAN_BATCH_CHUNK", 32)))
    for i in range(0, len(texts), step):
        part = texts[i:i + step]
        try:
            got = service.predict_batch(part, model_id=model_id)
            if len(got) != len(part):
                raise RuntimeError("the adapter returned a different number of results than texts")
        except Exception:                                   # noqa: BLE001
            log.exception("model %s: unexpected failure during a batch chunk", model_id)
            got = [app_result(model_id, "error") for _ in part]
        results.extend(got)
    log.info("batch analysis model=%s rows=%d scored=%d ms=%d", model_id, len(results),
             sum(1 for r in results if r.get("scored")), (time.perf_counter() - started) * 1000)
    return results


def reset_for_tests() -> None:
    """Forget the cached service (used by tests only)."""
    global _service, _package_ready
    with _state_lock:
        _service = None
        _package_ready = False                              # re-checked (cheaply) on next use
        _warmed.clear()
