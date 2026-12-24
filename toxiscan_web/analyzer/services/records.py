"""Turning an inference result into stored Prediction rows. No model logic lives here: values are copied as returned."""
from __future__ import annotations

from django.db import transaction

from ..models import ModelVersion, Prediction, PredictionCategory
from ..scripts import script_profile


def detect_language(text: str) -> str:
    """Writing system of the text, from its letters (application-level label used for filtering; advisory only)."""
    p = script_profile(text if isinstance(text, str) else "")
    if p["bengali"] and p["latin"]:
        return "mixed"
    if p["bengali"]:
        return "bangla"
    if p["latin"]:
        return "banglish"
    return "none"


def resolve_model_version(result: dict) -> ModelVersion | None:
    """The ModelVersion row for the model that produced this result (None for results no model produced)."""
    versions = result.get("versions") or {}
    sha = versions.get("manifest_sha256")
    model_id = result.get("model_id")
    if not sha or model_id not in {"A", "B", "C"}:
        return None
    obj, _ = ModelVersion.objects.get_or_create(
        model_id=model_id, manifest_sha256=sha,
        defaults={"candidate": result.get("selected_candidate") or "", "model_version": str(versions.get("model_version") or "")[:80]})
    return obj


def build_prediction(owner, text: str, model_id: str, result: dict, *, batch=None, row_number=None, row_ref="",
                     processing_ms=None, model_version=None) -> Prediction:
    """An unsaved Prediction filled from the result. An unscored result stays unscored (is_toxic/probability are None)."""
    binary = result.get("binary") if result.get("scored") else None
    scored = bool(binary) and "is_toxic" in binary
    human = result.get("human_review") or {}
    return Prediction(
        owner=owner, batch=batch, row_number=row_number, row_ref=(row_ref or "")[:200],
        input_text=text, model_id=model_id, model_version=model_version, language=detect_language(text),
        status=str(result.get("status") or "unknown")[:40], scored=scored,
        is_toxic=bool(binary["is_toxic"]) if scored else None,
        probability=float(binary["probability"]) if scored else None,
        threshold=(float(binary["threshold"]) if scored and binary.get("threshold") is not None else None),
        human_review_recommended=bool(human.get("recommended")), human_review_reasons=list(human.get("reasons") or []),
        warnings=list((result.get("warnings") or {}).get("model") or []), result=result, processing_ms=processing_ms,
    )


def categories_for(prediction: Prediction, result: dict) -> list[PredictionCategory]:
    if not prediction.scored:
        return []
    cats = result.get("categories") or {}
    order = result.get("category_order") or list(cats)
    return [PredictionCategory(prediction=prediction, name=name, probability=float(cats[name]["probability"]),
                               threshold=float(cats[name].get("threshold") or 0.0), flagged=bool(cats[name].get("decision")))
            for name in order if name in cats]


def _require_real_owner(owner) -> None:
    """Storage is for signed-in users only. A guest (AnonymousUser) must never reach the database."""
    if owner is None or not getattr(owner, "is_authenticated", False) or getattr(owner, "pk", None) is None:
        raise PermissionError("Predictions are stored only for signed-in users.")


@transaction.atomic
def save_prediction(owner, text: str, model_id: str, result: dict, **kw) -> Prediction:
    _require_real_owner(owner)
    prediction = build_prediction(owner, text, model_id, result, model_version=resolve_model_version(result), **kw)
    prediction.save()
    PredictionCategory.objects.bulk_create(categories_for(prediction, result))
    return prediction


@transaction.atomic
def save_predictions_bulk(owner, items: list[tuple[str, dict, dict]], model_id: str, batch) -> list[Prediction]:
    """items: [(text, result, extra)] with extra = {"row_number": int, "row_ref": str}. One query batch for the whole file."""
    _require_real_owner(owner)
    versions: dict[str, ModelVersion | None] = {}
    built = []
    for text, result, extra in items:
        sha = (result.get("versions") or {}).get("manifest_sha256") or ""
        if sha not in versions:
            versions[sha] = resolve_model_version(result)
        built.append(build_prediction(owner, text, model_id, result, batch=batch, model_version=versions[sha], **extra))
    created = Prediction.objects.bulk_create(built)
    cats: list[PredictionCategory] = []
    for prediction, (_, result, _) in zip(created, items):
        cats.extend(categories_for(prediction, result))
    PredictionCategory.objects.bulk_create(cats)
    return created
