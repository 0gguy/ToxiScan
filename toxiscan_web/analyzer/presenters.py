"""Turns the inference result dict into display data.

Only fields that exist in the result are shown. Nothing is invented, recomputed or re-thresholded:
numbers are shown exactly as returned (only rounded for display), decisions are the model's own.
An unscored result is NEVER shown as non-toxic.
"""
from __future__ import annotations

MODEL_NAMES = {"A": "Model A", "B": "Model B", "C": "Model C"}

_REASONS = {
    "empty": "The text was empty, so nothing was analysed.",
    "invalid_type": "The input was not text, so nothing was analysed.",
    "too_long": "The text is longer than 2,000 characters. ToxiScan does not shorten text, so it was not analysed.",
    "unsupported_no_letters": "The text contains no Bangla or Latin letters (for example, emoji only), so it was not analysed.",
    "model_disabled": "This model is switched off in this installation.",
    "model_unavailable": "This model could not be loaded. Please try another model or contact the administrator.",
    "error": "The analysis could not be completed. Details are in the server log.",
}
_SCRIPT_REASON = {
    "B": "Model B reads Bangla script only and found no Bangla letters. Banglish is not supported by Model B; try Model A or Model C.",
    "C": "Model C found mostly letters outside Bangla and Latin script, which it does not support.",
}


def _fmt(x, digits=3):
    return f"{x:.{digits}f}"


def _pct(x):
    return f"{max(0.0, min(1.0, float(x))) * 100:.1f}"


def _unscored_reason(model_id, status):
    if status == "unsupported_script":
        return _SCRIPT_REASON.get(model_id, "The model does not support the script of this text, so it was not analysed.")
    return _REASONS.get(status, f"The input was not analysed (status: {status}).")


def _meter(probability, threshold):
    return {"probability_text": _fmt(probability), "threshold_text": _fmt(threshold, 2),
            "p_pct": _pct(probability), "t_pct": _pct(threshold)}


def build_result(result: dict) -> dict:
    model_id = result.get("model_id")
    status = result.get("status") or "unknown"
    binary = result.get("binary")
    scored = bool(result.get("scored")) and isinstance(binary, dict) and "is_toxic" in binary and "probability" in binary

    view = {
        "model_id": model_id, "model_name": MODEL_NAMES.get(model_id, "Model"), "candidate": result.get("selected_candidate"),
        "status": status, "scored": scored,
        "script_detected": (result.get("input_script") or {}).get("detected"),
        "binary": None, "categories": [], "flagged_categories": [],
        "model_warnings": list((result.get("warnings") or {}).get("model") or []),
        "advisory": list((result.get("warnings") or {}).get("application_advisory") or []),
        "human_review": None, "disagreement": False, "normalisation": None, "reason": None,
    }

    if scored:
        is_toxic = bool(binary["is_toxic"])
        view["state"] = "toxic" if is_toxic else "non_toxic"
        view["headline"] = "Predicted toxic" if is_toxic else "Predicted non-toxic"
        view["binary"] = _meter(binary["probability"], binary.get("threshold", 0.0)) if binary.get("threshold") is not None \
            else {**_meter(binary["probability"], 0.0), "threshold_text": None, "t_pct": None}
        cats = result.get("categories") or {}
        for name in result.get("category_order") or list(cats):
            c = cats.get(name)
            if not c:
                continue
            row = {"name": name, "flagged": bool(c.get("decision")), **_meter(c["probability"], c.get("threshold", 0.0))}
            view["categories"].append(row)
            if row["flagged"]:
                view["flagged_categories"].append(name)
    else:
        view["state"] = "not_analysed"
        view["headline"] = "Not analysed"
        # A result that claims to be scored but is incomplete is also treated as not analysed, never as a prediction.
        view["reason"] = (_unscored_reason(model_id, status) if not result.get("scored")
                          else "The model returned an incomplete result, so it is not shown.")

    hr = result.get("human_review")
    if isinstance(hr, dict) and hr.get("recommended") is not None:
        view["human_review"] = {"recommended": bool(hr["recommended"]), "reasons": list(hr.get("reasons") or [])}
    if (result.get("extras") or {}).get("binary_category_disagreement"):
        view["disagreement"] = True

    norm = result.get("normalisation_advisory")
    if scored and isinstance(norm, dict) and (norm.get("n_changes") or norm.get("decision_change_flag")):
        nb = norm.get("binary") or {}
        view["normalisation"] = {
            "text": norm.get("normalised_text"), "n_changes": norm.get("n_changes"),
            "decision_change_flag": bool(norm.get("decision_change_flag")),
            "predicted": ("toxic" if nb.get("is_toxic") else "non-toxic") if "is_toxic" in nb else None,
            "probability_text": _fmt(nb["probability"]) if nb.get("probability") is not None else None,
        }
    return view
