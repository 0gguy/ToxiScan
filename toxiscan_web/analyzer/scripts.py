"""Script (writing-system) helpers. Application-level ADVICE only: the user always chooses the model."""
from __future__ import annotations


def script_profile(text: str) -> dict:
    """Count Bangla-script characters (U+0980-U+09FF, digits excluded, vowel signs included) and basic Latin letters.

    The browser script (static/js/analyze.js) uses the same ranges so the live hint and the server note agree."""
    bengali = sum(1 for ch in text if "\u0980" <= ch <= "\u09ff" and not ch.isdigit())
    latin = sum(1 for ch in text if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    return {"bengali": bengali, "latin": latin}


def script_note(text: str, model_id: str):
    """Return {"level": "caution", "message": ...} when the text does not suit the chosen model, else None.

    The wording follows the model cards. This never changes which model is used and never blocks analysis.
    """
    p = script_profile(text)
    if p["bengali"] == 0 and p["latin"] == 0:
        return None
    if model_id == "A" and p["bengali"] > 0:
        return {"level": "caution", "message": (
            "Model A was trained on romanised Banglish (Latin letters). This text contains Bangla script. "
            "Model A will still score it, with only a warning, so treat the result as unreliable. "
            "Model B or Model C is designed for Bangla script.")}
    if model_id == "B" and p["bengali"] == 0:
        return {"level": "caution", "message": (
            "Model B reads Bangla script only. This text has no Bangla letters, so Model B will refuse it. "
            "Use Model A or Model C for Banglish.")}
    if model_id == "B" and p["latin"] > 0:
        return {"level": "caution", "message": (
            "Model B is not designed for mixed script. Latin letters inside Bangla text add a model warning.")}
    if model_id == "C" and p["bengali"] > 0 and p["latin"] > 0:
        return {"level": "caution", "message": (
            "This text mixes Bangla and Latin letters. Model C will score it but flags it: "
            "mixed-script behaviour is backed only by a small constructed diagnostic.")}
    return None
