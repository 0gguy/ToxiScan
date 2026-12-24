"""Result dicts shaped exactly like toxiscan_handover.ToxiScanService.predict() (see API_CONTRACT.md)."""
CATEGORY_ORDER = ["Vulgar-based", "Religious-Hostility", "Troll-based", "Insult-based", "Loathe-based",
                  "Threat-based", "Race-based", "Sexual-based", "Political-Chaos"]
THRESHOLDS = {"A": (0.5, 0.25), "B": (0.8, 0.4), "C": (0.5, 0.3)}
CANDIDATE = {"A": "B4cal", "B": "R9c", "C": "C3aug"}


def scored(model_id="A", toxic=False, p=None, flagged=(), warnings=(), review=None, disagreement=False, norm=None, script=None):
    bt, ct = THRESHOLDS[model_id]
    p = p if p is not None else (0.91 if toxic else 0.07)
    cats = {n: {"probability": 0.62 if n in flagged else 0.05, "decision": n in flagged, "threshold": ct} for n in CATEGORY_ORDER}
    return {
        "adapter_version": "toxiscan-handover-adapter-1.0", "model_id": model_id, "selected_candidate": CANDIDATE[model_id],
        "category_order": list(CATEGORY_ORDER), "status": "ok_with_warnings" if warnings else "ok", "scored": True,
        "input_script": {"detected": script, "available": script is not None},
        "binary": {"is_toxic": toxic, "probability": p, "threshold": bt}, "categories": cats,
        "warnings": {"model": list(warnings), "application_advisory": ["advisory_only: a human moderator decides"]},
        "human_review": review if review is not None else {"recommended": False, "reasons": [], "origin": "model_runtime"},
        "normalisation_advisory": norm, "extras": {"binary_category_disagreement": disagreement, "decision_confidence": 0.77 if model_id == "C" else None},
        "versions": {}, "error": None,
    }


def unscored(model_id="B", status="unsupported_script"):
    return {
        "adapter_version": "toxiscan-handover-adapter-1.0", "model_id": model_id, "selected_candidate": CANDIDATE[model_id],
        "category_order": list(CATEGORY_ORDER), "status": status, "scored": False,
        "input_script": {"detected": None, "available": False}, "binary": None, "categories": None,
        "warnings": {"model": [], "application_advisory": ["advisory_only: a human moderator decides"]},
        "human_review": {"recommended": True, "reasons": [status], "origin": "model_runtime"},
        "normalisation_advisory": None, "extras": {"binary_category_disagreement": False, "decision_confidence": None},
        "versions": None, "error": None,
    }


def make_user(email="person@example.test", staff=False, role=None, password="not-a-real-password-1"):
    """A throw-away user for tests (the address is reserved for testing; nothing here is a real credential)."""
    from django.contrib.auth import get_user_model
    from accounts.models import Profile
    user = get_user_model().objects.create_user(username=email, email=email, password=password, is_staff=staff)
    if role:
        Profile.objects.filter(user=user).update(role=role)
    return user
