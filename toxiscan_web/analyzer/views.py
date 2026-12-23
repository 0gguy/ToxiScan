import logging

from django.conf import settings
from django.shortcuts import render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from . import presenters, research
from .forms import MODEL_CHOICES, AnalyzeForm
from .scripts import script_note
from .services import inference

log = logging.getLogger("toxiscan_web.views")

MODEL_INFO = {
    "A": {"name": "Model A", "kind": "Banglish specialist", "input": "Latin letters (romanised Banglish)",
          "blurb": "TF-IDF features with a linear SVM and Platt calibration. Fast and light. It will score other scripts, but only with a warning."},
    "B": {"name": "Model B", "kind": "Bangla-script specialist", "input": "Bangla script",
          "blurb": "A BanglaBERT-based neural model. Refuses text with no Bangla letters. Slower and memory-hungry; licensed for non-commercial academic use."},
    "C": {"name": "Model C", "kind": "Unified model", "input": "Banglish or Bangla script",
          "blurb": "One TF-IDF and logistic-regression model for both scripts. Mixed-script and English-only text is scored but flagged."},
}


def home(request):
    return render(request, "home.html", {"models": [dict(id=k, **v) for k, v in MODEL_INFO.items()]})


def about(request):
    return render(request, "about.html", {"models": [dict(id=k, **v) for k, v in MODEL_INFO.items()],
                                          "benchmarks": research.load_benchmarks()})


@never_cache
@require_http_methods(["GET", "POST"])
def analyze(request):
    ctx = {"max_chars": settings.TOXISCAN_MAX_CHARS}
    if request.method == "POST":
        form = AnalyzeForm(request.POST)
        if form.is_valid():
            text, model_id = form.cleaned_data["text"], form.cleaned_data["model"]
            try:
                raw = inference.analyse(text, model_id)
            except Exception:                                    # noqa: BLE001 - never show details to the user
                log.exception("unexpected failure while analysing (model %s)", model_id)
                raw = inference.app_result(model_id, "error")
            try:
                result = presenters.build_result(raw)
            except Exception:                                    # noqa: BLE001
                log.exception("unexpected failure while preparing the result (model %s)", model_id)
                result = presenters.build_result(inference.app_result(model_id, "error"))
            ctx["result"] = result
            ctx["script_note"] = script_note(text, model_id)
            ctx["history_payload"] = {"model": model_id, "state": result["state"], "status": result["status"],
                                      "p": result["binary"]["probability_text"] if result["binary"] else None,
                                      "chars": len(text)}
    else:
        wanted = request.GET.get("model", "")
        form = AnalyzeForm(initial={"model": wanted if wanted in dict(MODEL_CHOICES) else None})

    selected = form["model"].value()
    ctx["form"] = form
    ctx["model_options"] = [dict(id=k, checked=(selected == k), enabled=(k in settings.TOXISCAN_MODELS), **v)
                            for k, v in MODEL_INFO.items()]
    return render(request, "analyze.html", ctx)
