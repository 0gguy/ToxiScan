import logging
import time

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db.models import Count, Q
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_http_methods

from . import presenters, research
from .constants import APPLICATION_FAILURE_STATUSES
from .forms import MODEL_CHOICES, AnalyzeForm, BatchUploadForm, HistoryFilterForm
from .models import BatchJob, Prediction
from .scripts import script_note
from .services import batch as batch_service
from .services import inference, records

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


# ------------------------------------------------------------------ single analysis
@never_cache
@require_http_methods(["GET", "POST"])
def analyze(request):
    """Public single-text analysis. Everyone gets the real model result; only signed-in users get it stored."""
    ctx = {"max_chars": settings.TOXISCAN_MAX_CHARS}
    if request.method == "POST":
        form = AnalyzeForm(request.POST)
        if form.is_valid():
            text, model_id = form.cleaned_data["text"], form.cleaned_data["model"]
            started = time.perf_counter()
            try:
                raw = inference.analyse(text, model_id)
            except Exception:                                    # noqa: BLE001 - never show details to the user
                log.exception("unexpected failure while analysing (model %s)", model_id)
                raw = inference.app_result(model_id, "error")
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            try:
                result = presenters.build_result(raw)
            except Exception:                                    # noqa: BLE001
                log.exception("unexpected failure while preparing the result (model %s)", model_id)
                raw = inference.app_result(model_id, "error")
                result = presenters.build_result(raw)
            # PERSISTENCE DECISION. Guests (not signed in) get the result only: nothing is written to the database.
            # Signed-in users get it stored, unless no model could be used (nothing was analysed).
            ctx["is_guest"] = not request.user.is_authenticated
            if request.user.is_authenticated and raw.get("status") not in APPLICATION_FAILURE_STATUSES:
                try:
                    ctx["saved"] = records.save_prediction(request.user, text, model_id, raw, processing_ms=elapsed_ms)
                except Exception:                                # noqa: BLE001 - the result is still shown
                    log.exception("could not store a prediction (model %s)", model_id)
                    ctx["save_failed"] = True
            ctx["result"] = result
            ctx["script_note"] = script_note(text, model_id)
            ctx["history_payload"] = {"model": model_id, "state": result["state"], "status": result["status"],
                                      "p": result["binary"]["probability_text"] if result["binary"] else None,
                                      "chars": len(text)}
    else:
        wanted = request.GET.get("model", "")
        form = AnalyzeForm(initial={"model": wanted if wanted in dict(MODEL_CHOICES) else None})

    selected = form["model"].value()
    ctx["is_guest"] = not request.user.is_authenticated
    ctx["form"] = form
    ctx["model_options"] = [dict(id=k, checked=(selected == k), enabled=(k in settings.TOXISCAN_MODELS), **v)
                            for k, v in MODEL_INFO.items()]
    return render(request, "analyze.html", ctx)


# ------------------------------------------------------------------ history (always the signed-in user's own records)
def _filtered_predictions(user, data: dict):
    qs = Prediction.objects.filter(owner=user).select_related("model_version", "batch").prefetch_related("categories")
    if data.get("q"):
        qs = qs.filter(input_text__icontains=data["q"])
    if data.get("model"):
        qs = qs.filter(model_id=data["model"])
    if data.get("language"):
        qs = qs.filter(language=data["language"])
    outcome = data.get("outcome")
    if outcome == "toxic":
        qs = qs.filter(scored=True, is_toxic=True)
    elif outcome == "non_toxic":
        qs = qs.filter(scored=True, is_toxic=False)
    elif outcome == "not_analysed":
        qs = qs.filter(Q(scored=False) | Q(is_toxic__isnull=True))
    if data.get("category"):
        qs = qs.filter(categories__name=data["category"], categories__flagged=True)
    if data.get("source") == "single":
        qs = qs.filter(batch__isnull=True)
    elif data.get("source") == "batch":
        qs = qs.filter(batch__isnull=False)
    if data.get("date_from"):
        qs = qs.filter(created_at__date__gte=data["date_from"])
    if data.get("date_to"):
        qs = qs.filter(created_at__date__lte=data["date_to"])
    return qs


@login_required
@never_cache
@require_GET
def history(request):
    form = HistoryFilterForm(request.GET or None)
    filters = form.cleaned_data if form.is_bound and form.is_valid() else {}
    total = Prediction.objects.filter(owner=request.user).count()
    page = Paginator(_filtered_predictions(request.user, filters), settings.TOXISCAN_HISTORY_PAGE_SIZE).get_page(request.GET.get("page"))
    params = request.GET.copy()
    params.pop("page", None)
    return render(request, "analyzer/history.html", {
        "form": form, "page": page, "total": total, "filtered": bool(filters and any(filters.values())),
        "querystring": params.urlencode()})


@login_required
@never_cache
@require_GET
def history_detail(request, pk):
    prediction = get_object_or_404(Prediction.objects.select_related("model_version", "batch"), pk=pk, owner=request.user)
    return render(request, "analyzer/history_detail.html", {
        "prediction": prediction, "result": presenters.build_result(prediction.result or {}),
        "script_note": script_note(prediction.input_text, prediction.model_id)})


@login_required
@never_cache
@require_GET
def history_summary(request):
    """Chart data computed from the signed-in user's own stored predictions."""
    rows = (Prediction.objects.filter(owner=request.user).values("model_id", "scored", "is_toxic").annotate(n=Count("id")))
    table = {m: {"toxic": 0, "non_toxic": 0, "not_analysed": 0} for m in "ABC"}
    for r in rows:
        key = "not_analysed" if (not r["scored"] or r["is_toxic"] is None) else ("toxic" if r["is_toxic"] else "non_toxic")
        table[r["model_id"]][key] += r["n"]
    labels = {"toxic": "Predicted toxic", "non_toxic": "Predicted non-toxic", "not_analysed": "Not analysed"}
    return JsonResponse({"labels": [f"Model {m}" for m in "ABC"],
                         "datasets": [{"key": k, "label": labels[k], "data": [table[m][k] for m in "ABC"]} for k in labels]})


# ------------------------------------------------------------------ batch CSV
@login_required
@never_cache
@require_http_methods(["GET", "POST"])
def batch_new(request):
    if request.method == "POST":
        # Refuse an oversized upload before Django reads (and stores) the body.
        try:
            declared = int(request.META.get("CONTENT_LENGTH") or 0)
        except ValueError:
            declared = 0
        if declared > settings.TOXISCAN_BATCH_MAX_BYTES + 64 * 1024:
            ctx = _batch_ctx(BatchUploadForm())
            ctx["upload_error"] = f"The upload is larger than the {settings.TOXISCAN_BATCH_MAX_BYTES:,}-byte limit."
            return render(request, "analyzer/batch_new.html", ctx, status=413)
        form = BatchUploadForm(request.POST, request.FILES)
        if form.is_valid():
            upload = form.cleaned_data["file"]
            try:
                job = batch_service.run_batch(request.user, upload.name, upload.read(), form.cleaned_data["model"])
            except batch_service.BatchFileError as exc:
                form.add_error("file", str(exc))
            else:
                if job.status == BatchJob.Status.FAILED:
                    messages.error(request, f"The batch could not be analysed: {job.failure_reason}")
                else:
                    messages.success(request, "The batch was analysed. You can review the rows and download the results below.")
                return redirect("analyzer:batch_detail", pk=job.pk)
    else:
        form = BatchUploadForm(initial={"model": request.GET.get("model") if request.GET.get("model") in dict(MODEL_CHOICES) else None})
    return render(request, "analyzer/batch_new.html", _batch_ctx(form))


def _batch_ctx(form):
    selected = form["model"].value()
    return {"form": form, "max_bytes": settings.TOXISCAN_BATCH_MAX_BYTES, "max_rows": settings.TOXISCAN_BATCH_MAX_ROWS,
            "max_chars": settings.TOXISCAN_MAX_CHARS,
            "model_options": [dict(id=k, checked=(selected == k), enabled=(k in settings.TOXISCAN_MODELS), **v) for k, v in MODEL_INFO.items()]}


@login_required
@never_cache
@require_GET
def batch_list(request):
    page = Paginator(BatchJob.objects.filter(owner=request.user), 20).get_page(request.GET.get("page"))
    return render(request, "analyzer/batch_list.html", {"page": page})


@login_required
@never_cache
@require_GET
def batch_detail(request, pk):
    job = get_object_or_404(BatchJob, pk=pk, owner=request.user)
    page = Paginator(job.predictions.select_related("model_version").prefetch_related("categories").order_by("row_number"), 50).get_page(request.GET.get("page"))
    return render(request, "analyzer/batch_detail.html", {"job": job, "page": page})


@login_required
@never_cache
@require_GET
def batch_download(request, pk):
    job = get_object_or_404(BatchJob, pk=pk, owner=request.user)
    if job.status != BatchJob.Status.COMPLETED:
        messages.error(request, "Only a completed batch has results to download.")
        return redirect("analyzer:batch_detail", pk=job.pk)
    response = HttpResponse(batch_service.export_csv(job), content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="toxiscan_batch_{job.pk}_model{job.model_id}.csv"'
    response["X-Content-Type-Options"] = "nosniff"
    return response


@login_required
@require_GET
def batch_template(request):
    """A tiny example file with invented, neutral sentences, showing the expected columns."""
    body = "id,text\r\nexample-1,ajke ar kono kaj nai\r\nexample-2,আজকের আবহাওয়া খুব সুন্দর\r\n"
    response = HttpResponse("\ufeff" + body, content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = 'attachment; filename="toxiscan_batch_template.csv"'
    return response
