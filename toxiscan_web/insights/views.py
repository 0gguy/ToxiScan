from dataclasses import asdict

from django.http import Http404, JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from . import data, facts


@require_GET
def story(request):
    """Data Story: context, findings (charts), what they mean, and what is not known. Public research content."""
    order = ["category-prevalence", "clean-performance", "category-f1", "robustness", "consistency", "external", "comparisons"]
    charts = [data.build_chart(slug) for slug in order]
    return render(request, "insights/story.html", {
        "charts": charts, "eda": data.eda_questions(), "facts": facts,
        "split_rows": list(facts.SPLIT.items()),
        "n_unavailable": sum(1 for c in charts if not c.available),
    })


@require_GET
def chart_data(request, slug):
    """The data of one chart as JSON (the page's charts are drawn from these responses). The robustness chart takes ?condition=SYN|TYP."""
    if slug not in data.CHART_BUILDERS:
        raise Http404("unknown chart")
    params = {}
    if slug == "robustness":
        params["condition"] = request.GET.get("condition", "SYN")
    chart = data.build_chart(slug, **params)
    return JsonResponse(asdict(chart))


@require_GET
def model_card(request):
    return render(request, "insights/model_card.html", data.model_card_context())
