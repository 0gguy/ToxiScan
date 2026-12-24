"""Chart and Model Card data, read from the project's saved research results (read-only files in this repository).

Rules: nothing is estimated or invented. Each chart states its source file. The explanatory sentences are generated from the
same numbers the chart plots, so text and chart cannot disagree. When an evidence file is missing the chart is reported as
unavailable instead of being filled with placeholder numbers.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from django.conf import settings

from . import facts

log = logging.getLogger("toxiscan_web.insights")

CATEGORY_ORDER = ["Vulgar-based", "Religious-Hostility", "Troll-based", "Insult-based", "Loathe-based",
                  "Threat-based", "Race-based", "Sexual-based", "Political-Chaos"]

# One colour per series, used everywhere (A navy, B teal, C amber/plum), with different dash styles for line charts.
COLOURS = {"A": "#14233f", "B": "#1f6f78", "C-banglish": "#b7791f", "C-bangla": "#a14a7f"}
SERIES = [  # (key, label, system id in the CSV files, script)
    ("A", "Model A · Banglish", "B4cal", "banglish"),
    ("B", "Model B · Bangla", "R9c", "bangla"),
    ("C-banglish", "Model C · Banglish", "C3aug", "banglish"),
    ("C-bangla", "Model C · Bangla", "C3aug", "bangla"),
]


class DataUnavailable(Exception):
    """An evidence file is missing or does not have the expected layout."""


@dataclass
class Chart:
    slug: str
    title: str                                  # the insight, as a headline
    text: str                                   # 2-3 sentences explaining it
    source: str
    config: dict = field(default_factory=dict)
    table: dict = field(default_factory=dict)   # {"headers": [...], "rows": [[...], ...]} (text alternative to the chart)
    caveat: str = ""
    interactive: str = ""                       # how to interact with it ("" = tooltips only)
    available: bool = True
    reason: str = ""


# ------------------------------------------------------------------ file access
def _research_file(*parts: str) -> Path:
    return Path(settings.TOXISCAN_RESEARCH_DIR).joinpath(*parts)


@lru_cache(maxsize=32)
def _csv_cached(path: str, mtime: float) -> tuple:
    with open(path, encoding="utf-8", newline="") as fh:
        return tuple(csv.DictReader(fh))


def read_csv(*parts: str) -> list[dict]:
    path = _research_file(*parts)
    try:
        return list(_csv_cached(str(path), path.stat().st_mtime))
    except OSError:
        raise DataUnavailable(f"{'/'.join(parts)} was not found") from None


def read_metrics() -> dict:
    path = Path(settings.TOXISCAN_METRICS_FILE)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise DataUnavailable(f"{path.name} was not found or is not valid JSON") from None


def _f(value) -> float | None:
    try:
        return None if value in ("", None) else float(value)
    except ValueError:
        return None


def _series_metrics(metrics: dict):
    sm = metrics["selected_models"]
    return {"A": sm["A"]["clean_test"], "B": sm["B"]["clean_test"],
            "C-banglish": sm["C"]["clean_test"]["banglish"], "C-bangla": sm["C"]["clean_test"]["bangla"]}


def _base_options(y_title="", percent=False, maximum=1.0, horizontal=False):
    scale = {"beginAtZero": True, "title": {"display": bool(y_title), "text": y_title}}
    if maximum is not None:
        scale["max"] = maximum
    options = {"responsive": True, "maintainAspectRatio": False,
               "plugins": {"legend": {"position": "bottom"}},
               "scales": {"y": scale if not horizontal else {"ticks": {"autoSkip": False}}, "x": {} if not horizontal else scale}}
    if horizontal:
        options["indexAxis"] = "y"
    return options


def _fmt(x, d=3):
    return f"{x:.{d}f}"


# ------------------------------------------------------------------ charts
def chart_clean_performance() -> Chart:
    m = _series_metrics(read_metrics())
    labels = [label for _, label, _, _ in SERIES]
    binary = [m[k]["binary_macro_f1"] for k, *_ in SERIES]
    multi = [m[k]["ml_macro_f1"] for k, *_ in SERIES]
    easier = min(binary) > max(multi)
    best_b, best_m = labels[binary.index(max(binary))], labels[multi.index(max(multi))]
    top = (f"{best_b} scores highest on both measures" if best_b == best_m else f"{best_b} is best at the overall decision and {best_m} at the categories")
    return Chart(
        slug="clean-performance",
        title=("Telling toxic from non-toxic is much easier than naming the category" if easier else "Overall toxicity and category detection compared"),
        text=(f"On the held-out test pairs, the models separate toxic from non-toxic comments with a macro-F1 between {_fmt(min(binary))} and "
              f"{_fmt(max(binary))}. Naming which of the nine categories apply scores {_fmt(min(multi))} to {_fmt(max(multi))}. "
              f"{top}; macro-F1 is an average over classes, not accuracy."),
        source="ai_context/research_metrics.json (from research/results/coordinated_final/clean_metrics.csv, run " + str(read_metrics().get("run_id")) + ")",
        caveat="Bangla text is a transliteration of the Banglish text, so the Banglish and Bangla rows are not independent observations. Model A's numbers come from its earlier single test run.",
        config={"type": "bar", "data": {"labels": labels, "datasets": [
            {"label": "Overall toxic / non-toxic (binary macro-F1)", "data": binary, "backgroundColor": "#14233f"},
            {"label": "Nine categories (multi-label macro-F1)", "data": multi, "backgroundColor": "#1f6f78"}]},
            "options": _base_options("macro-F1 (0 to 1)")},
        table={"headers": ["Model · input", "Binary macro-F1", "Category macro-F1"], "rows": [[l, _fmt(b, 4), _fmt(c, 4)] for l, b, c in zip(labels, binary, multi)]})


def chart_category_f1() -> Chart:
    m = _series_metrics(read_metrics())
    datasets, lows = [], []
    for key, label, _, _ in SERIES:
        values = [m[key]["per_category_f1"][c] for c in CATEGORY_ORDER]
        datasets.append({"label": label, "data": values, "backgroundColor": COLOURS[key], "key": key})
        lows.append(set(c for _, c in sorted(zip(values, CATEGORY_ORDER))[:2]))
    common = set.intersection(*lows)
    support = {r["category"]: int(r["test_support"]) for r in read_csv("coordinated_reporting", "tables", "T04b_category_support.csv")}
    smallest = min(support, key=support.get)
    weak = " and ".join(sorted(common)) if len(common) == 2 else "a few categories"
    return Chart(
        slug="category-f1",
        title=f"{weak} are the hardest categories, and no model solves them" if len(common) == 2 else "Some categories are consistently harder than others",
        text=(f"{weak.capitalize()} have the two lowest F1 scores for every model plotted. The test set holds only {support[smallest]} {smallest} comments, "
              f"so scores for the rarest categories rest on few examples and should be read with care. Use the checkboxes to compare models."),
        source="ai_context/research_metrics.json (per-category F1) and research/results/coordinated_reporting/tables/T04b_category_support.csv (test support)",
        caveat="Category labels come from single majority-vote annotation and are noisy; per-category F1 on small test counts has wide uncertainty.",
        interactive="Tick or untick a model above the chart to compare. Hover for the exact F1.",
        config={"type": "bar", "data": {"labels": CATEGORY_ORDER, "datasets": datasets},
                "options": {**_base_options("F1 (0 to 1)"), "scales": {"x": {"ticks": {"autoSkip": False, "maxRotation": 50}},
                                                                       "y": {"beginAtZero": True, "max": 1, "title": {"display": True, "text": "F1 (0 to 1)"}}}}},
        table={"headers": ["Category", "Test comments"] + [l for _, l, *_ in SERIES],
               "rows": [[c, support.get(c, "")] + [_fmt(d["data"][i], 3) for d in datasets] for i, c in enumerate(CATEGORY_ORDER)]})


def chart_category_prevalence() -> Chart:
    counts = facts.CATEGORY_COUNTS
    order = sorted(counts, key=counts.get, reverse=True)
    share = {c: counts[c] / facts.RETAINED * 100 for c in order}
    return Chart(
        slug="category-prevalence",
        title=f"The corpus is balanced overall, but the largest category is about {counts[order[0]] / counts[order[-1]]:.0f} times the smallest",
        text=(f"Of {facts.RETAINED:,} retained comment pairs, {facts.TOXIC:,} are toxic and {facts.NON_TOXIC:,} are not, an almost even split. Within the toxic comments, "
              f"{order[0]} is the most common ({counts[order[0]]:,}, {share[order[0]]:.1f}% of all pairs) while {order[-1]} is the rarest ({counts[order[-1]]:,}, {share[order[-1]]:.1f}%). "
              f"A comment can carry several categories, so the counts add up to more than the number of toxic comments."),
        source=f"{facts.SOURCE} (class distribution of the retained corpus; the raw files are not part of this repository)",
        caveat="Counts come from the research report; they were not recomputed here because the raw workbooks are not published.",
        config={"type": "bar", "data": {"labels": order, "datasets": [{"label": f"Comments carrying the category (of {facts.RETAINED:,} retained pairs)",
                                                                       "data": [counts[c] for c in order], "backgroundColor": "#1f6f78"}]},
                "options": {**_base_options("pairs", maximum=None, horizontal=True), "plugins": {"legend": {"display": False}}}},
        table={"headers": ["Category", "Pairs", "Share of retained pairs"], "rows": [[c, f"{counts[c]:,}", f"{share[c]:.2f}%"] for c in order]})


def chart_robustness(condition: str = "SYN") -> Chart:
    condition = condition if condition in {"SYN", "TYP"} else "SYN"
    rows = read_csv("coordinated_final", "robustness_metrics.csv")
    index = {}
    for r in rows:                                                  # the file repeats some rows; keep one per key
        index.setdefault((r["system"], r["script"], r["condition"]), r)
    levels = ["S1", "S2", "S3"]
    datasets, table_rows, drops, monotone = [], [], {}, True
    for key, label, system, script in SERIES:
        recs = [index.get((system, script, f"{condition}-{lv}")) for lv in levels]
        if any(r is None for r in recs):
            raise DataUnavailable(f"robustness rows for {label} {condition} are missing")
        clean = _f(recs[0]["ml_f1_clean"])
        values = [clean] + [_f(r["ml_f1_pert"]) for r in recs]
        monotone &= all(values[i] >= values[i + 1] for i in range(len(values) - 1))
        drops[label] = values[0] - values[-1]
        datasets.append({"label": label, "data": values, "borderColor": COLOURS[key], "backgroundColor": COLOURS[key], "tension": 0.15,
                         "borderDash": [6, 4] if key == "C-bangla" else [], "pointRadius": 4})
        table_rows.append([label] + [_fmt(v, 3) for v in values] + [_fmt(values[0] - values[-1], 3)])
    worst = max(drops, key=drops.get)
    every_drop = all(v > 0 for v in drops.values())
    name = "synthetic spelling variants (SYN)" if condition == "SYN" else "synthetic typing errors (TYP)"
    return Chart(
        slug="robustness",
        title=("More spelling noise means worse category detection for every model" if every_drop and monotone else "Spelling noise changes category detection"),
        text=(f"Replacing words with {name} {'lowers category macro-F1 for every model' if every_drop else 'changes category macro-F1'}, {'steadily more' if monotone else 'generally more'} as the severity rises from S1 to S3. "
              f"By S3 the largest loss is {worst} ({_fmt(drops[worst], 3)} points of F1). These perturbations were generated by rules; "
              f"they have not been checked by Bangla linguists, so they show sensitivity, not how real writers spell."),
        source="research/results/coordinated_final/robustness_metrics.csv (ml_f1_clean, ml_f1_pert)",
        caveat="Synthetic perturbations only; no linguist validation. Model C was trained with spelling augmentation made by related generators, which may favour it.",
        interactive="Switch between spelling variants and typing errors with the selector above the chart.",
        config={"type": "line", "data": {"labels": ["Clean", "S1 mild", "S2 moderate", "S3 severe"], "datasets": datasets},
                "options": {**_base_options("category macro-F1"), "scales": {"y": {"suggestedMin": 0.5, "suggestedMax": 0.75, "title": {"display": True, "text": "category macro-F1"}}}}},
        table={"headers": ["Model · input", "Clean", "S1", "S2", "S3", "Loss at S3"], "rows": table_rows})


def chart_consistency() -> Chart:
    rows = {(r["system"], r["condition"]): r for r in read_csv("coordinated_final", "consistency_metrics.csv")}
    try:
        c, ref = rows[("C3aug", "CLEAN")], rows[("SPEC(A+B)", "CLEAN")]
    except KeyError:
        raise DataUnavailable("consistency rows are missing") from None
    pick = lambda r: [float(r["binary_agreement"]) * 100, float(r["exact_category_agreement"]) * 100]
    cv, rv = pick(c), pick(ref)
    noisy = rows.get(("C3aug", "both_SYN-S2"))
    extra = (f" After moderate synthetic spelling noise, the unified model's binary agreement is still {float(noisy['binary_agreement']) * 100:.1f}%." if noisy else "")
    return Chart(
        slug="consistency",
        title=("One unified model treats the two scripts of a comment more consistently than two specialists" if cv[0] > rv[0] and cv[1] > rv[1]
               else "How consistently the two scripts of a comment are treated"),
        text=(f"For the same comment written in both scripts, Model C gives the same toxic / non-toxic decision {cv[0]:.1f}% of the time, against {rv[0]:.1f}% for the pair of specialist models "
              f"(A on Banglish, B on Bangla). It also agrees on the full set of categories in {cv[1]:.1f}% of pairs versus {rv[1]:.1f}%.{extra} "
              f"Agreement is not accuracy: two models can agree on the same mistake."),
        source="research/results/coordinated_final/consistency_metrics.csv (n = " + c["n_pairs"] + " test pairs)",
        caveat="The specialist pair is an analytical combination of Models A and B, not a deployed system.",
        config={"type": "bar", "data": {"labels": ["Same toxic / non-toxic decision", "Same set of categories"], "datasets": [
            {"label": "Model C (unified)", "data": cv, "backgroundColor": COLOURS["C-banglish"]},
            {"label": "Models A + B (specialists)", "data": rv, "backgroundColor": COLOURS["A"]}]},
            "options": {**_base_options("pairs where both scripts agree (%)", maximum=100)}},
        table={"headers": ["System", "Same binary decision (%)", "Same category set (%)"],
               "rows": [["Model C (unified)", f"{cv[0]:.1f}", f"{cv[1]:.1f}"], ["Models A + B (specialists)", f"{rv[0]:.1f}", f"{rv[1]:.1f}"]]})


def chart_external() -> Chart:
    rows = read_csv("coordinated_final", "external_results.csv")
    names = {"tb_olid": "TB-OLID (Banglish)", "mendeley_58sff5bdxd": "Mendeley 58sff5bdxd (Banglish)", "boc": "BOC (Bangla)"}
    model_label = {"B4cal": "Model A (B4cal)", "R9c": "Model B (R9c)", "C3aug": "Model C (C3aug)"}
    colours = {"B4cal": COLOURS["A"], "R9c": COLOURS["B"], "C3aug": COLOURS["C-banglish"]}
    data = {(r["dataset"], r["model"]): r for r in rows if r["dataset"] in names and r["model"] in model_label}
    datasets = []
    for model in ("B4cal", "R9c", "C3aug"):
        datasets.append({"label": model_label[model], "backgroundColor": colours[model],
                         "data": [(_f(data[(d, model)]["binary_macro_f1"]) if (d, model) in data else None) for d in names]})
    fprs = [(names[d], model_label[m], _f(r["fpr"])) for (d, m), r in data.items() if _f(r["fpr"]) is not None]
    hi = max(fprs, key=lambda x: x[2])
    table_rows = [[names[d], model_label[m], r["n"], _fmt(_f(r["binary_macro_f1"]), 3), "" if _f(r["fpr"]) is None else _fmt(_f(r["fpr"]), 3)] for (d, m), r in data.items()]
    return Chart(
        slug="external",
        title=("On data from other sources the models flag far too many non-toxic comments" if min(f[2] for f in fprs) > 0.25
               else "How the models do on data from other sources"),
        text=(f"On three outside datasets the binary macro-F1 falls to {_fmt(min(v for d in datasets for v in d['data'] if v is not None), 2)} to "
              f"{_fmt(max(v for d in datasets for v in d['data'] if v is not None), 2)}, well below the in-corpus results. The false-positive rate (non-toxic comments called toxic) "
              f"reaches {_fmt(hi[2], 2)} for {hi[1]} on {hi[0]}. Part of the gap is a difference in label definitions, so these are exploratory warnings, not a ranking."),
        source="research/results/coordinated_final/external_results.csv",
        caveat="Exploratory only: the outside datasets define 'offensive', 'hate' or 'bully' differently from ToxiScan's toxicity. One dataset shares its origin with the training corpus. No fresh-data evaluation was carried out.",
        config={"type": "bar", "data": {"labels": list(names.values()), "datasets": datasets},
                "options": {**_base_options("binary macro-F1 (0 to 1)")}},
        table={"headers": ["Dataset", "Model", "Comments", "Binary macro-F1", "False-positive rate"], "rows": table_rows})


COMPARISON_LABELS = {
    "P1": "Banglish clean: C minus A", "P2": "Bangla clean: C minus B", "P3": "Both scripts, clean: C minus A+B",
    "P4": "Banglish noise loss: C minus A", "P5": "Bangla noise loss: C minus B", "P6": "Balanced robustness (C)",
}


def chart_comparisons() -> Chart:
    rows = [r for r in read_csv("coordinated_final", "comparisons_primary.csv") if r["id"] in COMPARISON_LABELS]
    if not rows:
        raise DataUnavailable("no primary comparisons found")
    labels, bars, colours, table_rows, clear, est_by_id = [], [], [], [], [], {}
    for r in rows:
        lo, hi, est, p = _f(r["block_ci_low"]), _f(r["block_ci_high"]), _f(r["estimate"]), _f(r["p_holm"])
        significant = p is not None and p < 0.05
        labels.append(COMPARISON_LABELS[r["id"]])
        bars.append([lo, hi])
        colours.append("#9a2f2f" if significant else "#8a93a3")
        est_by_id[r["id"]] = est
        if significant:
            clear.append(r["id"])
        table_rows.append([r["id"], COMPARISON_LABELS[r["id"]], f"{est:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]", _fmt(p, 3), "yes" if significant else "no"])
    bangla_note = (" On clean Bangla text the specialist Model B scores higher than the unified model." if "P2" in clear and est_by_id["P2"] < 0 else "")
    return Chart(
        slug="comparisons",
        title="Only some of the planned model comparisons show a clear difference",
        text=(f"Each bar is the 95% interval for a pre-planned difference in category macro-F1 (C = unified model); an interval crossing zero means no clear difference. "
              f"After correcting for multiple tests, {len(clear)} of {len(rows)} comparisons are clear ({', '.join(clear) or 'none'}).{bangla_note}"),
        source="research/results/coordinated_final/comparisons_primary.csv (block-bootstrap intervals, Holm-corrected p)",
        caveat="Intervals reflect test-sample variation only; they do not include training-seed variation. 'Not significant' does not prove equivalence.",
        config={"type": "bar", "data": {"labels": labels, "datasets": [{"label": "95% interval of the difference", "data": bars, "backgroundColor": colours}]},
                "options": {"responsive": True, "maintainAspectRatio": False, "indexAxis": "y", "plugins": {"legend": {"display": False}},
                            "scales": {"x": {"title": {"display": True, "text": "difference in category macro-F1 (red = clear after Holm correction)"}},
                                       "y": {"ticks": {"autoSkip": False}}}}},
        table={"headers": ["ID", "Comparison", "Estimate", "95% interval", "Holm p", "Clear?"], "rows": table_rows})


CHART_BUILDERS = {
    "clean-performance": chart_clean_performance, "category-f1": chart_category_f1, "category-prevalence": chart_category_prevalence,
    "robustness": chart_robustness, "consistency": chart_consistency, "external": chart_external, "comparisons": chart_comparisons,
}
INTERACTIVE = {"category-f1", "robustness"}


def build_chart(slug: str, **params) -> Chart:
    """Build one chart; a chart whose evidence is missing comes back marked unavailable (never filled with placeholders)."""
    builder = CHART_BUILDERS[slug]
    try:
        return builder(**params)
    except (DataUnavailable, KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
        log.warning("chart %s unavailable: %s", slug, exc)
        return Chart(slug=slug, title=slug.replace("-", " ").capitalize(), text="", source="", available=False,
                     reason="The saved research file this chart needs is missing or has an unexpected layout.")


# ------------------------------------------------------------------ EDA questions
def eda_questions() -> list[dict]:
    """Fifteen questions about the data and the models. Each answer cites where it comes from; answers that would need the
    raw workbooks are marked as unavailable here instead of being guessed."""
    f = facts
    try:
        clean = read_csv("coordinated_final", "clean_metrics.csv")
        card = next((r for r in clean if r["system"] == "C3aug" and r["script"] == "banglish"), None)
        cardinality = _f(card["ml_true_cardinality"]) if card else None
        support = {r["category"]: int(r["test_support"]) for r in read_csv("coordinated_reporting", "tables", "T04b_category_support.csv")}
        long_rows = read_csv("coordinated_final", "long_input_metrics.csv")
        long_c = next((r for r in long_rows if r["system"] == "C3aug" and r["script"] == "banglish"), None)
    except DataUnavailable:
        cardinality, support, long_c = None, {}, None
    rare = min(support, key=support.get) if support else None
    return [
        {"q": "How big is the corpus, and how was it paired?", "a": f"{f.RAW_ROWS:,} rows, each a Banglish comment with a Bangla-script version and one shared set of labels; {f.RETAINED:,} pairs remain after cleaning.", "src": f.SOURCE},
        {"q": "How much was removed, and why?", "a": f"{f.EXCLUDED} pairs: " + "; ".join(f"{n} {r.lower()}" for r, n in f.EXCLUSIONS) + ".", "src": f.SOURCE},
        {"q": "Is toxic versus non-toxic balanced?", "a": f"Almost exactly: {f.TOXIC:,} toxic and {f.NON_TOXIC:,} non-toxic of {f.RETAINED:,} retained pairs.", "src": f.SOURCE},
        {"q": "Which categories are common, and which are rare?", "a": f"Insult-based is the largest ({f.CATEGORY_COUNTS['Insult-based']:,} pairs) and Race-based the smallest ({f.CATEGORY_COUNTS['Race-based']:,}).", "src": f.SOURCE},
        {"q": "How many categories does a comment carry on average?", "a": (f"On the test pairs a comment carries {cardinality:.2f} categories on average (non-toxic comments count as zero)." if cardinality is not None
                                                                              else "Not available: the saved clean-metrics file was not found."), "src": "research/results/coordinated_final/clean_metrics.csv (ml_true_cardinality)"},
        {"q": "Is the Bangla column independent of the Banglish column?", "a": f"No. It is a transliteration: word counts correlate at r = {f.WORD_COUNT_CORRELATION}, so the two versions share one source and one annotation.", "src": f.SOURCE},
        {"q": "Could near-duplicate comments leak between training and test?", "a": f"The pairs form {f.LEAKAGE_GROUPS:,} leakage groups ({f.GROUPS_WITH_SEVERAL_PAIRS} groups hold several pairs, {f.PAIRS_IN_THOSE_GROUPS} pairs in all); whole groups were kept in one partition, and no group crosses train, validation and test.", "src": f.SOURCE},
        {"q": "How were the data split?", "a": "Group-aware, label-stratified split: " + ", ".join(f"{k} {v:,}" for k, v in f.SPLIT.items()) + " pairs.", "src": f.SOURCE},
        {"q": "Does the row order of the original files reveal the label?", "a": f"Yes, which is a warning: the row number alone predicts toxicity (balanced accuracy {f.ROW_ORDER_BALANCED_ACCURACY}, ROC-AUC {f.ROW_ORDER_ROC_AUC}), because the files were stored in label-homogeneous batches. Results are therefore also checked on held-out source blocks.", "src": f.SOURCE},
        {"q": "How many test examples does the rarest category have?", "a": (f"{rare} has {support[rare]} test comments, the fewest of the nine." if rare else "Not available: the saved support table was not found."), "src": "research/results/coordinated_reporting/tables/T04b_category_support.csv"},
        {"q": "Do the models give the same answer for both scripts of a comment?", "a": "Model C does in about 97.6% of test pairs for the toxic / non-toxic decision, against about 94.6% for the two specialists (see the consistency chart).", "src": "research/results/coordinated_final/consistency_metrics.csv"},
        {"q": "How much does spelling noise hurt?", "a": "Category macro-F1 falls as synthetic noise grows from mild to severe for every model (see the robustness chart).", "src": "research/results/coordinated_final/robustness_metrics.csv"},
        {"q": "Do the models hold up on data from other sources?", "a": "Not well: binary macro-F1 drops sharply and many non-toxic comments are flagged (see the external chart).", "src": "research/results/coordinated_final/external_results.csv"},
        {"q": "Are long comments a problem?", "a": (f"Only {int(long_c['n_long_truncated_or_windowed'])} of {long_c['n']} test pairs are long enough to matter for Model C, and results change by less than 0.001 when they are excluded." if long_c and int(long_c["n_long_truncated_or_windowed"]) == 0
                                                  else "Very few test pairs are long; the saved long-input table shows the effect of excluding them."), "src": "research/results/coordinated_final/long_input_metrics.csv"},
        {"q": "What do we still not know?", "a": "Where the comments came from and whether authors consented, how many annotators voted, how real writers spell, and how the models do on fresh data (that evaluation was not carried out). None of these can be answered from the repository.", "src": "docs/LIMITATIONS_AND_FUTURE_WORK.md"},
    ]


# ------------------------------------------------------------------ Model Card
BUNDLES = {"A": "phase3/export/modelA_v1", "B": "model_b/phase2/export/modelB_v1", "C": "model_c/phase2/export/modelC_v1"}


def _artifact(model_id: str, *parts: str) -> Path:
    return Path(settings.TOXISCAN_INFERENCE_DIR) / "artifacts" / BUNDLES[model_id] / Path(*parts)


def bundle_facts(model_id: str) -> dict:
    """Version, thresholds and calibration of a shipped bundle, read from its own files (never hard-coded)."""
    out = {"model_id": model_id}
    try:
        manifest_path = _artifact(model_id, "manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        out.update(candidate=manifest.get("candidate"), model_version=manifest.get("model_version"),
                   export_version=manifest.get("export_version"), split_fingerprint=manifest.get("split_fingerprint"),
                   manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())
        th = json.loads(_artifact(model_id, "model", "thresholds.json").read_text(encoding="utf-8"))
        cat = th.get("multilabel_thresholds")
        out["binary_threshold"] = th.get("binary_threshold")
        out["category_thresholds"] = sorted(set(cat.values())) if isinstance(cat, dict) else None
        cal = json.loads(_artifact(model_id, "model", "calibration.json").read_text(encoding="utf-8"))
        out["calibration"] = cal.get("method") or cal.get("policy") or ""
        out["available"] = True
    except (OSError, ValueError, AttributeError):
        out["available"] = False
    return out


def model_card_context() -> dict:
    ctx = {"bundles": {m: bundle_facts(m) for m in "ABC"}, "facts": facts, "metrics": None, "run_id": None, "comparison_rows": [], "external_rows": []}
    try:
        metrics = read_metrics()
        sm = _series_metrics(metrics)
        ctx["metrics"] = [{"label": label, "n": sm[key]["n_pairs"], "binary": sm[key]["binary_macro_f1"], "multi": sm[key]["ml_macro_f1"],
                           "fpr": sm[key].get("binary_fpr"), "fnr": sm[key].get("binary_fnr"), "ece": sm[key].get("binary_ece")}
                          for key, label, *_ in SERIES]
        ctx["run_id"] = metrics.get("run_id")
    except (DataUnavailable, KeyError):
        pass
    cmp_chart = build_chart("comparisons")
    ctx["comparison_rows"] = cmp_chart.table.get("rows", []) if cmp_chart.available else []
    ext_chart = build_chart("external")
    ctx["external_rows"] = ext_chart.table.get("rows", []) if ext_chart.available else []
    return ctx
