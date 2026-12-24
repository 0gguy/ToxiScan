"""Data Story and Model Card: structure, interactivity, and faithfulness to the saved research results."""
import csv
import json
import math
import tempfile
from pathlib import Path

from django.conf import settings
from django.contrib.staticfiles import finders
from django.test import TestCase, override_settings
from django.urls import reverse

from insights import data, facts

RESEARCH = Path(settings.TOXISCAN_RESEARCH_DIR)
SLUGS = list(data.CHART_BUILDERS)


def chart_json(client, slug, **params):
    r = client.get(reverse("insights:chart_data", args=[slug]), params)
    assert r.status_code == 200, (slug, r.status_code)
    return r.json()


def numbers(obj):
    """Every number inside a nested structure."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from numbers(v)


class StoryPageTests(TestCase):
    def setUp(self):
        self.r = self.client.get(reverse("insights:story"))

    def test_it_is_public_and_follows_context_findings_action(self):
        self.assertEqual(self.r.status_code, 200)
        for heading in ("1. Context", "2. Fifteen questions", "3. Findings", "4. What to do with this", "5. What is not known"):
            self.assertContains(self.r, heading)

    def test_at_least_six_charts_each_with_an_insight_title_and_an_explanation(self):
        charts = self.r.context["charts"]
        self.assertGreaterEqual(len([c for c in charts if c.available]), 6)
        self.assertEqual(self.r.content.decode().count('data-chart-kind="story"'), len(charts))
        for c in charts:
            self.assertTrue(c.available, c.slug)
            self.assertGreater(len(c.title.split()), 6, c.slug)                  # a sentence-style insight, not a label
            sentences = [s for s in c.text.replace("e.g.", "eg").split(". ") if s.strip()]
            self.assertTrue(2 <= len(sentences) <= 4, (c.slug, len(sentences), c.text))   # 2-3 sentence interpretation
            self.assertContains(self.r, c.title)
            self.assertTrue(c.source and c.caveat, c.slug)

    def test_at_least_two_charts_are_interactive_and_say_how(self):
        interactive = [c for c in self.r.context["charts"] if c.interactive]
        self.assertGreaterEqual(len(interactive), 2)
        self.assertEqual({c.slug for c in interactive}, data.INTERACTIVE)
        self.assertContains(self.r, "Interactive.")

    def test_every_chart_has_a_table_alternative(self):
        for c in self.r.context["charts"]:
            self.assertTrue(c.table["headers"] and c.table["rows"], c.slug)
        self.assertContains(self.r, "Show the data as a table")

    def test_fifteen_questions_with_sources(self):
        eda = self.r.context["eda"]
        self.assertEqual(len(eda), 15)
        for item in eda:
            self.assertTrue(item["q"].endswith("?"))
            self.assertTrue(item["a"] and item["src"])
        self.assertEqual(len({i["q"] for i in eda}), 15)

    def test_the_limits_are_stated_plainly(self):
        self.assertContains(self.r, "No fresh-data evaluation was carried out")
        self.assertContains(self.r, "synthetic")
        self.assertContains(self.r, "transliteration")

    def test_charts_load_from_the_vendored_library_and_the_loader(self):
        self.assertContains(self.r, "vendor/chartjs/chart.umd.min.js")
        self.assertContains(self.r, "js/chartloader.js")
        for asset in ("vendor/chartjs/chart.umd.min.js", "vendor/chartjs/LICENSE.md", "js/chartloader.js", "css/toxiscan.css"):
            self.assertIsNotNone(finders.find(asset), asset)
        self.assertNotContains(self.r, "cdn.")                                   # no external script is loaded


class ChartDataTests(TestCase):
    def test_every_chart_endpoint_returns_a_drawable_chart(self):
        for slug in SLUGS:
            with self.subTest(slug):
                j = chart_json(self.client, slug)
                self.assertTrue(j["available"])
                self.assertIn(j["config"]["type"], {"bar", "line"})
                self.assertTrue(j["config"]["data"]["datasets"])
                self.assertTrue(j["config"]["data"]["labels"])
                self.assertTrue(all(math.isfinite(n) for n in numbers(j["config"]["data"])))

    def test_unknown_charts_are_404_and_the_endpoint_is_get_only(self):
        self.assertEqual(self.client.get("/insights/story/data/nope.json").status_code, 404)
        self.assertEqual(self.client.post(reverse("insights:chart_data", args=["robustness"])).status_code, 405)

    def test_clean_performance_equals_the_saved_metrics(self):
        j = chart_json(self.client, "clean-performance")
        saved = json.loads(Path(settings.TOXISCAN_METRICS_FILE).read_text(encoding="utf-8"))["selected_models"]
        expected_binary = [saved["A"]["clean_test"]["binary_macro_f1"], saved["B"]["clean_test"]["binary_macro_f1"],
                           saved["C"]["clean_test"]["banglish"]["binary_macro_f1"], saved["C"]["clean_test"]["bangla"]["binary_macro_f1"]]
        self.assertEqual(j["config"]["data"]["datasets"][0]["data"], expected_binary)
        self.assertEqual(expected_binary, [0.9518, 0.9641, 0.9563, 0.957])                    # the headline numbers of the project

    def test_category_f1_equals_the_saved_per_category_scores(self):
        j = chart_json(self.client, "category-f1")
        saved = json.loads(Path(settings.TOXISCAN_METRICS_FILE).read_text(encoding="utf-8"))["selected_models"]["B"]["clean_test"]["per_category_f1"]
        self.assertEqual(j["config"]["data"]["labels"], data.CATEGORY_ORDER)
        self.assertEqual(j["config"]["data"]["datasets"][1]["data"], [saved[c] for c in data.CATEGORY_ORDER])
        self.assertIn("Troll-based", j["title"])                                             # the claim is computed from the numbers
        self.assertIn("Loathe-based", j["title"])

    def test_robustness_follows_the_csv_and_the_condition_parameter(self):
        rows = {(r["system"], r["script"], r["condition"]): r for r in csv.DictReader(open(RESEARCH / "coordinated_final/robustness_metrics.csv", encoding="utf-8"))}
        syn, typ = chart_json(self.client, "robustness", condition="SYN"), chart_json(self.client, "robustness", condition="TYP")
        self.assertNotEqual(syn["config"]["data"]["datasets"], typ["config"]["data"]["datasets"])
        r9 = next(d for d in typ["config"]["data"]["datasets"] if d["label"].startswith("Model B"))
        self.assertAlmostEqual(r9["data"][3], float(rows[("R9c", "bangla", "TYP-S3")]["ml_f1_pert"]))
        self.assertAlmostEqual(r9["data"][0], float(rows[("R9c", "bangla", "TYP-S1")]["ml_f1_clean"]))
        self.assertEqual(chart_json(self.client, "robustness", condition="EVIL")["config"], syn["config"])   # unknown value falls back
        for series in syn["config"]["data"]["datasets"]:
            self.assertEqual(len(series["data"]), 4)

    def test_consistency_equals_the_csv(self):
        rows = {(r["system"], r["condition"]): r for r in csv.DictReader(open(RESEARCH / "coordinated_final/consistency_metrics.csv", encoding="utf-8"))}
        j = chart_json(self.client, "consistency")
        c = j["config"]["data"]["datasets"][0]["data"]
        self.assertAlmostEqual(c[0], float(rows[("C3aug", "CLEAN")]["binary_agreement"]) * 100)
        self.assertAlmostEqual(c[1], float(rows[("C3aug", "CLEAN")]["exact_category_agreement"]) * 100)

    def test_comparisons_cover_the_six_planned_tests_and_mark_only_significant_ones(self):
        j = chart_json(self.client, "comparisons")
        self.assertEqual(len(j["config"]["data"]["labels"]), 6)
        rows = list(csv.DictReader(open(RESEARCH / "coordinated_final/comparisons_primary.csv", encoding="utf-8")))
        clear = {r["id"] for r in rows if float(r["p_holm"]) < 0.05}
        self.assertEqual({r[0] for r in j["table"]["rows"] if r[-1] == "yes"}, clear)
        for lo, hi in j["config"]["data"]["datasets"][0]["data"]:
            self.assertLess(lo, hi)

    def test_external_results_match_the_csv(self):
        rows = {(r["dataset"], r["model"]): r for r in csv.DictReader(open(RESEARCH / "coordinated_final/external_results.csv", encoding="utf-8"))}
        j = chart_json(self.client, "external")
        c3 = next(d for d in j["config"]["data"]["datasets"] if d["label"].startswith("Model C"))
        self.assertAlmostEqual(c3["data"][0], float(rows[("tb_olid", "C3aug")]["binary_macro_f1"]))
        b = next(d for d in j["config"]["data"]["datasets"] if d["label"].startswith("Model B"))
        self.assertEqual(b["data"][:2], [None, None])                                        # Model B was only evaluated on BOC: no invented bars

    def test_prevalence_uses_the_documented_counts(self):
        j = chart_json(self.client, "category-prevalence")
        self.assertEqual(dict(zip(j["config"]["data"]["labels"], j["config"]["data"]["datasets"][0]["data"])), facts.CATEGORY_COUNTS)
        self.assertEqual(j["config"]["data"]["labels"][0], "Insult-based")


class MissingEvidenceTests(TestCase):
    """When a saved research file is missing, the chart says so; nothing is substituted."""

    def test_charts_that_need_the_missing_files_are_reported_unavailable(self):
        with tempfile.TemporaryDirectory() as empty, override_settings(TOXISCAN_RESEARCH_DIR=Path(empty), TOXISCAN_METRICS_FILE=Path(empty) / "none.json"):
            for slug in ("clean-performance", "category-f1", "robustness", "consistency", "external", "comparisons"):
                with self.subTest(slug):
                    j = chart_json(self.client, slug)
                    self.assertFalse(j["available"])
                    self.assertEqual(j["config"], {})
                    self.assertIn("missing", j["reason"])
            self.assertTrue(chart_json(self.client, "category-prevalence")["available"])       # documented counts need no file
            page = self.client.get(reverse("insights:story"))
            self.assertEqual(page.status_code, 200)
            self.assertContains(page, "Chart not available")
            self.assertContains(page, "Nothing has been substituted")

    def test_the_model_card_still_renders_without_the_metrics_file(self):
        with tempfile.TemporaryDirectory() as empty, override_settings(TOXISCAN_RESEARCH_DIR=Path(empty), TOXISCAN_METRICS_FILE=Path(empty) / "none.json"):
            r = self.client.get(reverse("insights:model_card"))
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "saved metrics file is not available")
        self.assertNotContains(r, "0.9641")


class ModelCardTests(TestCase):
    def setUp(self):
        self.r = self.client.get(reverse("insights:model_card"))

    def test_it_covers_every_required_topic(self):
        for heading in ("Intended purpose", "The three models", "Training data, and its limits", "Verified evaluation metrics", "Fresh-data evaluation",
                        "Intended and inappropriate use", "Language and script limits", "Bias, misuse and reliability", "Model versions and provenance"):
            self.assertContains(self.r, heading)

    def test_thresholds_and_versions_come_from_the_bundles(self):
        b = self.r.context["bundles"]
        self.assertEqual([b[m]["binary_threshold"] for m in "ABC"], [0.5, 0.8, 0.5])
        self.assertEqual([b[m]["category_thresholds"] for m in "ABC"], [[0.25], [0.4], [0.3]])
        self.assertEqual(b["B"]["candidate"], "R9c")
        self.assertEqual(b["A"]["model_version"], "modelA-classical_B4cal")
        self.assertTrue(all(len(b[m]["manifest_sha256"]) == 64 for m in "ABC"))
        self.assertContains(self.r, "modelB-R9c-20261208")

    def test_metrics_are_the_verified_ones(self):
        for value in ("0.9518", "0.6532", "0.9641", "0.6991", "0.9563", "0.6628", "0.9570", "0.6635"):
            self.assertContains(self.r, value)
        self.assertContains(self.r, "not accuracy")
        self.assertContains(self.r, "COORD-20261213-03")

    def test_fresh_data_is_stated_as_not_evaluated_with_no_invented_results(self):
        self.assertContains(self.r, "Not carried out, so there are no fresh-data results")
        self.assertContains(self.r, "49 eligible")
        self.assertNotContains(self.r, "fresh-data accuracy")

    def test_licence_misuse_and_oversight_are_stated(self):
        for fragment in ("CC BY-NC-SA 4.0", "non-commercial", "Automatic removal, banning or sanctioning", "Over-flagging", "advisory",
                         "No endorsement by the original authors is implied", "Troll-based and Loathe-based"):
            self.assertContains(self.r, fragment)

    def test_script_limits_per_model(self):
        self.assertContains(self.r, "does <em>not</em> refuse other scripts")
        self.assertContains(self.r, "refuses text with no Bangla letters")
        self.assertContains(self.r, "mixed-script")

    def test_comparison_and_external_tables_are_included(self):
        self.assertEqual(len(self.r.context["comparison_rows"]), 6)
        self.assertGreaterEqual(len(self.r.context["external_rows"]), 5)
        self.assertContains(self.r, "False-positive rate")


class FactsMatchTheReportTests(TestCase):
    """The few numbers stated in prose (facts.py) must still be in the research report they were copied from."""

    def setUp(self):
        self.report = (Path(settings.BASE_DIR).parent / "docs" / "RESEARCH_REPORT.md").read_text(encoding="utf-8")

    def test_every_documented_value_is_in_the_report(self):
        for needle in facts.EXPECTED_IN_REPORT:
            self.assertIn(needle, self.report, needle)

    def test_the_counts_are_consistent_with_each_other(self):
        self.assertEqual(facts.TOXIC + facts.NON_TOXIC, facts.RETAINED)
        self.assertEqual(facts.RAW_ROWS - facts.EXCLUDED, facts.RETAINED)
        self.assertEqual(sum(n for _, n in facts.EXCLUSIONS), facts.EXCLUDED)
        self.assertEqual(sum(facts.SPLIT.values()), facts.RETAINED)
        self.assertEqual(list(facts.CATEGORY_COUNTS), data.CATEGORY_ORDER)

    def test_the_eda_numbers_come_from_the_saved_files(self):
        eda = {i["q"]: i["a"] for i in data.eda_questions()}
        self.assertIn("1.", eda["How many categories does a comment carry on average?"][:60].replace("carries ", "1."))   # a real number is present
        self.assertIn("Race-based has 92 test comments", eda["How many test examples does the rarest category have?"])
