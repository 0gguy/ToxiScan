from django.test import SimpleTestCase

from analyzer import presenters
from analyzer.scripts import script_note, script_profile
from . import factories as F


class PresenterTests(SimpleTestCase):
    def test_scored_toxic(self):
        v = presenters.build_result(F.scored("B", toxic=True, p=0.95, flagged=["Threat-based"]))
        self.assertEqual((v["state"], v["headline"], v["scored"]), ("toxic", "Predicted toxic", True))
        self.assertEqual(v["binary"]["probability_text"], "0.950")
        self.assertEqual(v["binary"]["threshold_text"], "0.80")
        self.assertEqual(v["flagged_categories"], ["Threat-based"])
        self.assertEqual([c["name"] for c in v["categories"]], F.CATEGORY_ORDER)

    def test_scored_non_toxic(self):
        v = presenters.build_result(F.scored("A", toxic=False))
        self.assertEqual((v["state"], v["headline"]), ("non_toxic", "Predicted non-toxic"))

    def test_unscored_is_not_analysed_and_has_no_numbers(self):
        v = presenters.build_result(F.unscored("A", "too_long"))
        self.assertEqual((v["state"], v["scored"], v["binary"], v["categories"]), ("not_analysed", False, None, []))
        self.assertIn("2,000", v["reason"])

    def test_incomplete_scored_result_is_not_shown_as_a_prediction(self):
        broken = F.scored("A")
        broken["binary"] = None
        v = presenters.build_result(broken)
        self.assertEqual((v["state"], v["binary"]), ("not_analysed", None))

    def test_unknown_status_is_reported_not_guessed(self):
        r = F.unscored("C", "something_new")
        self.assertIn("something_new", presenters.build_result(r)["reason"])

    def test_only_existing_categories_are_listed(self):
        r = F.scored("A")
        del r["categories"]["Race-based"]
        names = [c["name"] for c in presenters.build_result(r)["categories"]]
        self.assertNotIn("Race-based", names)
        self.assertEqual(len(names), 8)

    def test_decision_confidence_is_not_displayed(self):
        v = presenters.build_result(F.scored("C"))
        self.assertNotIn("decision_confidence", str(v))

    def test_values_are_not_recomputed(self):
        r = F.scored("A", toxic=True, p=0.3)                      # probability below threshold but the model said toxic
        v = presenters.build_result(r)
        self.assertEqual(v["state"], "toxic")                    # the model's decision wins; we never re-threshold


class ScriptNoteTests(SimpleTestCase):
    def test_profile(self):
        self.assertEqual(script_profile("abc আমি"), {"bengali": 3, "latin": 3})

    def test_notes(self):
        self.assertIsNotNone(script_note("আমি", "A"))
        self.assertIsNotNone(script_note("ami", "B"))
        self.assertIsNotNone(script_note("আমি ami", "B"))
        self.assertIsNotNone(script_note("আমি ami", "C"))
        self.assertIsNone(script_note("ami tomake", "A"))
        self.assertIsNone(script_note("ami tomake", "C"))
        self.assertIsNone(script_note("আমি", "B"))
        self.assertIsNone(script_note("😀😀", "A"))
