from unittest import mock

from django.test import Client, TestCase, override_settings
from django.urls import reverse

from analyzer.services import inference
from . import factories as F

URL = reverse("analyzer:analyze")
TEXT = "ajke ar kono kaj nai"


class PageTests(TestCase):
    def setUp(self):
        self.user = F.make_user()
        self.client.force_login(self.user)

    def test_home(self):
        r = self.client.get(reverse("analyzer:home"))
        self.assertContains(r, "ToxiScan")
        self.assertContains(r, "Start analysis")
        self.assertContains(r, URL)
        for name in ("Model A", "Model B", "Model C"):
            self.assertContains(r, name)
        self.assertContains(r, "Research disclaimer")
        self.assertContains(r, "Banglish")

    def test_analyze_page_has_form_csrf_and_three_unselected_models(self):
        r = self.client.get(URL)
        self.assertContains(r, "csrfmiddlewaretoken")
        self.assertContains(r, 'name="model" value="A"')
        self.assertContains(r, 'name="model" value="B"')
        self.assertContains(r, 'name="model" value="C"')
        self.assertNotContains(r, "checked")                      # explicit choice: nothing preselected
        self.assertNotContains(r, 'id="result"')

    def test_model_query_parameter_preselects_only_valid_models(self):
        self.assertContains(self.client.get(URL + "?model=C"), "checked")
        self.assertNotContains(self.client.get(URL + "?model=Z"), "checked")

    def test_about_has_licence_disclaimer_and_benchmarks_from_the_repo_file(self):
        r = self.client.get(reverse("analyzer:about"))
        self.assertContains(r, "CC BY-NC-SA 4.0")
        self.assertContains(r, "non-commercial")
        self.assertContains(r, "Advisory only")
        self.assertContains(r, "0.9518")                          # Model A binary macro-F1, read from research_metrics.json

    def test_unknown_page_gives_friendly_404(self):
        r = self.client.get("/nope/")
        self.assertContains(r, "Page not found", status_code=404)

    def test_only_get_and_post_allowed(self):
        self.assertEqual(self.client.put(URL).status_code, 405)

    def test_unexpected_failure_shows_no_stack_trace(self):
        c = Client(raise_request_exception=False)
        c.force_login(self.user)
        with mock.patch.object(inference, "analyse", return_value=F.scored("A")), \
                mock.patch("analyzer.views.presenters.build_result", side_effect=[RuntimeError("secret detail"), {"state": "not_analysed", "status": "error", "binary": None, "headline": "Not analysed", "reason": "x", "model_name": "Model A", "scored": False, "categories": [], "model_warnings": [], "advisory": [], "human_review": None, "disagreement": False, "normalisation": None, "candidate": None, "script_detected": None, "model_id": "A", "flagged_categories": []}]):
            with self.assertLogs("toxiscan_web.views", "ERROR"):
                r = c.post(URL, {"text": TEXT, "model": "A"})
        self.assertNotContains(r, "secret detail")
        self.assertNotContains(r, "Traceback")

    def test_csrf_is_enforced(self):
        c = Client(enforce_csrf_checks=True)
        c.force_login(self.user)
        self.assertEqual(c.post(URL, {"text": TEXT, "model": "A"}).status_code, 403)


class ValidationTests(TestCase):
    def setUp(self):
        self.user = F.make_user()
        self.client.force_login(self.user)

    def post(self, **data):
        with mock.patch.object(inference, "analyse", return_value=F.scored("A")) as m:
            r = self.client.post(URL, data)
        return r, m

    def test_empty_text(self):
        r, m = self.post(text="", model="A")
        self.assertContains(r, "Please enter some text")
        m.assert_not_called()

    def test_whitespace_only_text(self):
        r, m = self.post(text="   \n\t ", model="A")
        self.assertContains(r, "Please enter some text")
        m.assert_not_called()

    def test_too_long_is_rejected_not_truncated(self):
        r, m = self.post(text="a" * 2001, model="A")
        self.assertContains(r, "2,001 characters")
        self.assertContains(r, "never shortens")
        m.assert_not_called()

    def test_exactly_2000_characters_is_accepted_and_passed_unchanged(self):
        text = "a" * 2000
        r, m = self.post(text=text, model="A")
        m.assert_called_once_with(text, "A")
        self.assertContains(r, 'id="result"')

    def test_crlf_counts_as_one_character_and_text_is_otherwise_unchanged(self):
        r, m = self.post(text="  line one\r\nline two  ", model="C")
        m.assert_called_once_with("  line one\nline two  ", "C")

    def test_missing_model(self):
        r, m = self.post(text=TEXT)
        self.assertContains(r, "Please choose a model")
        m.assert_not_called()

    def test_invalid_model(self):
        r, m = self.post(text=TEXT, model="D")
        self.assertContains(r, "Please choose Model A, B or C")
        m.assert_not_called()

    @override_settings(TOXISCAN_MODELS=("A", "C"))
    def test_switched_off_model_is_refused_by_the_form(self):
        r, m = self.post(text=TEXT, model="B")
        self.assertContains(r, "switched off")
        m.assert_not_called()

    def test_text_is_kept_in_the_form_after_an_error(self):
        r, _ = self.post(text=TEXT)
        self.assertContains(r, TEXT)


class ModelSelectionTests(TestCase):
    def setUp(self):
        self.user = F.make_user()
        self.client.force_login(self.user)

    def test_each_model_is_called_with_the_selected_id_and_shown(self):
        for m in ("A", "B", "C"):
            with self.subTest(model=m), mock.patch.object(inference, "analyse", return_value=F.scored(m)) as a:
                r = self.client.post(URL, {"text": TEXT, "model": m})
                a.assert_called_once_with(TEXT, m)
                self.assertContains(r, f"Model {m}")
                self.assertContains(r, F.CANDIDATE[m])


class ResultDisplayTests(TestCase):
    def setUp(self):
        self.user = F.make_user()
        self.client.force_login(self.user)

    def show(self, result, model="A", text=TEXT):
        with mock.patch.object(inference, "analyse", return_value=result):
            return self.client.post(URL, {"text": text, "model": model})

    def test_toxic_result(self):
        r = self.show(F.scored("A", toxic=True, p=0.9123, flagged=["Insult-based"]))
        self.assertContains(r, "Predicted toxic")
        self.assertNotContains(r, "Predicted non-toxic")
        self.assertContains(r, "0.912")
        self.assertContains(r, "0.50")                            # the model's own binary threshold
        self.assertContains(r, "Insult-based")
        self.assertContains(r, "Detected")
        for name in F.CATEGORY_ORDER:
            self.assertContains(r, name)

    def test_non_toxic_result(self):
        r = self.show(F.scored("C", toxic=False, p=0.0712))
        self.assertContains(r, "Predicted non-toxic")
        self.assertNotContains(r, "Predicted toxic")
        self.assertContains(r, "0.071")
        self.assertNotContains(r, ">Detected<")

    def test_unscored_results_are_never_shown_as_non_toxic(self):
        for status in ("empty", "invalid_type", "too_long", "unsupported_script", "unsupported_no_letters", "error"):
            with self.subTest(status=status):
                r = self.show(F.unscored("B", status), model="B")
                self.assertContains(r, "Not analysed")
                self.assertNotContains(r, "non-toxic")
                self.assertNotContains(r, "Predicted toxic")
                self.assertNotContains(r, "Categories")
                self.assertContains(r, "Human review recommended")

    def test_unsupported_script_explains_what_to_do(self):
        r = self.show(F.unscored("B", "unsupported_script"), model="B")
        self.assertContains(r, "Model A or Model C")

    def test_model_warnings_are_shown_verbatim(self):
        warning = "contains Bangla script; Model A was trained on romanised Banglish"
        r = self.show(F.scored("A", warnings=[warning]))
        self.assertContains(r, "Model warnings")
        self.assertContains(r, warning)

    def test_human_review_reasons_are_shown(self):
        r = self.show(F.scored("C", toxic=True, review={"recommended": True, "reasons": ["threat category predicted (high severity)"], "origin": "model_runtime"}), model="C")
        self.assertContains(r, "Human review recommended")
        self.assertContains(r, "threat category predicted (high severity)")

    def test_disagreement_note(self):
        self.assertContains(self.show(F.scored("A", disagreement=True)), "disagree")
        self.assertNotContains(self.show(F.scored("A", disagreement=False)), "disagree")

    def test_inference_error_result_is_generic(self):
        r = self.show(inference.app_result("A", "error"))
        self.assertContains(r, "Not analysed")
        self.assertContains(r, "could not be completed")
        self.assertNotContains(r, "Traceback")

    def test_model_unavailable_result(self):
        r = self.show(inference.app_result("B", "model_unavailable"), model="B")
        self.assertContains(r, "could not be loaded")
        self.assertNotContains(r, "non-toxic")

    def test_wrapper_raising_is_handled(self):
        with mock.patch.object(inference, "analyse", side_effect=RuntimeError("boom secret")):
            with self.assertLogs("toxiscan_web.views", "ERROR"):
                r = self.client.post(URL, {"text": TEXT, "model": "A"})
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "Not analysed")
        self.assertNotContains(r, "boom secret")

    def test_submitted_text_and_warnings_are_escaped(self):
        evil = '<script>alert("x")</script>'
        r = self.show(F.scored("A", warnings=["<b>bold</b> warning"]), text=evil)
        self.assertNotContains(r, evil)
        self.assertContains(r, "&lt;script&gt;")
        self.assertNotContains(r, "<b>bold</b>")
        self.assertContains(r, "&lt;b&gt;bold&lt;/b&gt;")

    def test_script_note_is_shown_for_a_mismatched_model(self):
        r = self.show(F.scored("A"), model="A", text="আজকের আবহাওয়া")
        self.assertContains(r, "Script note")

    def test_normalisation_details_only_when_something_changed(self):
        norm = {"informational_only": True, "normalised_text": "normalised form", "n_changes": 2, "decision_change_flag": True,
                "binary": {"is_toxic": True, "probability": 0.7}, "category_decisions": {}}
        self.assertContains(self.show(F.scored("A", norm=norm)), "normalised form")
        norm0 = dict(norm, n_changes=0, decision_change_flag=False)
        self.assertNotContains(self.show(F.scored("A", norm=norm0)), "Spelling-normalised")

    def test_fields_that_do_not_exist_are_not_invented(self):
        r = self.show(F.scored("A"))
        self.assertNotContains(r, "confidence")
        self.assertNotContains(r, "Confidence")
        self.assertNotContains(r, "Detected script")              # Model A reports no script

    def test_raw_text_is_never_logged_by_the_view_path(self):
        marker = "RAW_MARKER_5521"
        with mock.patch.object(inference, "get_service") as gs, self.assertLogs("toxiscan_web", "INFO") as cm:
            gs.return_value.predict.return_value = F.scored("A")
            self.client.post(URL, {"text": marker, "model": "A"})
        self.assertNotIn(marker, "\n".join(cm.output))

    def test_history_payload_has_no_text(self):
        r = self.show(F.scored("A", toxic=True, p=0.9), text="SECRET_HISTORY_TEXT")
        payload = r.content.decode().split('id="history-data"')[1].split("</script>")[0]
        self.assertNotIn("SECRET_HISTORY_TEXT", payload)
        self.assertIn('"model": "A"', payload)
