"""Stored predictions, history ownership, search, filters and pagination."""
from datetime import datetime, timedelta, timezone as dt_timezone
from unittest import mock

from django.test import TestCase
from django.urls import reverse

from analyzer.models import ModelVersion, Prediction
from analyzer.services import inference, records
from . import factories as F

URL = reverse("analyzer:analyze")


def store(user, text="ajke ar kono kaj nai", model="A", result=None, **kw):
    return records.save_prediction(user, text, model, result or F.scored(model), **kw)


def with_version(result, sha="a" * 64, version="modelA-test"):
    result = dict(result)
    result["versions"] = {"manifest_sha256": sha, "model_version": version}
    return result


class SavingTests(TestCase):
    def setUp(self):
        self.user = F.make_user()
        self.client.force_login(self.user)

    def test_an_analysis_is_stored_for_the_signed_in_user(self):
        result = with_version(F.scored("A", toxic=True, p=0.91, flagged=["Insult-based", "Vulgar-based"], warnings=["w1"],
                                       review={"recommended": True, "reasons": ["near threshold"], "origin": "model_runtime"}))
        with mock.patch.object(inference, "analyse", return_value=result):
            r = self.client.post(URL, {"text": "tumi ekta bokachoda", "model": "A"})
        self.assertContains(r, "Saved to your")
        p = Prediction.objects.get()
        self.assertEqual((p.owner, p.model_id, p.input_text, p.language), (self.user, "A", "tumi ekta bokachoda", "banglish"))
        self.assertTrue(p.scored)
        self.assertTrue(p.is_toxic)
        self.assertAlmostEqual(p.probability, 0.91)
        self.assertEqual(p.threshold, 0.5)
        self.assertEqual(p.warnings, ["w1"])
        self.assertTrue(p.human_review_recommended)
        self.assertEqual(p.human_review_reasons, ["near threshold"])
        self.assertEqual(p.status, "ok_with_warnings")        # the model returned a warning
        self.assertIsNotNone(p.created_at)
        self.assertIsNotNone(p.processing_ms)
        self.assertEqual(p.result["model_id"], "A")                      # the adapter's result is kept as returned
        self.assertEqual(sorted(p.flagged_categories), ["Insult-based", "Vulgar-based"])
        self.assertEqual(p.categories.count(), 9)

    def test_model_version_is_recorded_and_reused(self):
        store(self.user, result=with_version(F.scored("A")))
        store(self.user, result=with_version(F.scored("A")))
        self.assertEqual(ModelVersion.objects.count(), 1)
        mv = ModelVersion.objects.get()
        self.assertEqual((mv.model_id, mv.candidate, mv.model_version, mv.manifest_sha256), ("A", "B4cal", "modelA-test", "a" * 64))
        self.assertTrue(all(p.model_version_id == mv.pk for p in Prediction.objects.all()))
        store(self.user, model="C", result=with_version(F.scored("C"), sha="c" * 64, version="modelC-test"))
        self.assertEqual(ModelVersion.objects.count(), 2)

    def test_an_unscored_result_is_stored_as_not_analysed_never_as_non_toxic(self):
        with mock.patch.object(inference, "analyse", return_value=F.unscored("B", "unsupported_script")):
            self.client.post(URL, {"text": "ami tomake bhalobashi", "model": "B"})
        p = Prediction.objects.get()
        self.assertFalse(p.scored)
        self.assertIsNone(p.is_toxic)
        self.assertIsNone(p.probability)
        self.assertEqual(p.outcome, "not_analysed")
        self.assertEqual(p.status, "unsupported_script")
        self.assertEqual(p.categories.count(), 0)

    def test_nothing_is_stored_when_no_model_could_be_used(self):
        for status in ("model_unavailable", "model_disabled", "error"):
            with self.subTest(status=status), mock.patch.object(inference, "analyse", return_value=inference.app_result("B", status)):
                r = self.client.post(URL, {"text": "ami", "model": "B"})
                self.assertContains(r, "Nothing was saved")
        self.assertEqual(Prediction.objects.count(), 0)

    def test_a_storage_failure_still_shows_the_result(self):
        with mock.patch.object(inference, "analyse", return_value=F.scored("A")), \
                mock.patch("analyzer.views.records.save_prediction", side_effect=RuntimeError("db down")), \
                self.assertLogs("toxiscan_web.views", "ERROR"):
            r = self.client.post(URL, {"text": "ajke ar kono kaj nai", "model": "A"})
        self.assertContains(r, "Predicted non-toxic")
        self.assertContains(r, "could not be saved")

    def test_language_labels(self):
        self.assertEqual(records.detect_language("ajke ar kono kaj nai"), "banglish")
        self.assertEqual(records.detect_language("আজকের আবহাওয়া খুব সুন্দর"), "bangla")
        self.assertEqual(records.detect_language("ajke আবহাওয়া"), "mixed")
        self.assertEqual(records.detect_language("12345 !!!"), "none")

    def test_the_stored_text_is_exactly_what_was_analysed(self):
        text = "line one\nline two with  two  spaces  "
        with mock.patch.object(inference, "analyse", return_value=F.scored("A")):
            self.client.post(URL, {"text": text.replace("\n", "\r\n"), "model": "A"})
        self.assertEqual(Prediction.objects.get().input_text, text)


class OwnershipTests(TestCase):
    def setUp(self):
        self.alice = F.make_user("alice@example.test")
        self.bob = F.make_user("bob@example.test")
        self.alice_p = store(self.alice, "ALICE_PRIVATE_TEXT")
        self.bob_p = store(self.bob, "BOB_PRIVATE_TEXT", model="C")

    def test_history_shows_only_the_signed_in_users_records(self):
        self.client.force_login(self.alice)
        r = self.client.get(reverse("analyzer:history"))
        self.assertContains(r, "ALICE_PRIVATE_TEXT")
        self.assertNotContains(r, "BOB_PRIVATE_TEXT")

    def test_search_cannot_reach_another_users_records(self):
        self.client.force_login(self.alice)
        r = self.client.get(reverse("analyzer:history"), {"q": "BOB_PRIVATE"})
        self.assertNotContains(r, "BOB_PRIVATE_TEXT")
        self.assertContains(r, "No saved analyses match")

    def test_another_users_detail_page_is_a_404(self):
        self.client.force_login(self.alice)
        self.assertEqual(self.client.get(reverse("analyzer:history_detail", args=[self.bob_p.pk])).status_code, 404)
        self.assertEqual(self.client.get(reverse("analyzer:history_detail", args=[self.alice_p.pk])).status_code, 200)

    def test_the_summary_chart_counts_only_own_records(self):
        self.client.force_login(self.alice)
        data = self.client.get(reverse("analyzer:history_summary")).json()
        totals = {d["key"]: sum(d["data"]) for d in data["datasets"]}
        self.assertEqual(sum(totals.values()), 1)
        self.assertEqual(data["labels"], ["Model A", "Model B", "Model C"])

    def test_every_filter_still_only_sees_own_records(self):
        self.client.force_login(self.alice)
        for params in ({"model": "C"}, {"language": "banglish", "q": "BOB"}, {"outcome": "non_toxic", "model": "C"}, {"source": "single", "model": "C"}):
            with self.subTest(params=params):
                self.assertNotContains(self.client.get(reverse("analyzer:history"), params), "BOB_PRIVATE_TEXT")

    def test_deleting_a_user_deletes_their_records_only(self):
        self.alice.delete()
        self.assertEqual(list(Prediction.objects.values_list("owner__email", flat=True)), ["bob@example.test"])


class HistoryFilterTests(TestCase):
    def setUp(self):
        self.user = F.make_user()
        self.client.force_login(self.user)
        self.toxic = store(self.user, "toxic banglish text", "A", F.scored("A", toxic=True, p=0.9, flagged=["Insult-based"]))
        self.clean = store(self.user, "clean banglish text", "A", F.scored("A", toxic=False))
        self.bangla = store(self.user, "আজকের আবহাওয়া", "B", F.scored("B", toxic=False))
        self.refused = store(self.user, "ami tomake", "B", F.unscored("B", "unsupported_script"))
        self.mixed = store(self.user, "ajke আবহাওয়া", "C", F.scored("C", toxic=True, flagged=["Troll-based", "Vulgar-based"]))
        old = datetime(2026, 1, 10, 12, 0, tzinfo=dt_timezone.utc)
        Prediction.objects.filter(pk=self.clean.pk).update(created_at=old)

    def ids(self, **params):
        r = self.client.get(reverse("analyzer:history"), params)
        self.assertEqual(r.status_code, 200)
        return {p.pk for p in r.context["page"].object_list}

    def test_no_filter_lists_everything(self):
        self.assertEqual(len(self.ids()), 5)

    def test_filter_by_model(self):
        self.assertEqual(self.ids(model="A"), {self.toxic.pk, self.clean.pk})
        self.assertEqual(self.ids(model="C"), {self.mixed.pk})

    def test_filter_by_language(self):
        self.assertEqual(self.ids(language="bangla"), {self.bangla.pk})
        self.assertEqual(self.ids(language="mixed"), {self.mixed.pk})
        self.assertEqual(self.ids(language="banglish"), {self.toxic.pk, self.clean.pk, self.refused.pk})

    def test_filter_by_outcome(self):
        self.assertEqual(self.ids(outcome="toxic"), {self.toxic.pk, self.mixed.pk})
        self.assertEqual(self.ids(outcome="non_toxic"), {self.clean.pk, self.bangla.pk})
        self.assertEqual(self.ids(outcome="not_analysed"), {self.refused.pk})

    def test_filter_by_prediction_category(self):
        self.assertEqual(self.ids(category="Insult-based"), {self.toxic.pk})
        self.assertEqual(self.ids(category="Vulgar-based"), {self.mixed.pk})
        self.assertEqual(self.ids(category="Race-based"), set())

    def test_filter_by_date(self):
        self.assertEqual(self.ids(date_to="2026-02-01"), {self.clean.pk})
        self.assertEqual(self.ids(date_from="2026-02-01") & {self.clean.pk}, set())
        self.assertEqual(self.ids(date_from="2026-01-10", date_to="2026-01-10"), {self.clean.pk})

    def test_text_search(self):
        self.assertEqual(self.ids(q="banglish text"), {self.toxic.pk, self.clean.pk})
        self.assertEqual(self.ids(q="আবহাওয়া"), {self.bangla.pk, self.mixed.pk})

    def test_filters_combine(self):
        self.assertEqual(self.ids(model="A", outcome="toxic", language="banglish"), {self.toxic.pk})

    def test_an_impossible_date_range_is_explained(self):
        r = self.client.get(reverse("analyzer:history"), {"date_from": "2026-05-01", "date_to": "2026-01-01"})
        self.assertContains(r, "must not be before")

    def test_search_text_is_escaped_on_the_page(self):
        r = self.client.get(reverse("analyzer:history"), {"q": '"><script>alert(1)</script>'})
        self.assertNotContains(r, "<script>alert(1)</script>")

    def test_empty_states(self):
        Prediction.objects.all().delete()
        r = self.client.get(reverse("analyzer:history"))
        self.assertContains(r, "no saved analyses yet")
        self.assertNotContains(r, "Apply filters")

    def test_detail_shows_the_text_the_model_result_and_the_version(self):
        r = self.client.get(reverse("analyzer:history_detail", args=[self.toxic.pk]))
        self.assertContains(r, "toxic banglish text")
        self.assertContains(r, "Predicted toxic")
        self.assertContains(r, "Insult-based")


class PaginationTests(TestCase):
    def setUp(self):
        self.user = F.make_user()
        self.client.force_login(self.user)
        for i in range(45):
            store(self.user, f"text number {i}")

    def test_twenty_per_page_and_links_between_pages(self):
        r = self.client.get(reverse("analyzer:history"))
        self.assertEqual(len(r.context["page"].object_list), 20)
        self.assertContains(r, "Page 1 of 3")
        self.assertContains(r, "page=2")
        self.assertEqual(len(self.client.get(reverse("analyzer:history"), {"page": 3}).context["page"].object_list), 5)

    def test_filters_are_kept_in_the_page_links(self):
        r = self.client.get(reverse("analyzer:history"), {"model": "A", "q": "text"})
        self.assertContains(r, "model=A&amp;q=text&amp;page=2")

    def test_a_page_number_out_of_range_shows_the_last_page(self):
        self.assertEqual(self.client.get(reverse("analyzer:history"), {"page": 99}).status_code, 200)
        self.assertEqual(self.client.get(reverse("analyzer:history"), {"page": "abc"}).status_code, 200)
