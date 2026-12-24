"""Guest (signed-out) access: single-text analysis is public and stores nothing; everything personal needs sign-in."""
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import connection
from django.test import TestCase
from django.test.utils import CaptureQueriesContext
from django.urls import reverse

from accounts.models import Profile
from analyzer.models import BatchJob, ModelVersion, Prediction, PredictionCategory
from analyzer.services import inference, records
from . import factories as F

URL = reverse("analyzer:analyze")
TEXT = "ajke ar kono kaj nai"


def counts():
    User = get_user_model()
    return (Prediction.objects.count(), PredictionCategory.objects.count(), BatchJob.objects.count(),
            ModelVersion.objects.count(), User.objects.count(), Profile.objects.count())


class GuestPublicPagesTests(TestCase):
    def test_home_and_analyse_pages_open_without_sign_in(self):
        self.assertEqual(self.client.get(reverse("analyzer:home")).status_code, 200)
        r = self.client.get(URL)
        self.assertEqual(r.status_code, 200)
        for m in "ABC":
            self.assertContains(r, f'name="model" value="{m}"')
        self.assertContains(r, "csrfmiddlewaretoken")

    def test_guest_navigation_hides_protected_links_and_offers_sign_in(self):
        for name in ("analyzer:home", "analyzer:analyze"):
            r = self.client.get(reverse(name))
            self.assertNotContains(r, reverse("analyzer:history"))
            self.assertNotContains(r, reverse("analyzer:batch_new"))
            self.assertContains(r, reverse("accounts:login"))
        self.assertContains(self.client.get(URL), "not stored")

    def test_signed_in_navigation_shows_history_and_batch(self):
        self.client.force_login(F.make_user())
        r = self.client.get(reverse("analyzer:home"))
        self.assertContains(r, reverse("analyzer:history"))
        self.assertContains(r, reverse("analyzer:batch_new"))
        self.assertNotContains(self.client.get(URL), "not stored")

    def test_research_pages_remain_public(self):
        for name in ("insights:story", "insights:model_card", "analyzer:about"):
            self.assertEqual(self.client.get(reverse(name)).status_code, 200)


class GuestAnalysisStoresNothingTests(TestCase):
    def post(self, model, result, **kw):
        with mock.patch.object(inference, "analyse", return_value=result) as m:
            r = self.client.post(URL, {"text": TEXT, "model": model}, **kw)
        return r, m

    def test_each_model_returns_its_result_and_nothing_is_stored(self):
        for model in "ABC":
            with self.subTest(model=model):
                before = counts()
                r, m = self.post(model, F.scored(model, toxic=True, p=0.91))
                self.assertEqual(r.status_code, 200)
                m.assert_called_once_with(TEXT, model)               # the real analyse entry point, called as for users
                self.assertContains(r, "Predicted toxic")
                self.assertContains(r, "Not saved")
                self.assertNotContains(r, "Saved to your")
                self.assertEqual(counts(), before)

    def test_no_write_queries_at_all_for_a_guest(self):
        with CaptureQueriesContext(connection) as q:
            self.post("A", F.scored("A"))
        writes = [x["sql"] for x in q.captured_queries if x["sql"].lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE"))]
        # The session is only written if something put data in it; the analysis itself must write no application rows.
        self.assertFalse([w for w in writes if "analyzer_" in w], writes)

    def test_unscored_and_failed_results_are_shown_and_not_stored(self):
        before = counts()
        r, _ = self.post("B", F.unscored("B"))
        self.assertContains(r, "Not analysed")
        self.assertEqual(counts(), before)

    def test_validation_is_unchanged_for_guests(self):
        before = counts()
        r = self.client.post(URL, {"text": "   ", "model": "A"})
        self.assertEqual(r.status_code, 200)
        self.assertNotContains(r, 'id="result"')
        r = self.client.post(URL, {"text": TEXT, "model": "Z"})
        self.assertNotContains(r, 'id="result"')
        r = self.client.post(URL, {"text": "a" * 2001, "model": "A"})
        self.assertNotContains(r, 'id="result"')
        self.assertEqual(counts(), before)

    def test_csrf_still_enforced_for_guests(self):
        from django.test import Client
        c = Client(enforce_csrf_checks=True)
        self.assertEqual(c.post(URL, {"text": TEXT, "model": "A"}).status_code, 403)

    def test_the_storage_layer_refuses_a_guest_even_if_called_directly(self):
        from django.contrib.auth.models import AnonymousUser
        before = counts()
        with self.assertRaises(PermissionError):
            records.save_prediction(AnonymousUser(), TEXT, "A", F.scored("A"))
        with self.assertRaises(PermissionError):
            records.save_predictions_bulk(None, [], "A", None)
        self.assertEqual(counts(), before)

    def test_result_page_is_the_same_output_for_guest_and_user(self):
        raw = F.scored("C", toxic=True, p=0.88, flagged=("Insult-based",), warnings=("mixed_script",))
        guest, _ = self.post("C", raw)
        self.client.force_login(F.make_user())
        user, _ = self.post("C", raw)
        for needle in ("Predicted toxic", "Insult-based", "mixed_script"):
            self.assertContains(guest, needle)
            self.assertContains(user, needle)


class GuestCannotUseProtectedAreasTests(TestCase):
    def setUp(self):
        self.owner = F.make_user("owner@example.test")
        self.pred = records.save_prediction(self.owner, TEXT, "A", F.scored("A"))
        self.job = BatchJob.objects.create(owner=self.owner, filename="a.csv", model_id="A", status=BatchJob.Status.COMPLETED)

    def assert_login_redirect(self, r):
        self.assertEqual(r.status_code, 302)
        self.assertTrue(r["Location"].startswith(reverse("accounts:login")), r["Location"])

    def test_history_and_detail(self):
        for url in (reverse("analyzer:history"), reverse("analyzer:history_summary"),
                    reverse("analyzer:history_detail", args=[self.pred.pk])):
            self.assert_login_redirect(self.client.get(url))

    def test_batch_pages_upload_and_download(self):
        for url in (reverse("analyzer:batch_new"), reverse("analyzer:batch_list"), reverse("analyzer:batch_template"),
                    reverse("analyzer:batch_detail", args=[self.job.pk]), reverse("analyzer:batch_download", args=[self.job.pk])):
            self.assert_login_redirect(self.client.get(url))
        before = counts()
        up = SimpleUploadedFile("c.csv", b"text\nhello\n", content_type="text/csv")
        with mock.patch.object(inference, "analyse_many") as m:
            self.assert_login_redirect(self.client.post(reverse("analyzer:batch_new"), {"file": up, "model": "A"}))
        m.assert_not_called()                                      # the models are not even run
        self.assertEqual(counts(), before)

    def test_staff_and_admin_areas(self):
        for url in ("/staff/", "/admin/"):
            r = self.client.get(url)
            self.assertEqual(r.status_code, 302)
            self.assertNotEqual(r.status_code, 200)
            self.assertTrue(r["Location"].startswith(reverse("accounts:admin_login")), r["Location"])

    def test_an_ordinary_signed_in_user_still_cannot_reach_staff_areas(self):
        self.client.force_login(F.make_user("plain@example.test"))
        for url in ("/staff/", "/admin/"):
            r = self.client.get(url)
            self.assertIn(r.status_code, (302, 403, 404))
            if r.status_code == 302:
                self.assertNotIn("/staff/", r["Location"].replace("/staff/login", ""))


class SignedInStillStoresAndIsolatesTests(TestCase):
    def setUp(self):
        self.alice = F.make_user("alice@example.test")
        self.bob = F.make_user("bob@example.test")

    def test_analysis_is_saved_to_the_signed_in_owner_with_categories(self):
        self.client.force_login(self.alice)
        with mock.patch.object(inference, "analyse", return_value=F.scored("A", toxic=True, flagged=("Insult-based",))):
            r = self.client.post(URL, {"text": TEXT, "model": "A"})
        p = Prediction.objects.get()
        self.assertEqual(p.owner, self.alice)
        self.assertEqual(p.input_text, TEXT)
        self.assertEqual(p.categories.count(), 9)
        self.assertTrue(p.categories.get(name="Insult-based").flagged)
        self.assertContains(r, "Saved to your")
        self.assertContains(self.client.get(reverse("analyzer:history_detail", args=[p.pk])), "Insult-based")

    def test_users_cannot_see_each_others_predictions_or_batches(self):
        p = records.save_prediction(self.alice, "ALICE_TEXT", "A", F.scored("A"))
        job = BatchJob.objects.create(owner=self.alice, filename="a.csv", model_id="A", status=BatchJob.Status.COMPLETED)
        self.client.force_login(self.bob)
        self.assertEqual(self.client.get(reverse("analyzer:history_detail", args=[p.pk])).status_code, 404)
        self.assertEqual(self.client.get(reverse("analyzer:batch_detail", args=[job.pk])).status_code, 404)
        self.assertEqual(self.client.get(reverse("analyzer:batch_download", args=[job.pk])).status_code, 404)
        self.assertNotContains(self.client.get(reverse("analyzer:history")), "ALICE_TEXT")
        self.assertNotContains(self.client.get(reverse("analyzer:history") + "?owner=%d&user=%d" % (self.alice.pk, self.alice.pk)), "ALICE_TEXT")
        self.assertNotContains(self.client.get(reverse("analyzer:batch_list")), "a.csv")
