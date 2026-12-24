"""OPT-IN: the whole application path with the REAL models (invented neutral sentences only).

    $env:TOXISCAN_RUN_INTEGRATION = "1"
    python manage.py test analyzer.tests.test_real_storage
Model B tests skip themselves if its weights are still a Git LFS pointer or PyTorch is missing.
"""
import csv
import io
import unittest

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from analyzer.constants import CATEGORY_ORDER
from analyzer.models import BatchJob, Prediction
from insights import data
from . import factories as F
from .test_real_models import B_READY, RUN

BANGLISH = "ajke ar kono kaj nai"
BANGLA = "আজকের আবহাওয়া খুব সুন্দর"
SKIP = unittest.skipUnless(RUN, "set TOXISCAN_RUN_INTEGRATION=1 to run real-model checks")
SKIP_B = unittest.skipUnless(B_READY, "Model B weights (Git LFS) or PyTorch not available")


@SKIP
class RealSingleAnalysisStorageTests(TestCase):
    def setUp(self):
        self.user = F.make_user()
        self.client.force_login(self.user)

    def analyse(self, text, model):
        r = self.client.post(reverse("analyzer:analyze"), {"text": text, "model": model})
        self.assertEqual(r.status_code, 200)
        return Prediction.objects.filter(owner=self.user).latest("id")

    def check_scored(self, p, model):
        self.assertTrue(p.scored, p.status)
        self.assertIn(p.status, {"ok", "ok_with_warnings"})
        self.assertIsInstance(p.is_toxic, bool)
        self.assertTrue(0.0 <= p.probability <= 1.0)
        self.assertEqual([c.name for c in p.categories.order_by("id")], CATEGORY_ORDER)
        self.assertTrue(all(0.0 <= c.probability <= 1.0 for c in p.categories.all()))
        self.assertIsNotNone(p.model_version)
        bundle = data.bundle_facts(model)
        self.assertEqual(p.model_version.manifest_sha256, bundle["manifest_sha256"])      # the stored version is the shipped bundle
        self.assertEqual(p.model_version.candidate, {"A": "B4cal", "B": "R9c", "C": "C3aug"}[model])
        self.assertEqual(p.threshold, bundle["binary_threshold"])
        self.assertEqual(p.result["model_id"], model)

    def test_model_a_banglish(self):
        p = self.analyse(BANGLISH, "A")
        self.check_scored(p, "A")
        self.assertEqual((p.model_id, p.language, p.input_text), ("A", "banglish", BANGLISH))

    def test_model_c_banglish_and_bangla(self):
        self.check_scored(self.analyse(BANGLISH, "C"), "C")
        p = self.analyse(BANGLA, "C")
        self.check_scored(p, "C")
        self.assertEqual(p.language, "bangla")

    @SKIP_B
    def test_model_b_bangla_is_scored_and_banglish_is_refused_not_called_non_toxic(self):
        self.check_scored(self.analyse(BANGLA, "B"), "B")
        refused = self.analyse(BANGLISH, "B")
        self.assertEqual((refused.scored, refused.is_toxic, refused.probability, refused.status), (False, None, None, "unsupported_script"))
        self.assertEqual(refused.outcome, "not_analysed")

    def test_the_stored_history_page_and_detail_render_for_real_results(self):
        p = self.analyse(BANGLISH, "A")
        self.assertContains(self.client.get(reverse("analyzer:history")), "ajke ar kono kaj nai")
        detail = self.client.get(reverse("analyzer:history_detail", args=[p.pk]))
        self.assertContains(detail, "Calibrated probability")
        self.assertContains(detail, "modelA-classical_B4cal")


@SKIP
class RealBatchTests(TestCase):
    ROWS = [("r1", BANGLISH), ("r2", BANGLA), ("r3", ""), ("r4", "😀😀"), ("r5", "x" * 2001), ("r6", "ami tomake bhalo bashi")]

    def setUp(self):
        self.user = F.make_user()
        self.client.force_login(self.user)

    def upload(self, model):
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "text"])
        w.writerows(self.ROWS)
        r = self.client.post(reverse("analyzer:batch_new"), {"model": model, "file": SimpleUploadedFile("batch.csv", buf.getvalue().encode("utf-8"), content_type="text/csv")})
        job = BatchJob.objects.filter(owner=self.user).latest("id")
        self.assertRedirects(r, reverse("analyzer:batch_detail", args=[job.pk]))
        return job

    def check_job(self, job, model):
        self.assertEqual(job.status, "completed", job.failure_reason)
        self.assertEqual((job.total_rows, job.invalid_rows, job.valid_rows), (6, 2, 4))           # r3 empty, r5 over the limit
        self.assertEqual(sorted(i["row"] for i in job.issues), [3, 5])
        self.assertEqual(job.predictions.count(), 4)
        self.assertTrue(all(p.owner == self.user and p.model_id == model and p.batch == job for p in job.predictions.all()))
        self.assertEqual(job.scored_rows + job.unscored_rows, 4)
        for p in job.predictions.all():
            if p.scored:
                self.assertTrue(0.0 <= p.probability <= 1.0)
                self.assertEqual(p.categories.count(), 9)
                self.assertIsNotNone(p.model_version)
            else:
                self.assertIsNone(p.is_toxic)                                                    # never "non-toxic"
        rows = list(csv.reader(io.StringIO(self.client.get(reverse("analyzer:batch_download", args=[job.pk])).content.decode("utf-8-sig"))))
        self.assertEqual(len(rows), 1 + 6)
        by_id = {r[1]: dict(zip(rows[0], r)) for r in rows[1:]}
        self.assertEqual(by_id["r3"]["predicted"], "invalid row")
        self.assertEqual(by_id["r5"]["predicted"], "invalid row")
        self.assertEqual(by_id["r5"]["text"], "x" * 2001)                                       # whole text, never shortened
        return {p.row_ref: p for p in job.predictions.all()}

    def same_as_single(self, preds, model):
        """A batch row gives exactly the answer the single-text path gives for the same text."""
        for ref, text in (("r1", BANGLISH), ("r2", BANGLA)):
            p = preds[ref]
            self.client.post(reverse("analyzer:analyze"), {"text": text, "model": model})
            single = Prediction.objects.filter(owner=self.user, batch__isnull=True).latest("id")
            self.assertEqual((p.status, p.scored, p.is_toxic), (single.status, single.scored, single.is_toxic), ref)
            if p.scored:
                self.assertAlmostEqual(p.probability, single.probability, places=9)

    def test_model_a(self):
        preds = self.check_job(self.upload("A"), "A")
        self.assertTrue(preds["r1"].scored)
        self.same_as_single(preds, "A")

    def test_model_c(self):
        preds = self.check_job(self.upload("C"), "C")
        self.assertTrue(preds["r1"].scored and preds["r2"].scored)
        self.assertEqual(preds["r4"].status, "unsupported_no_letters")                           # emoji only is refused, not scored
        self.assertFalse(preds["r4"].scored)
        self.same_as_single(preds, "C")

    @SKIP_B
    def test_model_b_scores_bangla_and_refuses_banglish_rows(self):
        preds = self.check_job(self.upload("B"), "B")
        self.assertTrue(preds["r2"].scored)
        for ref in ("r1", "r6"):
            self.assertEqual((preds[ref].scored, preds[ref].status), (False, "unsupported_script"), ref)
        self.same_as_single(preds, "B")


@SKIP
class RealGuestAnalysisTests(TestCase):
    """A signed-out visitor gets the real model output and nothing is stored."""

    def run_guest(self, text, model):
        before = (Prediction.objects.count(), BatchJob.objects.count())
        r = self.client.post(reverse("analyzer:analyze"), {"text": text, "model": model})
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, 'id="result"')
        self.assertContains(r, "Not saved")
        self.assertEqual((Prediction.objects.count(), BatchJob.objects.count()), before)
        self.assertEqual(Prediction.objects.count(), 0)
        from analyzer.models import PredictionCategory
        self.assertEqual(PredictionCategory.objects.count(), 0)
        return r

    def test_guest_model_a(self):
        r = self.run_guest(BANGLISH, "A")
        self.assertContains(r, "Model A")

    def test_guest_model_c(self):
        r = self.run_guest(BANGLISH, "C")
        self.assertContains(r, "Model C")

    @SKIP_B
    def test_guest_model_b(self):
        r = self.run_guest(BANGLA, "B")
        self.assertContains(r, "Model B")
