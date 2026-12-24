"""Database models, constraints, migrations, and the fixed facts the application shares with the frozen package."""
import json
from io import StringIO
from pathlib import Path

from django.conf import settings
from django.core.management import call_command
from django.db import IntegrityError, transaction
from django.test import TestCase

from analyzer import constants
from analyzer.models import BatchJob, ModelVersion, Prediction, PredictionCategory
from analyzer.services import records
from . import factories as F


class ModelTests(TestCase):
    def setUp(self):
        self.user = F.make_user()

    def make(self, **kw):
        defaults = dict(owner=self.user, input_text="t", model_id="A", language="banglish", status="ok", scored=True, is_toxic=False, probability=0.1)
        return Prediction.objects.create(**{**defaults, **kw})

    def test_outcome_is_never_non_toxic_for_an_unscored_prediction(self):
        self.assertEqual(self.make(scored=False, is_toxic=None, probability=None).outcome, "not_analysed")
        self.assertEqual(self.make(scored=False, is_toxic=False).outcome, "not_analysed")      # even if the flag were wrong
        self.assertEqual(self.make(is_toxic=True).outcome, "toxic")
        self.assertEqual(self.make(is_toxic=False).outcome, "non_toxic")
        self.assertEqual(self.make(scored=False, is_toxic=None).get_outcome_display(), "Not analysed")

    def test_a_model_version_is_unique_per_model_and_manifest(self):
        ModelVersion.objects.create(model_id="A", manifest_sha256="a" * 64)
        ModelVersion.objects.create(model_id="C", manifest_sha256="a" * 64)                    # a different model may share a hash
        with self.assertRaises(IntegrityError), transaction.atomic():
            ModelVersion.objects.create(model_id="A", manifest_sha256="a" * 64)

    def test_a_category_appears_once_per_prediction(self):
        p = self.make()
        PredictionCategory.objects.create(prediction=p, name="Insult-based", probability=0.2, threshold=0.25)
        with self.assertRaises(IntegrityError), transaction.atomic():
            PredictionCategory.objects.create(prediction=p, name="Insult-based", probability=0.3, threshold=0.25)

    def test_relationships_and_cascades(self):
        job = BatchJob.objects.create(owner=self.user, filename="f.csv", model_id="A")
        p = self.make(batch=job, row_number=1)
        PredictionCategory.objects.create(prediction=p, name="Troll-based", probability=0.4, threshold=0.25, flagged=True)
        self.assertEqual(list(job.predictions.all()), [p])
        self.assertEqual(p.flagged_categories, ["Troll-based"])
        self.assertEqual(self.user.predictions.count(), 1)
        self.assertEqual(self.user.batch_jobs.count(), 1)
        job.delete()
        self.assertEqual((Prediction.objects.count(), PredictionCategory.objects.count()), (0, 0))

    def test_a_model_version_in_use_cannot_be_deleted(self):
        mv = ModelVersion.objects.create(model_id="A", manifest_sha256="b" * 64)
        self.make(model_version=mv)
        with self.assertRaises(Exception):
            mv.delete()

    def test_records_copy_the_adapter_values_without_changing_them(self):
        result = F.scored("C", toxic=True, p=0.7321, flagged=["Insult-based"])
        p = records.save_prediction(self.user, "ajke", "C", result)
        self.assertEqual((p.probability, p.threshold, p.is_toxic), (0.7321, 0.5, True))
        cat = p.categories.get(name="Insult-based")
        self.assertEqual((cat.probability, cat.threshold, cat.flagged), (0.62, 0.3, True))
        self.assertEqual(p.categories.filter(flagged=True).count(), 1)

    def test_the_stored_result_is_the_one_the_adapter_returned(self):
        result = F.scored("A", toxic=True)
        self.assertEqual(records.save_prediction(self.user, "ajke", "A", result).result, result)


class MigrationAndConstantsTests(TestCase):
    def test_there_are_no_unrecorded_model_changes(self):
        out = StringIO()
        try:
            call_command("makemigrations", check=True, dry_run=True, stdout=out, stderr=out)
        except SystemExit:
            self.fail("models differ from the migrations:\n" + out.getvalue())

    def test_migrations_exist_for_the_application_apps(self):
        base = Path(settings.BASE_DIR)
        for app in ("accounts", "analyzer"):
            self.assertTrue(list((base / app / "migrations").glob("0001_*.py")), app)

    def test_category_order_matches_the_projects_label_file(self):
        labels = json.loads((Path(settings.TOXISCAN_INFERENCE_DIR) / "artifacts/data/label_definitions.json").read_text(encoding="utf-8"))
        self.assertEqual(constants.CATEGORY_ORDER, labels["toxic_labels_in_order"])
        from insights import data
        self.assertEqual(data.CATEGORY_ORDER, labels["toxic_labels_in_order"])

    def test_the_adapters_category_order_is_the_same(self):
        inference_src = Path(settings.TOXISCAN_INFERENCE_DIR) / "src" / "toxiscan_handover" / "service.py"
        for name in constants.CATEGORY_ORDER:
            self.assertIn(f'"{name}"', inference_src.read_text(encoding="utf-8"))
