"""OPT-IN integration checks against the real, existing models (invented neutral strings only).

Run only when you want them:
    $env:TOXISCAN_RUN_INTEGRATION = "1"
    python manage.py test analyzer.tests.test_real_models
Model B is skipped automatically if its weights are still a Git LFS pointer or PyTorch is missing.
"""
import importlib.util
import os
import unittest
from pathlib import Path

from django.conf import settings
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from analyzer.services import inference

RUN = os.environ.get("TOXISCAN_RUN_INTEGRATION") == "1"
B_WEIGHTS = (Path(settings.TOXISCAN_INFERENCE_DIR) / "artifacts/model_b/phase2/export/modelB_v1/model/model.safetensors")
B_READY = B_WEIGHTS.is_file() and B_WEIGHTS.stat().st_size > 1_000_000 and importlib.util.find_spec("torch") is not None

BANGLISH = "ajke ar kono kaj nai"
BANGLA = "আজকের আবহাওয়া খুব সুন্দর"


@unittest.skipUnless(RUN, "set TOXISCAN_RUN_INTEGRATION=1 to run real-model checks")
class RealModelTests(SimpleTestCase):
    def _check_scored(self, r, model_id):
        self.assertEqual(r["model_id"], model_id)
        self.assertTrue(r["scored"], r)
        self.assertIn(r["status"], {"ok", "ok_with_warnings"})
        self.assertIsInstance(r["binary"]["is_toxic"], bool)
        self.assertTrue(0.0 <= r["binary"]["probability"] <= 1.0)
        self.assertEqual(list(r["categories"]), r["category_order"])
        self.assertEqual(len(r["categories"]), 9)

    def test_model_a_banglish(self):
        self._check_scored(inference.analyse(BANGLISH, "A"), "A")

    def test_model_c_both_scripts(self):
        self._check_scored(inference.analyse(BANGLISH, "C"), "C")
        self._check_scored(inference.analyse(BANGLA, "C"), "C")

    @unittest.skipUnless(B_READY, "Model B weights (Git LFS) or PyTorch not available")
    def test_model_b_bangla_and_banglish_refusal(self):
        self._check_scored(inference.analyse(BANGLA, "B"), "B")
        refused = inference.analyse(BANGLISH, "B")
        self.assertFalse(refused["scored"])
        self.assertEqual(refused["status"], "unsupported_script")
        self.assertIsNone(refused["binary"])

    def test_unscored_inputs_are_never_scored(self):
        for text, status in (("", "empty"), ("x" * 2001, "too_long")):
            with self.subTest(status=status):
                r = inference.analyse(text, "C")
                self.assertFalse(r["scored"])
                self.assertEqual(r["status"], status)
                self.assertIsNone(r["binary"])


@unittest.skipUnless(RUN, "set TOXISCAN_RUN_INTEGRATION=1 to run real-model checks")
class RealViewRoundTripTests(TestCase):
    """Through the real web view (signed in): what the page shows must equal what the model returned."""

    def setUp(self):
        from . import factories
        self.client.force_login(factories.make_user())

    def _round_trip(self, model_id, text):
        direct = inference.analyse(text, model_id)
        page = self.client.post(reverse("analyzer:analyze"), {"text": text, "model": model_id}).content.decode()
        self.assertTrue(direct["scored"], direct)
        self.assertIn("Predicted toxic" if direct["binary"]["is_toxic"] else "Predicted non-toxic", page)
        self.assertIn(f"{direct['binary']['probability']:.3f}", page)
        for name, c in direct["categories"].items():
            self.assertIn(name, page)
        flagged = sum(1 for c in direct["categories"].values() if c["decision"])
        self.assertEqual(page.count(">Detected<"), flagged)
        for w in direct["warnings"]["model"]:
            from django.utils.html import escape
            self.assertIn(escape(w), page)

    def test_model_a(self):
        self._round_trip("A", BANGLISH)

    def test_model_c(self):
        self._round_trip("C", BANGLISH)
        self._round_trip("C", BANGLA)

    @unittest.skipUnless(B_READY, "Model B weights (Git LFS) or PyTorch not available")
    def test_model_b(self):
        self._round_trip("B", BANGLA)
