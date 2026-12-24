"""Unit tests for the inference wrapper. The real models are NOT used here (the service is mocked)."""
from unittest import mock

from django.conf import settings
from django.test import SimpleTestCase, override_settings

from analyzer.services import inference

MARKER = "UNIQUE_RAW_TEXT_MARKER_91357"


def _scored(model_id="A"):
    return {"model_id": model_id, "status": "ok", "scored": True,
            "binary": {"is_toxic": False, "probability": 0.12, "threshold": 0.5}, "categories": {}}


class WrapperTests(SimpleTestCase):
    def setUp(self):
        inference.reset_for_tests()
        self.addCleanup(inference.reset_for_tests)

    def _service(self, **kw):
        svc = mock.Mock()
        for k, v in kw.items():
            setattr(svc, k, v)
        patcher = mock.patch.object(inference, "get_service", return_value=svc)
        patcher.start()
        self.addCleanup(patcher.stop)
        return svc

    def test_result_is_returned_unchanged(self):
        expected = _scored()
        svc = self._service()
        svc.predict.return_value = expected
        self.assertIs(inference.analyse("hello", "A"), expected)

    def test_each_model_is_called_with_its_own_id_and_text_is_untouched(self):
        for m in ("A", "B", "C"):
            with self.subTest(model=m):
                svc = self._service()
                svc.predict.return_value = _scored(m)
                text = "  spaced   text \n"
                inference.analyse(text, m)
                svc.predict.assert_called_once_with(text, model_id=m)

    def test_unknown_model_is_a_programming_error(self):
        self._service()
        with self.assertRaises(ValueError):
            inference.analyse("x", "D")
        with self.assertRaises(ValueError):
            inference.analyse("x", "")

    def test_unscored_result_stays_unscored(self):
        unscored = {"model_id": "B", "status": "unsupported_script", "scored": False, "binary": None, "categories": None}
        svc = self._service()
        svc.predict.return_value = unscored
        out = inference.analyse("ami tomake", "B")
        self.assertFalse(out["scored"])
        self.assertIsNone(out["binary"])
        self.assertEqual(out["status"], "unsupported_script")

    @override_settings(TOXISCAN_MODELS=("A",))
    def test_disabled_model_is_not_loaded_and_not_scored(self):
        with mock.patch.object(inference, "get_service") as gs:
            out = inference.analyse("x", "B")
        gs.assert_not_called()
        self.assertEqual((out["status"], out["scored"], out["binary"], out["categories"]), ("model_disabled", False, None, None))
        self.assertTrue(out["human_review"]["recommended"])

    def test_load_failure_gives_generic_result_and_logs(self):
        with mock.patch.object(inference, "get_service", side_effect=RuntimeError(r"secret C:\private\path")):
            with self.assertLogs("toxiscan_web.inference", "ERROR"):
                out = inference.analyse("x", "B")
        self.assertEqual((out["status"], out["scored"]), ("model_unavailable", False))
        self.assertNotIn("secret", str(out))
        self.assertNotIn("private", str(out))

    def test_predict_exception_gives_generic_error_result(self):
        svc = self._service()
        svc.predict.side_effect = RuntimeError("boom with details")
        with self.assertLogs("toxiscan_web.inference", "ERROR"):
            out = inference.analyse("x", "C")
        self.assertEqual((out["status"], out["scored"]), ("error", False))
        self.assertNotIn("boom", str(out))

    def test_model_loads_once(self):
        svc = self._service()
        svc.predict.return_value = _scored()
        inference.analyse("a", "A")
        inference.analyse("b", "A")
        svc.model_info.assert_called_once_with("A")

    def test_raw_text_is_never_logged(self):
        svc = self._service()
        svc.predict.return_value = _scored()
        with self.assertLogs("toxiscan_web.inference", "INFO") as cm:
            inference.analyse(MARKER, "A")
        self.assertNotIn(MARKER, "\n".join(cm.output))
        svc.predict.side_effect = RuntimeError("x")
        with self.assertLogs("toxiscan_web.inference", "INFO") as cm:
            inference.analyse(MARKER, "A")
        self.assertNotIn(MARKER, "\n".join(cm.output))


class SettingsTests(SimpleTestCase):
    def test_database_and_expected_limits(self):
        # SQLite for local development, PostgreSQL (Supabase) when DATABASE_URL is set; never a dummy backend any more.
        self.assertIn(settings.DATABASES["default"]["ENGINE"], {"django.db.backends.sqlite3", "django.db.backends.postgresql"})
        self.assertEqual(settings.TOXISCAN_MAX_CHARS, 2000)
        self.assertEqual(set(settings.TOXISCAN_MODELS) - {"A", "B", "C"}, set())
