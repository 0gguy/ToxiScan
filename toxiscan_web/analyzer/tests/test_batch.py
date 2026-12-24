"""CSV upload, validation, batch inference (mocked adapter), storage and the downloadable results file."""
import csv
import io
from unittest import mock

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from analyzer.models import BatchJob, Prediction
from analyzer.services import batch, inference
from . import factories as F


def csv_bytes(*lines, encoding="utf-8"):
    return ("\r\n".join(lines) + "\r\n").encode(encoding)


def fake_many(texts, model_id):
    """Stands in for the adapter: a normal result per text, or a refusal for texts containing REFUSE."""
    return [F.unscored(model_id, "unsupported_script") if "REFUSE" in t else F.scored(model_id, toxic="TOXIC" in t, flagged=["Insult-based"] if "TOXIC" in t else ())
            for t in texts]


class ParseTests(TestCase):
    def test_a_valid_file_with_an_id_column(self):
        parsed = batch.parse_csv(csv_bytes("id,text", "a1,ajke ar kono kaj nai", "a2,আজকের আবহাওয়া"))
        self.assertEqual((parsed.total, len(parsed.rows), len(parsed.issues)), (2, 2, 0))
        self.assertEqual([(r.number, r.ref, r.text) for r in parsed.rows], [(1, "a1", "ajke ar kono kaj nai"), (2, "a2", "আজকের আবহাওয়া")])

    def test_header_matching_ignores_case_and_spaces_and_a_byte_order_mark(self):
        parsed = batch.parse_csv("\ufeff Text ,ID\r\nhello there,7\r\n".encode("utf-8"))
        self.assertEqual(parsed.rows[0].text, "hello there")
        self.assertEqual(parsed.rows[0].ref, "7")

    def test_the_text_is_kept_exactly_including_quotes_commas_and_newlines(self):
        parsed = batch.parse_csv('text\r\n"a, b ""quoted""\r\nsecond line"\r\n'.encode("utf-8"))
        self.assertEqual(parsed.rows[0].text, 'a, b "quoted"\nsecond line')

    def test_empty_lines_are_not_rows_but_whitespace_rows_are_kept_and_reported(self):
        parsed = batch.parse_csv(csv_bytes("text", "one", "", "two", "   "))
        self.assertEqual((parsed.total, parsed.blank_lines, len(parsed.rows), len(parsed.issues)), (3, 1, 2, 1))
        self.assertIn("empty", parsed.issues[0]["reason"])

    def test_file_level_problems_are_refused_with_a_clear_message(self):
        cases = {
            "empty": (b"", "empty"),
            "no header text": (csv_bytes("comment", "hello"), 'named "text"'),

            "header only": (csv_bytes("text"), "no data rows"),
            "two text columns": (csv_bytes("text,Text", "a,b"), "only once"),
            "not utf-8": ("text\r\nভালো".encode("utf-16"), "UTF-8"),
            "binary": (b"text\r\n\x00\x01\x02", "text CSV"),
        }
        for name, (raw, fragment) in cases.items():
            with self.subTest(name), self.assertRaises(batch.BatchFileError) as caught:
                batch.parse_csv(raw)
            self.assertIn(fragment, str(caught.exception))

    def test_the_size_and_row_limits(self):
        with self.assertRaisesRegex(batch.BatchFileError, "limit is 50 bytes"):
            batch.parse_csv(csv_bytes("text", "x" * 100), max_bytes=50)
        with self.assertRaisesRegex(batch.BatchFileError, "more than 3 data rows"):
            batch.parse_csv(csv_bytes("text", "a", "b", "c", "d"), max_rows=3)
        self.assertEqual(batch.parse_csv(csv_bytes("text", "a", "b", "c"), max_rows=3).total, 3)

    def test_invalid_rows_are_reported_not_dropped(self):
        long_text = "x" * 2001
        parsed = batch.parse_csv(csv_bytes("id,text", "r1,fine text", "r2,   ", "r3," + long_text, "r4,too,many,columns", "r5"))
        self.assertEqual([r.ref for r in parsed.rows], ["r1"])
        self.assertEqual(parsed.total, 5)
        by_row = {i["row"]: i for i in parsed.issues}
        self.assertEqual(sorted(by_row), [2, 3, 4, 5])
        self.assertIn("empty", by_row[2]["reason"])
        self.assertIn("2,001 characters", by_row[3]["reason"])
        self.assertEqual(by_row[3]["text"], long_text)                         # the text is kept whole, never shortened
        self.assertIn("wrong number of columns", by_row[4]["reason"])
        self.assertIn("wrong number of columns", by_row[5]["reason"])

    def test_exactly_the_character_limit_is_accepted(self):
        self.assertEqual(len(batch.parse_csv(csv_bytes("text", "x" * 2000)).rows), 1)

    def test_safe_filename(self):
        self.assertEqual(batch.safe_filename("../../etc/pass wd.csv"), "pass wd.csv")
        self.assertEqual(batch.safe_filename(""), "upload.csv")
        self.assertLessEqual(len(batch.safe_filename("a" * 500 + ".csv")), 200)


@mock.patch.object(inference, "analyse_many", side_effect=fake_many)
class RunBatchTests(TestCase):
    def setUp(self):
        self.user = F.make_user()

    def test_results_are_stored_with_the_owner_the_batch_and_the_row(self, _):
        raw = csv_bytes("id,text", "x1,hello TOXIC thing", "x2,hello nice thing", "x3,", "x4,REFUSE me")
        job = batch.run_batch(self.user, "data.csv", raw, "A")
        job.refresh_from_db()
        self.assertEqual((job.owner, job.model_id, job.status), (self.user, "A", BatchJob.Status.COMPLETED))
        self.assertEqual((job.total_rows, job.valid_rows, job.invalid_rows, job.scored_rows, job.unscored_rows), (4, 3, 1, 2, 1))
        rows = {p.row_number: p for p in job.predictions.all()}
        self.assertEqual(sorted(rows), [1, 2, 4])
        self.assertTrue(all(p.owner == self.user and p.batch == job for p in rows.values()))
        self.assertEqual((rows[1].row_ref, rows[1].is_toxic, rows[1].flagged_categories), ("x1", True, ["Insult-based"]))
        self.assertIs(rows[2].is_toxic, False)
        self.assertEqual((rows[4].scored, rows[4].is_toxic, rows[4].status), (False, None, "unsupported_script"))   # refused, not "non-toxic"
        self.assertEqual(job.issues[0]["row"], 3)
        self.assertEqual(job.completed_at is not None, True)

    def test_the_selected_model_is_passed_to_the_adapter(self, mocked):
        batch.run_batch(self.user, "d.csv", csv_bytes("text", "one", "two"), "C")
        mocked.assert_called_once_with(["one", "two"], "C")

    def test_a_file_with_only_invalid_rows_completes_with_no_predictions(self, _):
        job = batch.run_batch(self.user, "d.csv", csv_bytes("text", " ", "  "), "A")
        self.assertEqual((job.status, job.valid_rows, job.invalid_rows, job.predictions.count()), (BatchJob.Status.COMPLETED, 0, 2, 0))

    def test_an_unusable_file_stores_nothing(self, _):
        with self.assertRaises(batch.BatchFileError):
            batch.run_batch(self.user, "d.csv", b"", "A")
        self.assertEqual(BatchJob.objects.count(), 0)

    def test_when_no_model_can_be_used_the_batch_fails_and_stores_no_predictions(self, mocked):
        mocked.side_effect = lambda texts, m: [inference.app_result(m, "model_unavailable") for _ in texts]
        job = batch.run_batch(self.user, "d.csv", csv_bytes("text", "a", "b"), "B")
        self.assertEqual(job.status, BatchJob.Status.FAILED)
        self.assertIn("could not be loaded", job.failure_reason)
        self.assertEqual(Prediction.objects.count(), 0)

    def test_an_unexpected_error_marks_the_batch_failed_and_leaves_no_partial_rows(self, _):
        with mock.patch("analyzer.services.batch.records.save_predictions_bulk", side_effect=RuntimeError("boom")), self.assertLogs("toxiscan_web.batch", "ERROR"):
            job = batch.run_batch(self.user, "d.csv", csv_bytes("text", "a", "b"), "A")
        self.assertEqual(job.status, BatchJob.Status.FAILED)
        self.assertEqual(Prediction.objects.count(), 0)
        self.assertNotIn("boom", job.failure_reason)

    def test_raw_text_is_never_logged(self, _):
        with self.assertLogs("toxiscan_web", "INFO") as logs:
            batch.run_batch(self.user, "d.csv", csv_bytes("text", "RAW_BATCH_MARKER_4471"), "A")
        self.assertNotIn("RAW_BATCH_MARKER_4471", "\n".join(logs.output))


@mock.patch.object(inference, "analyse_many", side_effect=fake_many)
class ExportTests(TestCase):
    def read(self, job):
        text = batch.export_csv(job)
        self.assertTrue(text.startswith("\ufeff"))
        return list(csv.reader(io.StringIO(text.lstrip("\ufeff"), newline="")))

    def test_the_file_has_the_input_rows_and_the_prediction_outputs(self, _):
        user = F.make_user()
        job = batch.run_batch(user, "d.csv", csv_bytes("id,text", "k1,hello TOXIC one", "k2,আজকের আবহাওয়া", "k3,", "k4,REFUSE it"), "A")
        rows = self.read(job)
        self.assertEqual(rows[0], batch.EXPORT_COLUMNS)
        self.assertEqual(len(rows), 1 + 4)                                      # every row of the upload is present
        by_id = {r[1]: dict(zip(batch.EXPORT_COLUMNS, r)) for r in rows[1:]}
        self.assertEqual((by_id["k1"]["predicted"], by_id["k1"]["scored"], by_id["k1"]["flagged_categories"]), ("toxic", "true", "Insult-based"))
        self.assertEqual(by_id["k1"]["text"], "hello TOXIC one")
        self.assertEqual(by_id["k2"]["text"], "আজকের আবহাওয়া")
        self.assertEqual((by_id["k2"]["predicted"], by_id["k2"]["language"]), ("non-toxic", "bangla"))
        self.assertEqual(by_id["k3"]["predicted"], "invalid row")
        self.assertIn("empty", by_id["k3"]["note"])
        self.assertEqual((by_id["k4"]["predicted"], by_id["k4"]["scored"], by_id["k4"]["probability_toxic"]), ("not analysed", "false", ""))
        self.assertIn("unsupported_script", by_id["k4"]["note"])
        self.assertTrue(0.0 <= float(by_id["k1"]["probability_toxic"]) <= 1.0)
        self.assertEqual([r[0] for r in rows[1:]], ["1", "2", "3", "4"])        # original order

    def test_spreadsheet_formulas_in_user_text_are_defused_in_the_download(self, _):
        job = batch.run_batch(F.make_user(), "d.csv", csv_bytes("id,text", '=1+1,=HYPERLINK("http://x.example")', "+cmd,@SUM(A1)", "-5,-negative start"), "A")
        rows = self.read(job)
        cells = [c for r in rows[1:] for c in (r[1], r[2])]
        self.assertTrue(all(not c.startswith(("=", "+", "-", "@")) for c in cells), cells)
        self.assertEqual(rows[1][2], "'=HYPERLINK(\"http://x.example\")")

    def test_the_download_never_contains_another_users_rows(self, _):
        a, b = F.make_user("a@example.test"), F.make_user("b@example.test")
        job_a = batch.run_batch(a, "a.csv", csv_bytes("text", "ALICE_ROW"), "A")
        batch.run_batch(b, "b.csv", csv_bytes("text", "BOB_ROW"), "A")
        self.assertNotIn("BOB_ROW", batch.export_csv(job_a))


@mock.patch.object(inference, "analyse_many", side_effect=fake_many)
class BatchViewTests(TestCase):
    def setUp(self):
        self.user = F.make_user("up@example.test")
        self.client.force_login(self.user)
        self.url = reverse("analyzer:batch_new")

    def upload(self, raw, name="comments.csv", model="A"):
        return self.client.post(self.url, {"file": SimpleUploadedFile(name, raw, content_type="text/csv"), "model": model})

    def test_the_page_explains_the_format_and_limits(self, _):
        r = self.client.get(self.url)
        self.assertContains(r, "named <code>text</code>")
        self.assertContains(r, "500 data rows")
        self.assertContains(r, reverse("analyzer:batch_template"))

    def test_a_valid_upload_redirects_to_the_batch_and_shows_the_results(self, _):
        r = self.upload(csv_bytes("id,text", "p1,hello nice", "p2,hello TOXIC", "p3,", "p4,REFUSE"))
        job = BatchJob.objects.get()
        self.assertRedirects(r, reverse("analyzer:batch_detail", args=[job.pk]))
        page = self.client.get(reverse("analyzer:batch_detail", args=[job.pk]))
        self.assertContains(page, "Download results")
        self.assertContains(page, "Invalid rows (1)")
        self.assertContains(page, "the text is empty")
        self.assertContains(page, "Predicted toxic")
        self.assertContains(page, "Not analysed")
        self.assertContains(page, "does not mean the text is safe")

    def test_the_download_is_a_csv_attachment_with_every_row(self, _):
        self.upload(csv_bytes("id,text", "p1,hello nice", "p2,"))
        job = BatchJob.objects.get()
        r = self.client.get(reverse("analyzer:batch_download", args=[job.pk]))
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r["Content-Type"].startswith("text/csv"))
        self.assertIn(f"toxiscan_batch_{job.pk}_modelA.csv", r["Content-Disposition"])
        self.assertIn("attachment", r["Content-Disposition"])
        self.assertEqual(r["X-Content-Type-Options"], "nosniff")
        self.assertEqual(len(list(csv.reader(io.StringIO(r.content.decode("utf-8-sig"))))), 3)

    def test_problems_with_the_file_are_shown_on_the_form(self, _):
        cases = [(b"", "empty"), (csv_bytes("comment", "x"), "must contain a column named"), (csv_bytes("text"), "no data rows"),
                 ("text\r\nx".encode("utf-16"), "UTF-8")]
        for raw, fragment in cases:
            with self.subTest(fragment):
                r = self.upload(raw)
                self.assertEqual(r.status_code, 200)
                self.assertContains(r, fragment)
        self.assertEqual(BatchJob.objects.count(), 0)

    def test_only_csv_files_and_a_chosen_model_are_accepted(self, _):
        self.assertContains(self.upload(b"text\r\nx", name="data.txt"), "ends in .csv")
        self.assertContains(self.upload(b"text\r\nx", model="Z"), "Please choose Model A, B or C")
        r = self.client.post(self.url, {"model": "A"})
        self.assertContains(r, "Please choose a CSV file")

    @override_settings(TOXISCAN_BATCH_MAX_BYTES=200)
    def test_an_oversized_file_is_refused_by_the_form(self, _):
        self.assertContains(self.upload(csv_bytes("text", "x" * 400)), "limit is 200 bytes")

    @override_settings(TOXISCAN_BATCH_MAX_BYTES=200)
    def test_an_oversized_declared_upload_is_refused_before_it_is_read(self, _):
        r = self.client.post(self.url, {"model": "A"}, CONTENT_LENGTH=str(10 * 1024 * 1024))
        self.assertEqual(r.status_code, 413)
        self.assertContains(r, "larger than", status_code=413)

    @override_settings(TOXISCAN_BATCH_MAX_ROWS=2)
    def test_too_many_rows_are_refused_with_the_limit_stated(self, _):
        self.assertContains(self.upload(csv_bytes("text", "a", "b", "c")), "more than 2 data rows")

    @override_settings(TOXISCAN_MODELS=("A", "C"))
    def test_a_switched_off_model_cannot_be_chosen(self, _):
        self.assertContains(self.upload(csv_bytes("text", "a"), model="B"), "switched off")

    def test_a_failed_batch_says_so_and_offers_no_download(self, mocked):
        mocked.side_effect = lambda texts, m: [inference.app_result(m, "model_unavailable") for _ in texts]
        r = self.upload(csv_bytes("text", "a"), model="B")
        job = BatchJob.objects.get()
        self.assertEqual(job.status, "failed")
        page = self.client.get(reverse("analyzer:batch_detail", args=[job.pk]))
        self.assertContains(page, "could not be analysed")
        self.assertNotContains(page, "Download results")
        dl = self.client.get(reverse("analyzer:batch_download", args=[job.pk]))
        self.assertEqual(dl.status_code, 302)

    def test_the_template_file_is_a_valid_upload(self, _):
        raw = self.client.get(reverse("analyzer:batch_template")).content
        parsed = batch.parse_csv(raw)
        self.assertEqual((len(parsed.rows), len(parsed.issues)), (2, 0))

    def test_the_list_shows_only_own_batches_and_other_users_batches_are_404(self, _):
        self.upload(csv_bytes("text", "mine"))
        other = F.make_user("other@example.test")
        theirs = batch.run_batch(other, "theirs.csv", csv_bytes("text", "THEIRS_ONLY"), "A")
        listing = self.client.get(reverse("analyzer:batch_list"))
        self.assertContains(listing, "comments.csv")
        self.assertNotContains(listing, "theirs.csv")
        for name in ("analyzer:batch_detail", "analyzer:batch_download"):
            self.assertEqual(self.client.get(reverse(name, args=[theirs.pk])).status_code, 404, name)

    def test_batch_rows_appear_in_the_history_with_their_batch(self, _):
        self.upload(csv_bytes("text", "from a file"))
        r = self.client.get(reverse("analyzer:history"), {"source": "batch"})
        self.assertContains(r, "from a file")
        self.assertContains(r, "batch")
        self.assertNotContains(self.client.get(reverse("analyzer:history"), {"source": "single"}), "from a file")


class AnalyseManyTests(TestCase):
    """The adapter wrapper used by batches (the real adapter is mocked here)."""

    def setUp(self):
        inference.reset_for_tests()
        self.addCleanup(inference.reset_for_tests)

    def test_chunks_and_order(self):
        svc = mock.Mock()
        svc.predict_batch.side_effect = lambda texts, model_id: [F.scored(model_id, p=0.1 + len(t) / 1000) for t in texts]
        with mock.patch.object(inference, "get_service", return_value=svc), override_settings(TOXISCAN_BATCH_CHUNK=2):
            out = inference.analyse_many(["a", "bb", "ccc", "dddd", "eeeee"], "A")
        self.assertEqual([round(r["binary"]["probability"], 3) for r in out], [0.101, 0.102, 0.103, 0.104, 0.105])
        self.assertEqual(svc.predict_batch.call_count, 3)
        self.assertEqual(svc.predict_batch.call_args_list[0].args[0], ["a", "bb"])        # texts are passed on unchanged

    def test_a_failing_chunk_gives_unscored_results_for_that_chunk_only(self):
        svc = mock.Mock()
        svc.predict_batch.side_effect = [[F.scored("A"), F.scored("A")], RuntimeError("boom")]
        with mock.patch.object(inference, "get_service", return_value=svc), override_settings(TOXISCAN_BATCH_CHUNK=2), self.assertLogs("toxiscan_web.inference", "ERROR"):
            out = inference.analyse_many(["a", "b", "c"], "A")
        self.assertEqual([r["scored"] for r in out], [True, True, False])
        self.assertEqual(out[2]["status"], "error")

    def test_a_wrong_number_of_results_is_not_accepted(self):
        svc = mock.Mock()
        svc.predict_batch.return_value = [F.scored("A")]
        with mock.patch.object(inference, "get_service", return_value=svc), self.assertLogs("toxiscan_web.inference", "ERROR"):
            out = inference.analyse_many(["a", "b"], "A")
        self.assertEqual([r["status"] for r in out], ["error", "error"])

    def test_a_model_that_cannot_load_gives_unscored_results(self):
        with mock.patch.object(inference, "get_service", side_effect=RuntimeError("x")), self.assertLogs("toxiscan_web.inference", "ERROR"):
            out = inference.analyse_many(["a", "b"], "B")
        self.assertEqual([r["status"] for r in out], ["model_unavailable"] * 2)
        self.assertFalse(any(r["scored"] for r in out))

    @override_settings(TOXISCAN_MODELS=("A",))
    def test_a_switched_off_model_is_not_called(self):
        with mock.patch.object(inference, "get_service") as gs:
            out = inference.analyse_many(["a"], "C")
        gs.assert_not_called()
        self.assertEqual(out[0]["status"], "model_disabled")

    def test_an_unknown_model_is_a_programming_error(self):
        with self.assertRaises(ValueError):
            inference.analyse_many(["a"], "Z")
