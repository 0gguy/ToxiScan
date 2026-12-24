"""CSV batch analysis: validate the upload, run the chosen model, store every row, and build the downloadable result file.

Principles: nothing is silently dropped (invalid rows are reported and kept), nothing is fabricated (a row the model cannot
score stays unscored), text is never shortened, and every stored row belongs to the uploading user and to the batch."""
from __future__ import annotations

import csv
import io
import logging
import os
import re
from dataclasses import dataclass, field

from django.conf import settings
from django.utils import timezone

from ..constants import APPLICATION_FAILURE_STATUSES, CATEGORY_ORDER
from ..models import BatchJob
from . import inference, records

log = logging.getLogger("toxiscan_web.batch")

TEXT_COLUMN = "text"
ID_COLUMN = "id"


class BatchFileError(Exception):
    """The whole file is unusable. The message is written for the person who uploaded it."""


@dataclass
class BatchRow:
    number: int                     # position among the data rows (first data row = 1)
    ref: str
    text: str


@dataclass
class ParsedBatch:
    rows: list[BatchRow] = field(default_factory=list)
    issues: list[dict] = field(default_factory=list)    # invalid rows: {"row", "ref", "text", "reason"}
    total: int = 0
    blank_lines: int = 0


def parse_csv(raw: bytes, *, max_bytes: int | None = None, max_rows: int | None = None) -> ParsedBatch:
    max_bytes = max_bytes or settings.TOXISCAN_BATCH_MAX_BYTES
    max_rows = max_rows or settings.TOXISCAN_BATCH_MAX_ROWS
    limit = settings.TOXISCAN_MAX_CHARS
    if len(raw) > max_bytes:
        raise BatchFileError(f"The file is {len(raw):,} bytes; the limit is {max_bytes:,} bytes.")
    if not raw.strip():
        raise BatchFileError("The file is empty.")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise BatchFileError("The file is not UTF-8 text. In your spreadsheet program, save it as 'CSV UTF-8'.") from None
    if "\x00" in content:
        raise BatchFileError("The file does not look like a text CSV file.")
    reader = csv.reader(io.StringIO(content, newline=""))
    try:
        header = next(reader)
    except (StopIteration, csv.Error):
        raise BatchFileError("The file has no header row.") from None
    names = [h.strip().lower() for h in header]
    if TEXT_COLUMN not in names:
        raise BatchFileError(f'The header row must contain a column named "{TEXT_COLUMN}". '
                             f"Columns found: {', '.join(h.strip() or '(blank)' for h in header)[:200]}.")
    if names.count(TEXT_COLUMN) > 1 or names.count(ID_COLUMN) > 1:
        raise BatchFileError('Each of the columns "text" and "id" may appear only once in the header row.')
    ti = names.index(TEXT_COLUMN)
    ii = names.index(ID_COLUMN) if ID_COLUMN in names else None

    parsed = ParsedBatch()
    try:
        for row in reader:
            if not row:                                          # a completely empty line is not a record
                parsed.blank_lines += 1
                continue
            parsed.total += 1
            if parsed.total > max_rows:
                raise BatchFileError(f"The file has more than {max_rows:,} data rows. Please split it into smaller files.")
            number = parsed.total
            ref = (row[ii].strip() if ii is not None and ii < len(row) else "")[:200]
            if len(row) != len(header):
                parsed.issues.append({"row": number, "ref": ref, "text": " | ".join(row)[:5000],
                                      "reason": f"wrong number of columns (the header has {len(header)}, this row has {len(row)})"})
                continue
            text = row[ti].replace("\r\n", "\n").replace("\r", "\n")
            if not text.strip():
                parsed.issues.append({"row": number, "ref": ref, "text": text, "reason": "the text is empty"})
            elif len(text) > limit:
                parsed.issues.append({"row": number, "ref": ref, "text": text,
                                      "reason": f"the text has {len(text):,} characters; the limit is {limit:,} (ToxiScan never shortens text)"})
            else:
                parsed.rows.append(BatchRow(number, ref, text))
    except csv.Error as exc:
        raise BatchFileError(f"The file could not be read as CSV ({str(exc)[:120]}).") from None
    if parsed.total == 0:
        raise BatchFileError("The file has a header row but no data rows.")
    return parsed


def safe_filename(name: str) -> str:
    base = os.path.basename(name or "upload.csv")
    base = re.sub(r"[^\w.\- ]+", "_", base, flags=re.UNICODE).strip() or "upload.csv"
    return base[:200]


def run_batch(owner, filename: str, raw: bytes, model_id: str) -> BatchJob:
    """Validate, analyse and store. Raises BatchFileError for an unusable file (nothing is stored in that case)."""
    parsed = parse_csv(raw)
    job = BatchJob.objects.create(
        owner=owner, filename=safe_filename(filename), model_id=model_id, status=BatchJob.Status.PROCESSING,
        total_rows=parsed.total, valid_rows=len(parsed.rows), invalid_rows=len(parsed.issues), issues=parsed.issues)
    try:
        results = inference.analyse_many([r.text for r in parsed.rows], model_id) if parsed.rows else []
        if results and all(r.get("status") in APPLICATION_FAILURE_STATUSES for r in results):
            # The model could not be used at all. Storing a row per text would only record "not analysed"; report it instead.
            job.status = BatchJob.Status.FAILED
            job.failure_reason = (results[0].get("error") or {}).get("message") or "The model could not be used."
        else:
            items = [(r.text, res, {"row_number": r.number, "row_ref": r.ref}) for r, res in zip(parsed.rows, results)]
            created = records.save_predictions_bulk(owner, items, model_id, job)
            job.scored_rows = sum(1 for p in created if p.scored)
            job.unscored_rows = len(created) - job.scored_rows
            job.status = BatchJob.Status.COMPLETED
    except Exception:                                           # noqa: BLE001 - details go to the log only
        log.exception("batch %s failed", job.pk)
        job.predictions.all().delete()
        job.scored_rows = job.unscored_rows = 0
        job.status = BatchJob.Status.FAILED
        job.failure_reason = "The batch could not be completed. Details are in the server log."
    job.completed_at = timezone.now()
    job.save()
    log.info("batch %s finished status=%s rows=%d invalid=%d scored=%d", job.pk, job.status, job.total_rows, job.invalid_rows, job.scored_rows)
    return job


# ------------------------------------------------------------------ download
EXPORT_COLUMNS = (["row", "id", "text", "model", "model_version", "language", "status", "scored", "predicted",
                   "probability_toxic", "threshold", "human_review_recommended", "human_review_reasons",
                   "model_warnings", "flagged_categories"] + [f"p_{c}" for c in CATEGORY_ORDER] + ["note"])
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def _cell(value) -> str:
    """Text for a CSV cell. A leading = + - @ would be run as a formula by spreadsheet programs, so such text gets a
    leading apostrophe (the only change made to the user's text, and only in the downloaded file)."""
    s = "" if value is None else str(value)
    return "'" + s if s.startswith(_FORMULA_START) else s


def export_csv(job: BatchJob) -> str:
    """The input rows with the model's outputs, in the original row order, including rows that were invalid."""
    preds = {p.row_number: p for p in job.predictions.select_related("model_version").prefetch_related("categories")}
    issues = {i["row"]: i for i in job.issues}
    out = io.StringIO()
    out.write("\ufeff")                                           # lets Excel read Bangla text correctly
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow(EXPORT_COLUMNS)
    for n in range(1, job.total_rows + 1):
        p, issue = preds.get(n), issues.get(n)
        if p is not None:
            probs = {c.name: c.probability for c in p.categories.all()}
            writer.writerow([n, _cell(p.row_ref), _cell(p.input_text), p.model_id,
                             p.model_version.model_version if p.model_version else "", p.language, p.status, str(p.scored).lower(),
                             {"toxic": "toxic", "non_toxic": "non-toxic"}.get(p.outcome, "not analysed"),
                             "" if p.probability is None else f"{p.probability:.6f}", "" if p.threshold is None else f"{p.threshold:.2f}",
                             str(p.human_review_recommended).lower(), _cell("; ".join(p.human_review_reasons)),
                             _cell("; ".join(p.warnings)), _cell("; ".join(p.flagged_categories))]
                            + [("" if c not in probs else f"{probs[c]:.6f}") for c in CATEGORY_ORDER]
                            + ["" if p.scored else "not scored: " + p.status])
        elif issue is not None:
            writer.writerow([n, _cell(issue.get("ref")), _cell(issue.get("text")), job.model_id, "", "", "invalid", "false", "invalid row",
                             "", "", "", "", "", ""] + [""] * len(CATEGORY_ORDER) + [_cell("invalid row: " + issue.get("reason", ""))])
    return out.getvalue()
