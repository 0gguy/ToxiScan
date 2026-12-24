> **Historical document. Current authoritative documentation: [`README_WEB.md`](README_WEB.md) (what the application does, how to run and test it), [`MANUAL_SETUP.md`](MANUAL_SETUP.md) (setup that needs your credentials) and [`DEPLOYMENT_CHECKLIST.md`](DEPLOYMENT_CHECKLIST.md).**
>
> **Superseded in part (2026-12-24).** This guide was written for the first, database-free version of the site (single text, no accounts, ZIP hand-over).
> The application now has accounts, a database, batches, history, a Data Story and a Model Card: see `README_WEB.md` and `MANUAL_SETUP.md`.
> The Git steps and the "which file to edit" ideas below still apply, but statements such as "no database" and "browser-tab-only history" are out of date.

# Handover guide: what you built and how to change it

## Your files vs the research files

| NEW: your Django application (`toxiscan_web/`) | EXISTING: never edit (research and models) |
|---|---|
| everything inside `toxiscan_web/` | `toxiscan_inference/` (runtimes, model files, adapter, thresholds), `docs/`, `research/`, `ai_context/`, root `*.md` files, `.gitattributes`, `.gitignore` |

## What the backend does

1. Receives the form (`views.analyze`) and validates it (`forms.py`): text must not be empty, must be at most 2,000 characters (never shortened), and a model (A, B or C) must be chosen.
2. Calls `inference.analyse(text, model_id)` (`services/inference.py`).
3. Hands the result to `presenters.build_result`, which prepares only the fields that exist, and renders `templates/analyze.html`.

## How Django talks to the existing inference service

`services/inference.py` puts `toxiscan_inference/src` first on `sys.path`, then creates one `toxiscan_handover.ToxiScanService(models=..., lazy=True)` per process.
Each model is loaded the first time someone selects it (guarded by a lock so two simultaneous first requests cannot load it twice).
Then it calls `service.predict(text, model_id="A" | "B" | "C")`. The returned dictionary is shown as is: no re-thresholding, no recalculated probabilities.
Failures become a generic "Not analysed" result; the technical detail goes only to the server log.

## How the three models are called

The same call for all three, `predict(text, model_id=<letter>)`, with the letter taken from the radio button. There is no automatic routing.
A = Banglish specialist, B = Bangla-script specialist (refuses Banglish), C = unified (scores both scripts, flags mixed script).
`scripts.py` only shows an advisory note when your text and chosen model do not match; the model still runs.

## What the frontend does

Home (what it is), Analyse (the main page: text box with live counter, model choice, loading indicator, result, "Analyse another text"), About (project, benchmark table read from `ai_context/research_metrics.json`, limitations, Model B licence).
A result shows: the model's overall prediction (or "Not analysed" with the reason), the calibrated probability against the model's own threshold, nine category rows (probability, threshold, detected or not), model warnings word for word, and the human-review recommendation.
An unscored result is never shown as non-toxic. `decision_confidence` (Model C) is deliberately not shown because the repository does not define what it means.

## Which file to edit

| I want to change… | Edit |
|---|---|
| Colours, fonts, spacing, layout | `static/css/toxiscan.css` (colours are variables at the top) |
| Wording or structure of a page | `templates/home.html`, `analyze.html`, `about.html`, `_result.html`, `base.html` (header, footer) |
| Counter, loading state, history behaviour | `static/js/analyze.js` |
| Short model descriptions | `MODEL_INFO` in `analyzer/views.py` |
| Validation rules or messages | `analyzer/forms.py` |
| What a result page shows | `analyzer/presenters.py` (+ `_result.html`) |
| How the models are called or loaded | `analyzer/services/inference.py` |
| Which models are on, hosts, debug | `.env` (see `config/settings.py`) |

Anything that changes what a model output means (thresholds, calibration, labels) is research, not application: do not do it here.

## Start, stop, test

Start: `python manage.py runserver --noreload` from `toxiscan_web` with the virtual environment active. Stop: Ctrl+C.
Tests: `python manage.py test analyzer` (mocked). Real models: see `README_WEB.md`.

## Adding it to GitHub (PowerShell, from your local `Toxiscan` folder)

```powershell
# 0. Baseline before you add anything
cd C:\path\to\Toxiscan
git status --short                      # should print nothing
git rev-parse --short HEAD

# 1. Extract the ZIP here so that toxiscan_web\ sits next to toxiscan_inference\
Expand-Archive -Path "$HOME\Downloads\toxiscan_web.zip" -DestinationPath .

# 2. Confirm only new files appeared and nothing existing changed (do this BEFORE running any smoke test)
git status --short                      # expect exactly one line:  ?? toxiscan_web/
git diff --stat                         # expect no output
git diff --quiet; if ($LASTEXITCODE -eq 0) { "OK: no tracked file modified" } else { "STOP: a tracked file changed" }
git status --porcelain | Where-Object { $_ -notmatch '^\?\? toxiscan_web/' }    # expect no output

# 3. Now run the application once (see README_WEB.md). CAUTION: if you also run the existing
#    toxiscan_inference\tests\smoke_test.py, that script rewrites its own tracked file
#    toxiscan_inference/tests/smoke_test_results.json, so git will then show it as modified. That is the old script's
#    behaviour, not your app. Never stage it. To get a clean status again (your choice):
#       git restore toxiscan_inference/tests/smoke_test_results.json

# 4. Stage ONLY the new folder, and check what is staged
git add toxiscan_web
git diff --cached --name-only | Where-Object { $_ -notlike 'toxiscan_web/*' }    # expect no output
git status --short

# 5. Commit and push (main, or use a branch: git checkout -b feature/django-app first, then push -u origin feature/django-app)
git commit -m "feat(web): add Django web application for ToxiScan"
git push origin main
```
Git may print "LF will be replaced by CRLF" warnings for the new files on Windows. That is harmless.
Do not leave `.env` or `db.sqlite3` in the folder to be committed; the repository's `.gitignore` already excludes `.env`, `*.zip`, `*.log`.

## Optional: record it in the project's tracking files (you do this, separately)

The repository's `PROGRESS.md` and `DECISIONS.md` ask the Django developer to log progress. They are existing files, so this ZIP does not touch them.
If you want to, add a dated line yourself later, for example: "Django application added in `toxiscan_web/` (Django 5.2, no database, browser-tab-only history, lazy model loading); tests: `python manage.py test analyzer`."

## What was and was not verified at hand-over

* Verified in the build environment (Python 3.12, Django 5.2.20): `manage.py check`, the mocked tests, the page-to-model round trip with the real Models A and C, graceful behaviour when Model B cannot load, and the live server (all pages and static files served).
* NOT verified there: Model B with real weights, Windows 11, Python 3.13, a real browser (layout and JavaScript on phone and desktop widths). Please check these on your machine.
