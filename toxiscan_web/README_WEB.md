# ToxiScan web application

A small Django website that lets a person paste one comment, choose Model A, B or C, and see the model's real prediction.
It calls the existing, unmodified inference package in `../toxiscan_inference/` and adds nothing to the research.

* Python, Django 5.2 (LTS), Django templates, HTML/CSS, vanilla JavaScript. No database, no accounts, no external services.
* Advisory only: a human moderator decides. Research prototype (CSE 466). Model B is CC BY-NC-SA 4.0, non-commercial academic use only.

## Quick start (Windows 11, PowerShell, from the repository root)

```powershell
git lfs pull                                   # only needed for Model B (440 MB weights)
python -m venv .venv                           # skip if you already have the project's .venv
.\.venv\Scripts\Activate.ps1
cd toxiscan_web
pip install -r requirements.txt                # inference requirements (existing file) + Django
Copy-Item .env.example .env                    # local settings; .env is git-ignored
python manage.py check
python manage.py test analyzer                 # mocked tests, no models needed
python manage.py runserver --noreload          # open http://127.0.0.1:8000/   (stop: Ctrl+C)
```

Use `--noreload`: Django's auto-reloader would start a second process and load Model B twice (about 1.3 GB each).
If `Activate.ps1` is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Only Models A and C (no PyTorch)? In `.env` set `TOXISCAN_MODELS=A,C`. Model B then shows as switched off.
If Model B is enabled but its weights or PyTorch are missing, the page says the model could not be loaded; nothing crashes.

## Real-model checks (optional, separate from the normal tests)

```powershell
$env:TOXISCAN_RUN_INTEGRATION = "1"
python manage.py test analyzer.tests.test_real_models -v 2
Remove-Item Env:TOXISCAN_RUN_INTEGRATION
```
They use invented neutral sentences, load the real models, and check that the web page shows exactly what the model returned.
Model B tests skip themselves if the weights are still a Git LFS pointer or PyTorch is not installed.
The existing package's own checks still apply: `python -I ..\toxiscan_inference\tests\smoke_test.py` (add `--models A C` without Model B).

> **Warning:** that existing script rewrites the tracked file `toxiscan_inference/tests/smoke_test_results.json` every time it runs (the web application never touches it), and with `--models A C` it records fewer checks than the stored reference run. After running it, `git status` will show that file as modified. Never `git add` it. Run your Git checks *before* the smoke test, and if you want a clean status afterwards, discard that change yourself with `git restore toxiscan_inference/tests/smoke_test_results.json`.

## Settings (`.env`)

| Variable | Meaning |
|---|---|
| `TOXISCAN_DEBUG` | `1` for local development (debug pages, static files). Anything else: no stack traces are ever shown |
| `TOXISCAN_SECRET_KEY` | optional; a random key is generated at start-up if empty |
| `TOXISCAN_ALLOWED_HOSTS` | comma-separated host names |
| `TOXISCAN_MODELS` | which models may be used (`A,B,C`); each loads lazily on first use |
| `TOXISCAN_INFERENCE_DIR` | optional; default is `../toxiscan_inference` |

## Privacy

Submitted text is analysed in memory and never stored or logged. The server log records only model, status, text length and timing.
The "This session" list lives in your browser tab (`sessionStorage`), holds model, outcome and probability only, and is cleared when the tab closes.

## Layout

```
toxiscan_web/
  manage.py  requirements.txt  .env.example  README_WEB.md  HANDOVER_GUIDE.md
  config/                      Django project: settings.py, urls.py, wsgi.py, asgi.py
  analyzer/
    services/inference.py      the ONLY code that talks to toxiscan_handover
    forms.py                   input validation (empty, 2,000-character limit, model choice)
    presenters.py              turns a result into what the page shows (never invents fields)
    scripts.py                 script (Banglish / Bangla) hints; advice only, never routing
    research.py                reads benchmark numbers for the About page from ai_context/research_metrics.json
    views.py  urls.py          pages: Home, Analyse, About
    tests/                     mocked unit tests + opt-in real-model tests
  templates/                   base, home, analyze, _result, about, 404, 500
  static/css/toxiscan.css      the whole visual design
  static/js/analyze.js         counter, script hint, loading state, tab-only history
```
