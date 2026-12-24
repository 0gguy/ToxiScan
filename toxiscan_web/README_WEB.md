# ToxiScan web application

A Django website around the three frozen ToxiScan models (`../toxiscan_inference/`). Anyone can analyse one text with a model they choose.
Signed-in users also keep a private history and can analyse CSV files. The site also has a Data Story (charts from the saved research results) and a Model Card.
It adds nothing to the research: thresholds, calibration and models are untouched.

* Python 3.13, Django 5.2 (LTS), Django templates, HTML/CSS, vanilla JavaScript, Chart.js (vendored in `static/vendor/chartjs/`).
* Database: Supabase PostgreSQL (`DATABASE_URL`); a local SQLite file when it is not set. Sign-in: Google (django-allauth). Static files: WhiteNoise (when debug is off).
* Advisory only: a human moderator decides. Research prototype (CSE 466). Model B is CC BY-NC-SA 4.0, non-commercial academic use only.
* **Status:** implemented and tested locally. Not deployed, not production-ready. Local administrator setup is done and tested; a Supabase connection and the migrations were confirmed earlier (owner-reported, not re-verified in the documentation phase); the Google sign-in page and button work, but a **complete Google sign-in and callback has not been verified yet**.

**Which document to read:** this file describes what the application does and how to run and test it. **[MANUAL_SETUP.md](MANUAL_SETUP.md) is the authoritative setup guide**
for the steps only you can do (Supabase, Google, administrator account and code). **[DEPLOYMENT_CHECKLIST.md](DEPLOYMENT_CHECKLIST.md)** lists what must be decided and done before any real deployment.
`HANDOVER_GUIDE.md` is historical.

## Apps

| App | Responsibility |
|---|---|
| `accounts` | Google sign-in rules, user profiles and roles (`user`, `admin`), the administrator gate (staff account **plus** a server-side access code, with lock-out), the `/staff/` dashboard |
| `analyzer` | The only code that talks to the inference package (`services/inference.py`); single analysis, stored predictions, history with search and filters, CSV batches and downloads |
| `insights` | Data Story (charts built from the saved research results) and the Model Card |

`config/` holds settings and URLs. Frozen inference code is never edited; `analyzer/services/inference.py` also keeps the package's project root correct
(`prepare_package()`), so the models load whatever folder the server is started from.

## Who can do what

| Page | Guest | Signed-in user (Google) | Administrator |
|---|---|---|---|
| `/`, `/about/`, `/insights/story/`, `/insights/model-card/`, `/accounts/login/` | yes | yes | yes |
| `/analyze/` (single text, Models A, B, C) | yes, **result shown, nothing saved** | yes, **saved to their own history** | as a normal user |
| `/history/`, `/history/<id>/`, `/history/summary.json` | redirected to sign in | their own records only (others return 404) | as a normal user |
| `/batches/`, `/batches/new/`, `/batches/template.csv`, `/batches/<id>/`, `/batches/<id>/download/` | redirected to sign in | their own batches only | as a normal user |
| `/accounts/profile/` | redirected to sign in | yes | yes |
| `/staff/`, `/admin/` | redirected to the administrator sign-in | refused (403) | yes, after password **and** access code |

* **Guests.** Single-text analysis uses the real models and shows the full result. The text and result are **not written to the database** (no `Prediction`, `PredictionCategory`, `BatchJob` or user record).
  The storage layer itself refuses a guest as a second safeguard. The only thing kept is the "This session" list in the browser tab (model, outcome and probability, never the text).
  Guests get no history, saved details, batch analysis or downloads. The navigation hides those links and the pages redirect to sign-in on the server.
* **Signed-in users.** Google is the only way in. Local sign-up and passwords are closed. A successful analysis is saved under the user's own account, together with the nine category outputs,
  the model version and the language. A text no model could analyse (for example Model B off) is not saved. Ownership is enforced on the server for every history and batch URL.
* **Administrators.** All of these are required: an **active staff account** (superuser or staff), the **Administrator** profile role, and the **access code** from the server environment variable
  `TOXISCAN_ADMIN_CODE`. If the variable is empty the staff area stays closed. A staff user created with `createsuperuser` gets the role automatically. Google sign-in can never enter or create a staff account.
  The verified code lasts `TOXISCAN_ADMIN_SESSION_MINUTES` (30) and five wrong attempts lock further attempts for 15 minutes (per user name and per address).

### What administrators can do

* **`/staff/` dashboard (read-only, no actions):** counts of normal users, administrators, predictions and batches; predictions per model; failed administrator sign-ins in the last 24 hours;
  the ten latest sign-in attempts; a 14-day usage chart; a button to the Django admin site.
* **Django admin (`/admin/`):** a superuser has Django's full permissions. A staff user who is not a superuser sees only what has been granted to them individually.

| Model | View | Add | Edit | Delete |
|---|---|---|---|---|
| User (with Profile inline), Profile | yes | yes | yes | yes |
| Prediction (with categories), BatchJob, ModelVersion | yes (all fields read-only) | no | no | yes (Django default; not restricted) |
| AdminGateAttempt (audit trail) | yes | no | no | yes (Django default) |
| Groups, sites, allauth tables | Django defaults | | | |

* **Administrators can read stored prediction text and the e-mail addresses and names of accounts** through the admin site. Stated on the Model Card. Deleting a user also deletes their predictions and batches.
* Deletion permissions were deliberately left as Django's defaults. Restricting them is a possible later improvement, not a current behaviour.

## Batch analysis (sign-in required)

* A **UTF-8 `.csv`** with a header row. Required column: **`text`**. Optional column: **`id`**, copied to the results. Each of those names may appear only once.
* Limits: **1 MiB** and **500 data rows** by default (`TOXISCAN_BATCH_MAX_BYTES`, `TOXISCAN_BATCH_MAX_ROWS`). An over-size upload is refused before it is read. Each text is limited to 2,000 characters and never shortened.
* **One model per file**, chosen by the user. Texts go to the inference package in chunks of 32.
* **Invalid rows are kept and listed with a reason**, never silently dropped: empty text, text over 2,000 characters, or the wrong number of columns. Only completely empty lines are ignored.
* **Template download:** `/batches/template.csv`. **Result download:** `/batches/<id>/download/` (`toxiscan_batch_<id>_model<A|B|C>.csv`, one row per input row including invalid ones; a leading apostrophe is added to cells that could be read as spreadsheet formulas).
* Every batch, row and prediction belongs to the user who uploaded it; other users get 404.

## Google sign-in

Short version (full steps, including the Google Cloud Console, are in [MANUAL_SETUP.md](MANUAL_SETUP.md) section 2). Variable names: `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET` (values only in `.env`).
Callback route: `/auth/google/login/callback/`, so the redirect URIs to register are `http://localhost:8000/auth/google/login/callback/` and `http://127.0.0.1:8000/auth/google/login/callback/`.
Restart Django after changing credentials. Until both are set, `/auth/google/*` answers 404 and the sign-in page says Google is not set up.

## Database models

`accounts.Profile` (role per user), `accounts.AdminGateAttempt` (sign-in audit and rate limit; never a password or code), `analyzer.ModelVersion` (which frozen bundle produced a result, by manifest hash),
`analyzer.BatchJob` (an upload and its invalid rows), `analyzer.Prediction` (owner, text, model, version, language, outcome, probability, review flags, full result, time) and `analyzer.PredictionCategory` (the nine category outputs).
Apart from these, the database holds the standard Django and django-allauth tables.

## Run, migrate and test (Windows, PowerShell, from the repository root)

```powershell
git lfs pull                                   # Model B's 440 MB weights; see "Model B availability" below
python -m venv .venv                           # skip if .venv exists
.\.venv\Scripts\Activate.ps1
cd toxiscan_web
pip install -r requirements.txt
Copy-Item .env.example .env                    # then fill in what MANUAL_SETUP.md says; .env is git-ignored
python manage.py migrate                       # uses DATABASE_URL (Supabase) when set in .env, else local SQLite
python manage.py check
python manage.py runserver --noreload          # http://localhost:8000/   (stop: Ctrl+C)
```

Use `--noreload`: the auto-reloader would load Model B twice (about 1.3 GB each). With no `.env`, set `TOXISCAN_DEBUG=1` and (for sessions to survive a restart) a fixed `TOXISCAN_SECRET_KEY`.
Only Models A and C? Set `TOXISCAN_MODELS=A,C`; Model B then shows as switched off.
Use `http://localhost:8000` (or `127.0.0.1`) consistently: it must match a Google redirect URI exactly, and cookies are per host.

### Database behaviour

* **Normal development and running** (`runserver`, `migrate`, `createsuperuser`, `shell`): PostgreSQL through `DATABASE_URL` when it is set, otherwise the local SQLite file `db.sqlite3` (git-ignored).
* **Supabase:** a connection and the migrations were confirmed earlier in the project (owner-reported; not re-verified during the documentation phase). For a new or production database, run `migrate` once on purpose and read the output.
* **`manage.py test` never uses `DATABASE_URL`.** It runs on a temporary local SQLite database even when `.env` contains the Supabase URL, so tests cannot create or touch a database on Supabase.

### Tests

```powershell
cd toxiscan_web
python manage.py test                          # SQLite by default; mocked inference; the real-model tests are skipped
```
Last full default run: 252 tests passed, 19 skipped (the opt-in real-model tests listed below).

* **Real-model checks** (invented neutral sentences only; they load the real models, which takes a while and about 1.3 GB for Model B):
  ```powershell
  $env:TOXISCAN_RUN_INTEGRATION = "1"
  python manage.py test
  Remove-Item Env:TOXISCAN_RUN_INTEGRATION
  ```
  Model B tests skip themselves if its weights are still a Git LFS pointer or PyTorch is missing.
* **Explicit PostgreSQL opt-in for tests (use only against a throw-away database):** set `TOXISCAN_TEST_USE_DATABASE_URL=1`. Django then creates and destroys a `test_...` database on the server named by `DATABASE_URL`.
  Do **not** do this against the Supabase project that holds real data.
  ```powershell
  $env:TOXISCAN_TEST_USE_DATABASE_URL = "1"      # a non-empty value that works in PowerShell
  python manage.py test
  Remove-Item Env:TOXISCAN_TEST_USE_DATABASE_URL
  ```
* **PowerShell caveat:** `$env:NAME = ""` does **not** set an empty value. It **deletes** the variable, so settings then fall back to the value in `.env`. That is why blanking `DATABASE_URL`
  never kept tests off Supabase, and why the SQLite default is built into the settings instead. To clear a variable use `Remove-Item Env:NAME`; to override with "empty" use Git Bash (`export NAME=""`).
* The package's own `smoke_test.py` rewrites the tracked `toxiscan_inference/tests/smoke_test_results.json` each time it runs; restore that file afterwards (the web application never touches it).

### Model B availability

Model B's weights are a Git LFS object. When last checked, that object was **not available** from `https://github.com/0gguy/ToxiScan` (404) and this has not been re-checked; without it Model B cannot load.
Do not copy or redistribute the weights without the owner's explicit approval (CC BY-NC-SA 4.0, non-commercial academic use). Models A and C do not need it.

## Privacy

* Text a **signed-in user** analyses is **stored in the database under their account**, with the result, model version, language and time, so they can review it. Guests' text is not stored.
* Only the owner sees their records in the application. **Administrators can read stored records and account details** through the administration site.
* The server log never contains submitted text or the administrator code; it records only model, status, text length and timing.
* Passwords and access codes are never stored by this application. Google sign-in gives ToxiScan your e-mail address and name, not your Google password.

## Limits that matter

One comment is limited to 2,000 characters and is **never shortened**: longer text is rejected (single) or reported as an invalid row (batch).
A text a model cannot analyse is stored (for signed-in users) as "Not analysed", never as "non-toxic", and is shown the same way to guests. Benchmark scores on the Data Story and Model Card describe a whole test set; they are not the probability shown for one comment.
