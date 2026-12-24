# Decisions

## Approved (owner)
| # | Decision |
|---|---|
| D1 | Final selected candidates: **A = B4cal** (Banglish), **B = R9c** (Bangla), **C = C3aug** (unified). Frozen |
| D2 | Thresholds and calibration are frozen: A 0.5 / 0.25 (Platt); B 0.8 / 0.4 (temperature T 1.9957 / 1.2577); C 0.5 / 0.3 (Platt) |
| D3 | No reselection, retuning or re-evaluation on the held-out test set. The coordinated evaluation ran once and is closed |
| D4 | Fresh-data evaluation closed **without execution**: insufficient class support and AI-assisted labels |
| D5 | Fresh-data labels are AI-assisted (AI draft, teammate review, AI-assisted corrections) and are not independent ground truth |
| D6 | Human linguistic spelling review is **deferred** |
| D7 | One shared GitHub repository: https://github.com/ashrafulomi36-prog/Toxiscan *(the release repository at that time; the canonical repository is now https://github.com/0gguy/ToxiScan, see D27)* |
| D8 | **Explicit model selection** (A, B or C) by the user or application; no automatic router in the inference package |
| D9 | **GO rule** for all development: read-only discovery, then proposal, explicit GO, bounded change, tests and report |
| D10 | Model B weights are CC BY-NC-SA 4.0: non-commercial use only, with attribution and ShareAlike. No commercial use is claimed |
| D11 | Release scope: `toxiscan_inference/` (all three models A, B and C), `docs/`, `research/` (selected source, sanitised notebooks, aggregate results, selected reports), `ai_context/`, agent files and tracking documents (2026-12-18) |
| D12 | Publish all three frozen models. Model B (R9c) is redistributed for non-commercial academic purposes under CC BY-NC-SA 4.0, with attribution and a changes notice in `toxiscan_inference/LICENSE_NOTICES.md` (2026-12-18) |
| D13 | Only the Model B weights file is stored with Git LFS; every other file is a normal Git object (2026-12-18) |
| D14 | The repository stays **public** (instructor requirement) and the release goes to `main`. No new repository-wide licence is authorised at this time (2026-12-18) |
| D15 | Release published to `main` (2026-12-18) and verified from a fresh clone of the public repository; see `PROGRESS.md` for the evidence and its limits (Python 3.13.1 / Windows 10 / CPU only) |
| D16 | Attribution correction (2026-12-18): the automatically generated AI co-author trailers were removed from the six release commit messages by a one-time, owner-authorised rewrite of `main` (messages only; file trees, authors, dates, models and LFS objects unchanged). Future commits in this project carry no automatic AI co-author trailer. AI assistance is acknowledged in the `README.md` section "AI Assistance", and the research-method disclosures (AI-assisted annotation) are unchanged |
| D17 | Application database: **Supabase PostgreSQL**, configured only through the `DATABASE_URL` environment variable. SQLite is a local-development fallback only (2026-12-24) |
| D18 | Normal users sign in with **Google** (OAuth). Local sign-up and local passwords are closed (2026-12-24) |
| D19 | Administrator access needs **both** a Django staff/admin identity (separate from Google) **and** a server-side access code read from the environment variable `TOXISCAN_ADMIN_CODE`, which is never committed, logged or shown (2026-12-24) |
| D20 | Submitted text **may be stored** in the database, under the user's account, together with the result, model version, language, time and owner. Prediction history is available only to the authenticated owner (2026-12-24). This resolves the earlier approval requirement for storing raw comments and introducing a database and authentication |
| D21 | Batch CSV upload, validation, batch inference and a downloadable results file are required (2026-12-24) |
| D22 | Fresh-data results may be reported **only** if a valid evaluation on reviewed data is genuinely performed. None has been, so none is reported (2026-12-24) |
| D23 | The application has at least three Django apps: `accounts`, `analyzer`, `insights` (2026-12-24) |
| D24 | A README is required; presentation slides are not currently required (2026-12-24) |
| D25 | **Guest access policy** (2026-12-24). (a) A visitor who is not signed in may analyse **single texts** with Model A, B or C and sees the real result; **nothing is persisted** for a guest (no `Prediction`, `PredictionCategory`, `BatchJob` or user record; the storage functions also refuse a guest). (b) A signed-in user's successful analyses are saved under their own account. (c) History, saved details, batch analysis, batch downloads and the profile are available **only to the signed-in owner**; another user's records return 404. (d) **Batch processing requires sign-in.** (e) Guests cannot reach `/staff/` or `/admin/`. Data Story, Model Card and About stay public. This refines D18 (Google for normal users) and D20 (history for the authenticated owner) |
| D26 | **Tests never use the real database** (2026-12-24). `manage.py test` runs on local SQLite even when `DATABASE_URL` is set; the explicit opt-in is `TOXISCAN_TEST_USE_DATABASE_URL=1`, for a throw-away PostgreSQL database only. Reason: in PowerShell `$env:NAME = ""` deletes the variable, so `.env` supplied the Supabase URL and a test run could create a test database there |
| D27 | **Canonical repository** (2026-12-24, owner instruction): https://github.com/0gguy/ToxiScan. https://github.com/ashrafulomi36-prog/Toxiscan is the earlier release repository (D7, D11–D16) and holds the Model B LFS object, which was not available on the canonical repository when last checked. Redistribution of Model B weights to any further location needs the owner's explicit authorisation (D10, D12) |
| D28 | **Current authentication and administrator implementation** (2026-12-24; implements D18 and D19). Normal users: Google only (django-allauth), verified e-mail required, local sign-up closed, Google can never create or enter a staff account. Administrators: an active staff account **and** the *Administrator* profile role **and** the server-side access code (`TOXISCAN_ADMIN_CODE`), enforced by middleware on `/admin/` and `/staff/`; constant-time code comparison; 30-minute verified window; lock-out after five failures in 15 minutes; attempts audited without passwords or codes. Administrators can read stored prediction text and account details through the admin site; Prediction, BatchJob and ModelVersion are read-only there, and deletion permissions are Django's defaults (not restricted) |

## Proposed (awaiting approval)
| # | Proposal |
|---|---|
| P1 | Suggested application stack: Django with server-rendered templates; no React, FastAPI, Redis, Docker or Celery unless needed |

*(Teammate: record application decisions below, marked Approved or Proposed.)*
