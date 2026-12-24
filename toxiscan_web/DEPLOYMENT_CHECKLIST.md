# Production deployment checklist

**Status: deployment is NOT ready and NOT decided.** This is a checklist of what must be decided and verified, built from the code as it is today. It is not a deployment guide:
no hosting provider, server, container or architecture has been chosen, tested or assumed. Anything marked **OPEN** is an unresolved decision or an unverified fact.
For local setup see [MANUAL_SETUP.md](MANUAL_SETUP.md); for what the application does see [README_WEB.md](README_WEB.md).

Legend: **DONE** = implemented in the code and covered by local tests · **OPEN** = needs a decision or action from the owner · **UNVERIFIED** = could not be checked here.

## 0. Blockers and constraints that apply to every option

| # | Item | State |
|---|---|---|
| B1 | **Model B weights.** They are a Git LFS object. When last checked, it was **not available** from the canonical repository `https://github.com/0gguy/ToxiScan` (404); not re-checked since. Without it Model B cannot load. | **OPEN** |
| B2 | **Model B licence: CC BY-NC-SA 4.0** (derived from `csebuetnlp/banglabert`): non-commercial use only, attribution required, ShareAlike. Do not assume that commercial hosting or a public service is permitted. Do not redistribute the weights, or copy them to a server you do not control, without the owner's explicit authorisation. | **OPEN** (owner / instructor decision) |
| B3 | **No repository licence has been chosen** (decision D14). | **OPEN** |
| B4 | **Hosting provider, server type and region.** Not chosen. | **OPEN** |
| B5 | **Google sign-in.** The login page and "Continue with Google" button work, but a **complete** sign-in and callback has not been verified. | **OPEN / UNVERIFIED** |
| B6 | **Supabase.** A connection and the migrations were confirmed earlier in the project (owner-reported; not re-verified in the documentation phase), and temporary test databases were cleaned up. The first **production** migration needs its own validation. | **Verified earlier for development (owner-reported); production OPEN** |
| B7 | The web application is **not yet committed** to the repository. | **OPEN** |
| B8 | **Local** administrator setup is complete and was tested earlier (superuser, access-code gate, `/staff/` and `/admin/` working locally). **Production** administrator provisioning and secure production secret configuration (including `TOXISCAN_ADMIN_CODE`) are not done. | **Local DONE (verified earlier); production OPEN** |
| B9 | Research prototype: the models over-flag external data heavily and results are advisory only (see the Model Card). Decide whether a public audience is appropriate at all. | **OPEN** |

## 1. Hosting provider and server selection
* Choose the host and confirm it can run a long-lived Python process with **enough memory for Model B** (about 1.3 GB per process, plus the application and Models A and C). **OPEN**
* Confirm the provider's terms allow a non-commercial academic research service and confirm who may use it (see B2). **OPEN**
* Confirm HTTPS termination (needed for Google and for secure cookies). **OPEN**

## 2. Python runtime and dependencies
* Python **3.13** (verified only with 3.13.1 on Windows 10, CPU). Other versions and operating systems are **UNVERIFIED**.
* Install `toxiscan_web/requirements.txt` (it includes the pinned inference requirements, including PyTorch for Model B). Do not upgrade pinned versions without owner approval. **DONE** (file exists), install on the target **OPEN**
* Without Model B's weights, set `TOXISCAN_MODELS=A,C`; Model B then shows as switched off.

## 3. WSGI server
* The WSGI entry point exists: `config.wsgi.application`. **No WSGI server is listed in `requirements.txt`**, and none has been chosen or tested. `runserver` is for development only. **OPEN**
* Note for the choice: Gunicorn does not run on Windows; pick a server compatible with the chosen host. Keep the number of worker **processes** low because each loads the models.

## 4. Environment variables and secrets
* Settings come from environment variables; a local `.env` is read only if present. On a server, prefer the host's secret store. Names are in `.env.example`; values are never committed. **DONE** (mechanism)
* Required for production: `TOXISCAN_SECRET_KEY`, `DATABASE_URL`, `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET`, `TOXISCAN_ADMIN_CODE`, `TOXISCAN_ALLOWED_HOSTS`, `TOXISCAN_CSRF_TRUSTED_ORIGINS`. **OPEN** (values)
* Never commit `.env`, `db.sqlite3`, credentials, keys, datasets or model weights not approved for publication. Rotate any secret that was ever pasted or exposed.

## 5. Fixed Django SECRET_KEY
* **Required when debug is off** (the application refuses to start without it). Generate with the command in MANUAL_SETUP.md section 4, store it as a secret, and do not change it casually: a new key signs every user out. **DONE** (enforced), value **OPEN**

## 6. DEBUG disabled
* `TOXISCAN_DEBUG=0` (also the default when the variable is absent). Never serve a public site with debug on. **DONE** (default), setting on the host **OPEN**

## 7. ALLOWED_HOSTS
* `TOXISCAN_ALLOWED_HOSTS` (comma separated) must list the real domain(s). The default is `localhost,127.0.0.1`. **OPEN**

## 8. HTTPS and secure cookies
* Serve only over HTTPS. Session and CSRF cookies are **Secure by default when debug is off** (`TOXISCAN_SECURE_COOKIES` overrides). `HttpOnly` and `SameSite=Lax` are set. **DONE**
* `TOXISCAN_SSL_REDIRECT=1` once HTTPS works end to end. **OPEN**
* Cookies marked Secure are not sent over plain HTTP, so a production configuration cannot be tested over `http://`.

## 9. CSRF trusted origins
* `TOXISCAN_CSRF_TRUSTED_ORIGINS` must include `https://your-domain`. CSRF protection is on for all forms, including the administrator forms. **DONE**, values **OPEN**

## 10. HSTS and security headers
* Already set: `X-Content-Type-Options: nosniff`, `Referrer-Policy: same-origin`, `X-Frame-Options: DENY`.
* HSTS is **off by default** (`TOXISCAN_HSTS_SECONDS=0`). Enable it (for example a year, `31536000`) only after HTTPS works for every use of the domain, because browsers will remember it. `includeSubDomains` and preload are not configured and are a deliberate owner choice.
* The last `manage.py check --deploy` run on a production-like configuration reported only the two HSTS warnings (W005 and W021). Re-run it against the real configuration. **OPEN**

## 11. Static files
* Run `python manage.py collectstatic` on deployment (output `staticfiles/`, git-ignored). When debug is off, WhiteNoise serves them from the application. A dry run listed 135 files and wrote nothing. **DONE** (mechanism), on the host **OPEN**

## 12. Supabase database connectivity and migrations
* Set `DATABASE_URL` (Supabase URI). `sslmode=require` is the default. Port **6543** (transaction pooler) switches off server-side cursors and prepared statements automatically; port 5432 (session pooler or direct) works too. **DONE** (code), connection from the host **OPEN**
* Run `python manage.py migrate` once on purpose and read the output. Development use of Supabase and its migrations was confirmed earlier (owner-reported, not re-verified in the documentation phase); **a first production migration still needs validation**. The automated tests use SQLite and do not exercise PostgreSQL. **Production OPEN**
* Check that the host can reach the Supabase endpoint (IPv4/IPv6 and pooler availability depend on the plan). **OPEN**
* Never run the test suite against the production database; tests use SQLite unless `TOXISCAN_TEST_USE_DATABASE_URL=1` is set deliberately.

## 13. Google OAuth production callback
* Add `https://YOUR-DOMAIN/auth/google/login/callback/` to the OAuth client's authorised redirect URIs (HTTPS is required for non-localhost URIs). Keep the audience and publishing status a deliberate decision: *Testing* limits sign-in to listed test users; *In production* may require Google verification. **OPEN**
* **Complete external verification of Google sign-in is still required** before relying on it. The login page and button work, but that is not proof of the full flow: sign in with a real test user, confirm the callback succeeds, the account and profile are created, results are saved, and history is private. **OPEN**
* Restart the application after changing credentials.

## 14. Trusted proxy configuration
* `TOXISCAN_BEHIND_HTTPS_PROXY=1` makes Django trust `X-Forwarded-Proto` (so it knows a request was HTTPS). Set it **only** if a trusted proxy sets that header and clients cannot reach the application directly. **OPEN**
* The administrator lock-out uses the direct peer address (`REMOTE_ADDR`) and deliberately does **not** trust `X-Forwarded-For`. Behind a proxy, every visitor would then share one address, so the per-address lock-out would count all visitors together (the per-user-name lock-out still works). A trusted-client-address setting does not exist yet. **OPEN** (decide before deploying behind a proxy)

## 15. Administrator account and access code
* **Local:** done and tested earlier (superuser created, access code stored in the local `.env`, gate and `/staff/` and `/admin/` verified). **Production:** create the production administrator with `python manage.py createsuperuser` (not with an e-mail used for Google) and set a **new** `TOXISCAN_ADMIN_CODE` in the host's secret store; do not reuse the local value. If it is empty the staff area stays closed. **OPEN**
* Administrators can read stored prediction text and account details, and superusers can delete records (Django defaults). Decide who receives administrator access and whether deletion should be restricted. **OPEN**
* Failed-attempt records accumulate in `AdminGateAttempt` and are not deleted automatically. **OPEN**

## 16. Model A, B and C availability
* Models A and C ship in the repository (normal Git objects). Model B needs its LFS weights (see B1/B2). Verify on the host with the package checks (`python -I toxiscan_inference/tests/verify_package.py`, add `--models A C` without Model B) and by analysing one invented sentence per model. **OPEN**
* The first analysis with each model loads it, so the first request is slow. A server restart reloads them.

## 17. Model B memory
* About 1.3 GB per process for Model B alone. Each WSGI worker process loads its own copy, so memory grows with the worker count. Choose a plan and worker count accordingly, and use `--noreload` style behaviour (no auto-reloader). **OPEN**
* If memory is too small, run with `TOXISCAN_MODELS=A,C`.

## 18. Logging, backups and monitoring
* Application logs go to standard output (`toxiscan_web` and `toxiscan_handover` loggers at INFO). They contain model, status, text length and timing, **never submitted text or the access code**. **DONE**
* Collecting and retaining logs, alerting and uptime monitoring are not configured. **OPEN**
* **Backups:** the database holds stored user text. Decide the backup, retention and deletion policy (including a user's right to have records removed) and confirm what the Supabase plan provides. **OPEN / UNVERIFIED**
* Privacy: signed-in users' text is stored and visible to administrators; the Model Card says so. Check that this matches what users are told and any institutional rules. **OPEN**

## 19. Error handling
* Custom `403`, `404` and `500` pages exist and show no stack traces or settings. Unexpected errors during analysis show a neutral "could not be analysed" result and are logged without the text. **DONE**
* With debug off, Django does not e-mail errors unless configured; no error-reporting service is configured. **OPEN**

## 20. Final deployment verification (run on the real host, after everything above)
1. `python manage.py check --deploy` with the production environment: only warnings you have consciously accepted remain.
2. `python manage.py migrate` completes; the expected tables exist.
3. Guest: open `/`, analyse one invented sentence with each available model, confirm the result appears and **no** rows are created (compare database counts before and after).
4. Sign in with Google as a listed test user: analyse a text, see it in `/history/`, open its detail page, download a small batch result, and confirm a second user cannot open the first user's records (expect 404).
5. As a guest and as a normal user, confirm `/staff/` and `/admin/` are refused; sign in as administrator with password and code and confirm access; confirm a wrong code is refused and recorded.
6. Confirm cookies are Secure, HTTP redirects to HTTPS (if enabled), and the response headers listed in section 10 are present.
7. Confirm static files and charts load, and no secret appears in logs, page source or the repository (`git status` shows no `.env`).
8. Confirm the Model Card, licence notice and "advisory only" disclaimer are visible.

**Not done and not claimed:** this checklist has not been executed. Nothing here means the application is deployed, deployable on a particular host, or permitted for public or commercial use.
