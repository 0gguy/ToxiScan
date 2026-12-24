# Manual setup: what only you can do

**This is the authoritative setup guide for the web application.** For what the application does and the test commands, see [README_WEB.md](README_WEB.md);
before any real deployment, see [DEPLOYMENT_CHECKLIST.md](DEPLOYMENT_CHECKLIST.md).

The application is built and tested without any of the steps below. Until you do them, everything runs locally with a SQLite file and **guests can analyse text**, but
**Google sign-in cannot work (so no history or batches) until step 2 is done, and the staff area stays closed until step 3 is done** (step 3 is already complete on the owner's local machine; step 1 was confirmed earlier, owner-reported). Never paste a secret into a chat, an issue, a commit or a screenshot.

All settings go in `toxiscan_web/.env` (copy `.env.example`; `.env` is git-ignored). Only variable **names** are listed here. Commands are for Windows PowerShell and are run from the `toxiscan_web` folder
inside the repository, with the repository's own virtual environment (`..\.venv`).

## 0. Run it locally first (no accounts needed to see the pages)

```powershell
cd toxiscan_web
Copy-Item .env.example .env            # TOXISCAN_DEBUG=1 is already set for local use
..\.venv\Scripts\python.exe manage.py migrate
..\.venv\Scripts\python.exe manage.py runserver --noreload
```
`--noreload` matters: the auto-reloader would load Model B twice (about 1.3 GB each). The home page, Data Story, Model Card and **single-text analysis are open to guests** (nothing a guest analyses is saved).
History and batch analysis need a signed-in user (step 2). Model B's weights must be present locally (`git lfs pull`); when last checked, the Git LFS object was **not available** on the canonical
repository `https://github.com/0gguy/ToxiScan` (not re-checked since). Without it, set `TOXISCAN_MODELS=A,C`.

## 1. Supabase database (variable `DATABASE_URL`)

1. Create a project at https://supabase.com (choose a region near you; **save the database password** somewhere safe).
2. Open **Project Settings, Database, Connection string** and copy the **URI** (the *Session pooler* string, port 5432, is the safest choice for a
   Django server; the *Transaction pooler*, port 6543, also works because the settings switch off the features PgBouncer cannot do).
3. Replace `[YOUR-PASSWORD]` in it. If the password contains `@ : / ? # %`, percent-encode those characters (for example `@` becomes `%40`).
4. Put it in `.env` as `DATABASE_URL=postgresql://...`. `TOXISCAN_DB_SSLMODE` defaults to `require`, which Supabase needs.
5. Create the tables: `..\.venv\Scripts\python.exe manage.py migrate`. Run it once on purpose and read the output.
6. **Status (owner-reported earlier in the project; not re-verified during the documentation phase):** a connection to the Supabase project succeeded, the migrations were applied and all 23 expected tables were present. A temporary test database left by an early test run was cleaned up, and a later query found no matching test databases.
   A first **production** migration still needs its own validation (see the deployment checklist).

**Tests never use this database.** `manage.py test` runs on a temporary local SQLite database even when `DATABASE_URL` is set, so a test run cannot create or alter anything on Supabase.
Only `TOXISCAN_TEST_USE_DATABASE_URL=1` changes that, and it must be used only against a throw-away PostgreSQL database.

> **PowerShell caveat:** `$env:NAME = ""` does not set an empty value; it **deletes** the variable. Settings then fall back to `.env`, so blanking `DATABASE_URL` this way does **not** keep Django off Supabase.
> Use `Remove-Item Env:NAME` to clear a variable. (The SQLite default for tests exists precisely because of this.)

## 2. Google sign-in (variables `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET`)

Normal users sign in only with Google. Without these two values the sign-in page says "Google sign-in is not set up" and `/auth/google/*` answers 404.

1. In https://console.cloud.google.com create (or choose) a project.
2. **APIs & Services, OAuth consent screen** (Google may call this "Google Auth Platform"): audience (user type) **External**; app name `ToxiScan`; your e-mail as support and developer contact.
   Leave the publishing status on **Testing** for the course demo. While in Testing, **only accounts listed under Test users can sign in**, so add every person (including you) who must sign in.
   The scopes used are only `openid`, `email` and `profile`; they need no Google review.
   **Testing-mode limits (as understood from Google's documentation; not verified here):** only listed test users can sign in, and the number of test users is limited. Google expires refresh tokens issued to a Testing app after about 7 days,
   but not when the app requests only name, e-mail and profile scopes. ToxiScan requests only those and does not ask for offline access, so it should not be affected; if people are unexpectedly asked to sign in again, check this first.
   Moving to *In production* is a separate decision for the owner and may need Google verification; it is not required for the demo.
3. **Credentials, Create credentials, OAuth client ID**, application type **Web application**. Add these **Authorised redirect URIs** (exactly, including the trailing slash):
   - `http://localhost:8000/auth/google/login/callback/`
   - `http://127.0.0.1:8000/auth/google/login/callback/`

   `localhost` and `127.0.0.1` are different hosts to Google and to your browser's cookies: register both, and browse with the one you registered. The callback route is built into django-allauth; it is `/auth/google/login/callback/`.
   No "Authorised JavaScript origins" are needed (the flow runs on the server).
4. Copy the client ID and client secret into `.env` as `GOOGLE_OAUTH_CLIENT_ID=` and `GOOGLE_OAUTH_CLIENT_SECRET=`. **Restart Django** (the credentials are read at start-up); the sign-in page then shows **Continue with Google**.
5. **Running over plain HTTP locally:** keep `TOXISCAN_DEBUG=1`. With debug off, session and CSRF cookies are marked Secure and a browser will not send them over `http://`, so sign-in would seem to succeed but not stay signed in.
   (If you must run with debug off over HTTP, set `TOXISCAN_SECURE_COOKIES=0` for that test only.) Also set a fixed `TOXISCAN_SECRET_KEY`, or every restart signs everyone out.
6. **For a deployed site:** Google requires HTTPS for a non-localhost redirect URI. Register `https://YOUR-DOMAIN/auth/google/login/callback/` as well, and see the deployment checklist.
7. **Status:** the sign-in page and the "Continue with Google" button work. A **complete** Google sign-in (consent, callback, account and profile creation, saved history) has **not** been verified yet; seeing the page and button is not proof of the whole flow.

## 3. Administrator account and access code

An administrator needs **three** things: an active Django *staff* account, the *Administrator* profile role, and the server-side access code. Google users can never become administrators.

**Status:** local administrator setup is complete and was verified earlier in the project (a strong access code is stored in the local `.env`, a superuser exists, the administrator sign-in and access-code gate were tested, and `/staff/` and `/admin/` work locally). The steps below are kept for repeating it and for **production**, where administrator provisioning and the production secret remain open.

1. Create the account: `..\.venv\Scripts\python.exe manage.py createsuperuser` (choose a username, an e-mail address that is **not** used for Google sign-in, and a strong password; the password prompt does not echo).
   It gets the *Administrator* role automatically. (A staff user created another way keeps the *User* role until you change it in the admin site under Profiles.)
   This writes to the database named by `DATABASE_URL`: Supabase if it is set. `createsuperuser` makes a superuser, who may use every page of the admin site. A staff account that is not a superuser reaches the staff area only after the code, and sees nothing in the admin site until you grant it permissions there.
2. Choose the access code yourself and set `TOXISCAN_ADMIN_CODE` in `.env` on the server, then restart. It is never shown, logged or stored; if it is empty the staff area stays closed.
   Do not reuse a password. Share it with other administrators out of band.
3. Sign in at `/accounts/admin-login/`, enter the code, and you reach `/staff/` and `/admin/`. The code stays valid for `TOXISCAN_ADMIN_SESSION_MINUTES` (30 by default, measured from entry).
   Five wrong passwords or codes lock further attempts for 15 minutes (`TOXISCAN_ADMIN_MAX_FAILURES`, `TOXISCAN_ADMIN_LOCK_MINUTES`), per user name and per network address.
4. Verify without exposing anything: sign in, enter the code, confirm `/staff/` opens; a wrong code should be refused and appear under "Administrator sign-in attempts"; a normal signed-in user must get a 403 on `/staff/`.
   Do not screenshot or paste the code page.
5. **Administrators can read stored prediction text and account details** through the admin site. Superusers can also delete records (Django default). See README_WEB.md for the exact permissions.

## 4. Before putting it on a real server (not required for the course demo)

The full list is in [DEPLOYMENT_CHECKLIST.md](DEPLOYMENT_CHECKLIST.md). The settings variables in short:

| Variable | Why |
|---|---|
| `TOXISCAN_DEBUG=0` | Never run with debug on a public server. |
| `TOXISCAN_SECRET_KEY` | **Required** when debug is off. Make one with `python -c "from django.core.management.utils import get_random_secret_key as g; print(g())"` and keep it private. |
| `TOXISCAN_ALLOWED_HOSTS`, `TOXISCAN_CSRF_TRUSTED_ORIGINS` | Your domain, and `https://your-domain`. |
| `TOXISCAN_SECURE_COOKIES`, `TOXISCAN_SSL_REDIRECT`, `TOXISCAN_HSTS_SECONDS`, `TOXISCAN_BEHIND_HTTPS_PROXY` | Turn on once HTTPS works end to end (see `.env.example`). |
| `python manage.py collectstatic` | Collects static files into `staticfiles/` (git-ignored); WhiteNoise serves them when debug is off. |

Hosting itself (which service, which web server) is **not decided or tested**. Model B needs about 1.3 GB of memory per server process; do not run many worker processes.

## 5. Things that are decided by the research, not by setup

* Model B's weights are licensed CC BY-NC-SA 4.0 (non-commercial). Keep that in mind for any public deployment, and do not redistribute them without the owner's explicit approval.
* No fresh-data evaluation exists, so none is shown anywhere in the application. If you later run a valid one, add it to the Model Card yourself, with its evidence.
