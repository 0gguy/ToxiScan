"""Django settings for the ToxiScan web application.

Configuration comes from environment variables, optionally read from a local ".env" file next to manage.py
(see .env.example for the variable NAMES; real values are never committed).

* Database: PostgreSQL (Supabase) when DATABASE_URL is set, otherwise a local SQLite file for development only.
* Sign-in: normal users sign in with Google (django-allauth). Administrators are separate Django staff accounts that also
  need a server-side access code (see the accounts app).
* The frozen inference package is unchanged and lives in ../toxiscan_inference.
"""
import os
import sys
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from django.core.exceptions import ImproperlyConfigured
from django.core.management.utils import get_random_secret_key

BASE_DIR = Path(__file__).resolve().parent.parent          # .../toxiscan_web


def _load_env_file(path: Path) -> None:
    """Tiny .env reader (KEY=VALUE lines). Real environment variables win over the file."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file(BASE_DIR / ".env")


def _flag(name: str, default: bool = False) -> bool:
    return os.environ.get(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except ValueError:
        raise ImproperlyConfigured(f"{name} must be a whole number")


def _list(name: str, default: str = "") -> list[str]:
    return [x.strip() for x in os.environ.get(name, default).split(",") if x.strip()]


# --------------------------------------------------------------------------- core
DEBUG = _flag("TOXISCAN_DEBUG", False)
_TESTING = len(sys.argv) > 1 and sys.argv[1] == "test"     # `manage.py test` needs no secrets
SECRET_KEY = os.environ.get("TOXISCAN_SECRET_KEY", "").strip()
if not SECRET_KEY:
    if not DEBUG and not _TESTING:
        # Sessions and CSRF depend on a stable key; a random one per start would sign everybody out and break multi-worker setups.
        raise ImproperlyConfigured("TOXISCAN_SECRET_KEY must be set when TOXISCAN_DEBUG is off")
    SECRET_KEY = get_random_secret_key()                  # development / tests only: new key at every start
ALLOWED_HOSTS = _list("TOXISCAN_ALLOWED_HOSTS", "localhost,127.0.0.1")
CSRF_TRUSTED_ORIGINS = _list("TOXISCAN_CSRF_TRUSTED_ORIGINS")

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "django.contrib.sites",                               # required by django-allauth
    "allauth",
    "allauth.account",
    "allauth.socialaccount",
    "allauth.socialaccount.providers.google",
    "accounts",
    "analyzer",
    "insights",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "allauth.account.middleware.AccountMiddleware",
    "accounts.middleware.GoogleSetupGuardMiddleware",     # clean 404 for Google sign-in URLs until credentials exist
    "accounts.middleware.AdminGateMiddleware",             # staff area needs staff identity AND the access code
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

if not DEBUG:                                             # runserver serves static files itself while debugging
    MIDDLEWARE.insert(1, "whitenoise.middleware.WhiteNoiseMiddleware")   # serves the collected static files in production

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {"context_processors": [
            "django.template.context_processors.request",
            "django.contrib.auth.context_processors.auth",
            "django.contrib.messages.context_processors.messages",
        ]},
    },
]

# --------------------------------------------------------------------------- database
def _database_from_url(url: str) -> dict:
    """postgresql://USER:PASSWORD@HOST:PORT/NAME  ->  Django settings dict. The URL (it holds the password) is never logged."""
    parsed = urlparse(url)
    if parsed.scheme not in {"postgres", "postgresql"} or not parsed.hostname:
        raise ImproperlyConfigured("DATABASE_URL must look like postgresql://USER:PASSWORD@HOST:PORT/DATABASE")
    query = {k: v[-1] for k, v in parse_qs(parsed.query).items()}
    port = parsed.port or 5432
    options = {"sslmode": query.get("sslmode") or os.environ.get("TOXISCAN_DB_SSLMODE", "require")}
    config = {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": unquote(parsed.path.lstrip("/")) or "postgres",
        "USER": unquote(parsed.username or ""),
        "PASSWORD": unquote(parsed.password or ""),
        "HOST": parsed.hostname,
        "PORT": str(port),
        "CONN_MAX_AGE": _int("TOXISCAN_DB_CONN_MAX_AGE", 0),
        "OPTIONS": options,
    }
    if port == 6543 or _flag("TOXISCAN_DB_POOLER"):       # Supabase transaction pooler (PgBouncer) does not support these
        config["DISABLE_SERVER_SIDE_CURSORS"] = True
        options["prepare_threshold"] = None
    return config


_DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
if _TESTING and not _flag("TOXISCAN_TEST_USE_DATABASE_URL"):
    # `manage.py test` creates and destroys a test database. It must never do that on the real (Supabase) database by accident,
    # so tests use local SQLite unless TOXISCAN_TEST_USE_DATABASE_URL=1 is set deliberately (e.g. against a throw-away database).
    _DATABASE_URL = ""
if _DATABASE_URL:
    DATABASES = {"default": _database_from_url(_DATABASE_URL)}
else:                                                      # local development fallback only (db.sqlite3 is git-ignored)
    DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": BASE_DIR / "db.sqlite3"}}
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# --------------------------------------------------------------------------- authentication
SITE_ID = 1
AUTHENTICATION_BACKENDS = [
    "django.contrib.auth.backends.ModelBackend",          # staff (administrator) password sign-in
    "allauth.account.auth_backends.AuthenticationBackend",
]
LOGIN_URL = "accounts:login"
LOGIN_REDIRECT_URL = "analyzer:analyze"
LOGOUT_REDIRECT_URL = "analyzer:home"

# Normal users: Google only. Local sign-up and local passwords through allauth are switched off.
SOCIALACCOUNT_ONLY = True
ACCOUNT_EMAIL_VERIFICATION = "none"                        # required by SOCIALACCOUNT_ONLY; Google supplies verified emails
ACCOUNT_ADAPTER = "accounts.adapters.AccountAdapter"
SOCIALACCOUNT_ADAPTER = "accounts.adapters.SocialAdapter"
SOCIALACCOUNT_AUTO_SIGNUP = True
SOCIALACCOUNT_LOGIN_ON_GET = False                         # starting a Google sign-in needs a POST (CSRF-protected)

GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_OAUTH_CLIENT_ID", "").strip()
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET", "").strip()
GOOGLE_CONFIGURED = bool(GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET)
SOCIALACCOUNT_PROVIDERS = {
    "google": {
        "SCOPE": ["profile", "email"],
        "AUTH_PARAMS": {"access_type": "online"},
        "VERIFIED_EMAIL": True,
        **({"APP": {"client_id": GOOGLE_CLIENT_ID, "secret": GOOGLE_CLIENT_SECRET, "key": ""}} if GOOGLE_CONFIGURED else {}),
    }
}

# Administrator gate (see accounts/services.py). The code itself is read from the server environment only.
TOXISCAN_ADMIN_CODE = os.environ.get("TOXISCAN_ADMIN_CODE", "")
TOXISCAN_ADMIN_SESSION_MINUTES = _int("TOXISCAN_ADMIN_SESSION_MINUTES", 30)
TOXISCAN_ADMIN_MAX_FAILURES = _int("TOXISCAN_ADMIN_MAX_FAILURES", 5)
TOXISCAN_ADMIN_LOCK_MINUTES = _int("TOXISCAN_ADMIN_LOCK_MINUTES", 15)
TOXISCAN_GATED_PREFIXES = ("/admin/", "/staff/")

# --------------------------------------------------------------------------- sessions / transport security
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Lax"
SESSION_COOKIE_AGE = _int("TOXISCAN_SESSION_HOURS", 8) * 3600
CSRF_COOKIE_SAMESITE = "Lax"
_SECURE_COOKIES = _flag("TOXISCAN_SECURE_COOKIES", not DEBUG)
SESSION_COOKIE_SECURE = _SECURE_COOKIES
CSRF_COOKIE_SECURE = _SECURE_COOKIES
if _flag("TOXISCAN_BEHIND_HTTPS_PROXY"):
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
SECURE_SSL_REDIRECT = _flag("TOXISCAN_SSL_REDIRECT", False)
SECURE_HSTS_SECONDS = _int("TOXISCAN_HSTS_SECONDS", 0)     # enable only once HTTPS works end to end
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "same-origin"
X_FRAME_OPTIONS = "DENY"

# Request limits: ordinary form posts stay small (the inference limit is 2,000 characters); CSV uploads are limited separately.
DATA_UPLOAD_MAX_MEMORY_SIZE = 64 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 2 * 1024 * 1024

# --------------------------------------------------------------------------- internationalisation / static files
LANGUAGE_CODE = "en"
TIME_ZONE = "UTC"
USE_I18N = False
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"                     # `manage.py collectstatic` target (git-ignored)
STATICFILES_DIRS = [BASE_DIR / "static"]
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "whitenoise.storage.CompressedStaticFilesStorage"},
}
WHITENOISE_USE_FINDERS = DEBUG

# --------------------------------------------------------------------------- ToxiScan
# The existing, unmodified inference package lives next to this folder.
TOXISCAN_INFERENCE_DIR = Path(os.environ.get("TOXISCAN_INFERENCE_DIR", "").strip() or BASE_DIR.parent / "toxiscan_inference")

TOXISCAN_MODELS = tuple(m.strip().upper() for m in os.environ.get("TOXISCAN_MODELS", "A,B,C").split(",") if m.strip())
if not TOXISCAN_MODELS or not set(TOXISCAN_MODELS) <= {"A", "B", "C"}:
    raise ImproperlyConfigured("TOXISCAN_MODELS must be a comma-separated subset of A,B,C")

TOXISCAN_MAX_CHARS = 2000           # the runtimes refuse longer text (status 'too_long'); text is never truncated

# Batch CSV limits (the file is read fully into memory, so keep them modest).
TOXISCAN_BATCH_MAX_BYTES = _int("TOXISCAN_BATCH_MAX_BYTES", 1024 * 1024)
TOXISCAN_BATCH_MAX_ROWS = _int("TOXISCAN_BATCH_MAX_ROWS", 500)
TOXISCAN_BATCH_CHUNK = 32           # texts per call into the inference adapter
TOXISCAN_HISTORY_PAGE_SIZE = 20

# Research results shown on the Data Story and Model Card pages (read-only files shipped in this repository).
TOXISCAN_RESEARCH_DIR = Path(os.environ.get("TOXISCAN_RESEARCH_DIR", "").strip() or BASE_DIR.parent / "research" / "results")
TOXISCAN_METRICS_FILE = Path(os.environ.get("TOXISCAN_METRICS_FILE", "").strip() or BASE_DIR.parent / "ai_context" / "research_metrics.json")

# --------------------------------------------------------------------------- logging
# Raw user text and the administrator code are never logged anywhere in this application.
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"plain": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "plain"}},
    "loggers": {
        "toxiscan_web": {"handlers": ["console"], "level": "INFO", "propagate": False},
        "toxiscan_handover": {"handlers": ["console"], "level": "INFO", "propagate": False},
    },
}
