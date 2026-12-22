"""Django settings for the ToxiScan web application (local research demo).

Configuration comes from environment variables, optionally read from a local ".env" file next to manage.py.
There is deliberately no database: the application stores nothing.
"""
import os
from pathlib import Path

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


# --------------------------------------------------------------------------- core
DEBUG = _flag("TOXISCAN_DEBUG", False)
SECRET_KEY = os.environ.get("TOXISCAN_SECRET_KEY", "").strip() or get_random_secret_key()
ALLOWED_HOSTS = [h.strip() for h in os.environ.get("TOXISCAN_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",") if h.strip()]

INSTALLED_APPS = [
    "django.contrib.staticfiles",
    "analyzer",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {"context_processors": ["django.template.context_processors.request"]},
    },
]

DATABASES = {}                      # no database: nothing is stored (see docs: history is browser-side only)

LANGUAGE_CODE = "en"
TIME_ZONE = "UTC"
USE_I18N = False
USE_TZ = True

STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "static"]

# Oversized request bodies are refused by Django before any view runs (inference limit is 2,000 characters).
DATA_UPLOAD_MAX_MEMORY_SIZE = 64 * 1024
X_FRAME_OPTIONS = "DENY"
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "same-origin"

# --------------------------------------------------------------------------- ToxiScan
# The existing, unmodified inference package lives next to this folder.
TOXISCAN_INFERENCE_DIR = Path(os.environ.get("TOXISCAN_INFERENCE_DIR", "").strip() or BASE_DIR.parent / "toxiscan_inference")

TOXISCAN_MODELS = tuple(m.strip().upper() for m in os.environ.get("TOXISCAN_MODELS", "A,B,C").split(",") if m.strip())
if not TOXISCAN_MODELS or not set(TOXISCAN_MODELS) <= {"A", "B", "C"}:
    raise ImproperlyConfigured("TOXISCAN_MODELS must be a comma-separated subset of A,B,C")

TOXISCAN_MAX_CHARS = 2000           # the runtimes refuse longer text (status 'too_long'); text is never truncated

# --------------------------------------------------------------------------- logging
# Raw user text is never logged anywhere in this application.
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
