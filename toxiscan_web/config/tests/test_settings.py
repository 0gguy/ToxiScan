"""Configuration: database URL, secrets, production safety, and that the example env file holds names only."""
import os
import re
import subprocess
import sys
from pathlib import Path

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from django.test import SimpleTestCase

from config import settings as cfg

BASE = Path(settings.BASE_DIR)


def run_settings(env_extra, code="from django.conf import settings; print(settings.SECRET_KEY != '', settings.SESSION_COOKIE_SECURE, settings.CSRF_COOKIE_SECURE, 'whitenoise' in ''.join(settings.MIDDLEWARE).lower())", args=()):
    """Load the settings in a fresh interpreter with a clean environment (no .env values leak in)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TOXISCAN_", "DATABASE_URL", "GOOGLE_"))}
    # Settings read a local .env with setdefault, so a variable that is merely absent could be filled from the developer's
    # .env. An empty value counts as "set" and wins, which keeps these checks independent of whatever .env holds.
    env.update({"DATABASE_URL": "", "GOOGLE_OAUTH_CLIENT_ID": "", "GOOGLE_OAUTH_CLIENT_SECRET": "", "TOXISCAN_ADMIN_CODE": ""})
    env.update({"DJANGO_SETTINGS_MODULE": "config.settings", "PYTHONDONTWRITEBYTECODE": "1", **env_extra})
    # args=("test",) makes the child look like `manage.py test` (settings read sys.argv[1]).
    return subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, r'{BASE}'); {code}", *args], capture_output=True, text=True, env=env, cwd=str(BASE.parent))


class DatabaseUrlTests(SimpleTestCase):
    def test_a_supabase_pooler_url_is_parsed_without_changing_the_password(self):
        db = cfg._database_from_url("postgresql://postgres.abcd:p%40ss%3Aw0rd@aws-0-eu.pooler.supabase.com:6543/postgres")
        self.assertEqual((db["ENGINE"], db["HOST"], db["PORT"], db["NAME"], db["USER"]),
                         ("django.db.backends.postgresql", "aws-0-eu.pooler.supabase.com", "6543", "postgres", "postgres.abcd"))
        self.assertEqual(db["PASSWORD"], "p@ss:w0rd")                          # percent-encoding is decoded
        self.assertEqual(db["OPTIONS"]["sslmode"], "require")
        self.assertTrue(db["DISABLE_SERVER_SIDE_CURSORS"])                      # needed behind the transaction pooler
        self.assertIsNone(db["OPTIONS"]["prepare_threshold"])

    def test_a_direct_connection_keeps_default_cursor_behaviour(self):
        db = cfg._database_from_url("postgres://u:pw@db.example.test:5432/app?sslmode=verify-full")
        self.assertEqual((db["PORT"], db["NAME"], db["OPTIONS"]["sslmode"]), ("5432", "app", "verify-full"))
        self.assertNotIn("DISABLE_SERVER_SIDE_CURSORS", db)

    def test_bad_urls_are_refused_with_a_message_that_does_not_echo_the_password(self):
        for bad in ("mysql://u:secretpw@h/db", "not a url", "postgresql:///nohost"):
            with self.subTest(bad), self.assertRaises(ImproperlyConfigured) as caught:
                cfg._database_from_url(bad)
            self.assertNotIn("secretpw", str(caught.exception))

    def test_without_a_database_url_local_sqlite_is_used(self):
        out = run_settings({"TOXISCAN_DEBUG": "1"}, "from django.conf import settings; print(settings.DATABASES['default']['ENGINE'])")
        self.assertIn("sqlite3", out.stdout, out.stderr)

    def test_tests_use_sqlite_even_when_a_database_url_is_set(self):
        url = "postgresql://u:pw@h.example.test:5432/db"
        code = "from django.conf import settings; print(settings.DATABASES['default']['ENGINE'])"
        out = run_settings({"TOXISCAN_DEBUG": "1", "DATABASE_URL": url}, code, args=("test",))
        self.assertIn("sqlite3", out.stdout, out.stderr)
        self.assertNotIn("pw", out.stdout + out.stderr)

    def test_the_explicit_opt_in_lets_tests_use_the_database_url(self):
        url = "postgresql://u:pw@h.example.test:5432/db"
        code = "from django.conf import settings; print(settings.DATABASES['default']['ENGINE'])"
        out = run_settings({"TOXISCAN_DEBUG": "1", "DATABASE_URL": url, "TOXISCAN_TEST_USE_DATABASE_URL": "1"}, code, args=("test",))
        self.assertIn("postgresql", out.stdout, out.stderr)

    def test_with_a_database_url_postgresql_is_used(self):
        out = run_settings({"TOXISCAN_DEBUG": "1", "DATABASE_URL": "postgresql://u:pw@h.example.test:5432/db"},
                           "from django.conf import settings; d = settings.DATABASES['default']; print(d['ENGINE'], d['HOST'])")
        self.assertIn("django.db.backends.postgresql h.example.test", out.stdout, out.stderr)

    def test_the_postgresql_driver_is_installed(self):
        import psycopg                                                          # noqa: F401  (Supabase connections need it)


class SecretsAndSafetyTests(SimpleTestCase):
    def test_production_needs_a_secret_key(self):
        out = run_settings({"TOXISCAN_DEBUG": "0"})
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("TOXISCAN_SECRET_KEY must be set", out.stderr)

    def test_production_with_a_key_gets_secure_cookies_and_static_serving(self):
        out = run_settings({"TOXISCAN_DEBUG": "0", "TOXISCAN_SECRET_KEY": "x" * 50})
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.split(), ["True", "True", "True", "True"])

    def test_development_cookies_work_over_http(self):
        out = run_settings({"TOXISCAN_DEBUG": "1"})
        self.assertEqual(out.stdout.split()[:3], ["True", "False", "False"], out.stderr)

    def test_the_admin_code_is_read_from_the_environment_only(self):
        out = run_settings({"TOXISCAN_DEBUG": "1", "TOXISCAN_ADMIN_CODE": "env-supplied-test-value"}, "from django.conf import settings; print(settings.TOXISCAN_ADMIN_CODE)")
        self.assertEqual(out.stdout.strip(), "env-supplied-test-value")
        out = run_settings({"TOXISCAN_DEBUG": "1"}, "from django.conf import settings; print(repr(settings.TOXISCAN_ADMIN_CODE))")
        self.assertEqual(out.stdout.strip(), "''")                              # not set means closed, never a default code

    def test_no_secret_is_hard_coded_in_the_application_source(self):
        pattern = re.compile(r"""((?:secret|password|passwd|api[_-]?key|token|admin[_-]?code)\w*)\s*[=:]\s*['"]([^'"\s]{8,})['"]""", re.I)
        offenders = []
        for path in BASE.rglob("*.py"):
            if any(part in {"tests", "migrations", ".venv", "staticfiles"} for part in path.parts):
                continue
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                m = pattern.search(line)
                if m and "environ" not in line and "get_random_secret_key" not in line and m.group(1).lower() != m.group(2).lower():   # PASSWORD = "password" is a label, not a secret
                    offenders.append(f"{path.relative_to(BASE)}:{n}")
        self.assertEqual(offenders, [])

    def test_the_example_env_file_has_names_only_for_every_secret(self):
        lines = (BASE / ".env.example").read_text(encoding="utf-8").splitlines()
        values = {}
        for line in lines:
            if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                values[k.strip()] = v.strip()
        for name in ("TOXISCAN_SECRET_KEY", "TOXISCAN_ADMIN_CODE", "DATABASE_URL", "GOOGLE_OAUTH_CLIENT_ID", "GOOGLE_OAUTH_CLIENT_SECRET"):
            self.assertIn(name, values)
            self.assertEqual(values[name], "", name)

    def test_the_real_env_file_is_git_ignored(self):
        gitignore = (BASE.parent / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn(".env", gitignore)
        self.assertIn("db.sqlite3", gitignore)
        self.assertIn("staticfiles/", gitignore)
