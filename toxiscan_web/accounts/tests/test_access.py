"""Who can reach what. All server-side checks; every credential below is a throw-away value that exists only in these tests."""
import time
from unittest import mock

from allauth.account.models import EmailAddress
from allauth.core.exceptions import ImmediateHttpResponse
from allauth.socialaccount.models import SocialAccount, SocialLogin
from django.contrib.auth import get_user_model
from django.contrib.messages.storage.fallback import FallbackStorage
from django.contrib.sessions.backends.db import SessionStore
from django.test import Client, RequestFactory, TestCase, override_settings
from django.urls import reverse

from accounts import services
from accounts.adapters import SocialAdapter
from accounts.models import AdminGateAttempt, Profile
from analyzer.tests import factories as F

User = get_user_model()
CODE = "unit-test-code-7391"                                   # a made-up value used only to test the gate
PASSWORD = "not-a-real-password-1"
GATE = override_settings(TOXISCAN_ADMIN_CODE=CODE)


def sign_in_admin(client, user, code=CODE):
    """The two real steps: staff password, then the access code."""
    r1 = client.post(reverse("accounts:admin_login"), {"username": user.username, "password": PASSWORD})
    r2 = client.post(reverse("accounts:admin_code"), {"code": code}) if code is not None else None
    return r1, r2


class NormalUserAccessTests(TestCase):
    PROTECTED = ["analyzer:history", "analyzer:history_summary", "analyzer:batch_new", "analyzer:batch_list", "analyzer:batch_template", "accounts:profile"]

    def test_anonymous_visitors_are_sent_to_sign_in(self):
        for name in self.PROTECTED:
            with self.subTest(page=name):
                r = self.client.get(reverse(name))
                self.assertEqual(r.status_code, 302)
                self.assertTrue(r["Location"].startswith(reverse("accounts:login")), r["Location"])

    def test_anonymous_cannot_post_a_batch(self):
        r = self.client.post(reverse("analyzer:batch_new"), {"text": "x", "model": "A"})
        self.assertEqual(r.status_code, 302)
        self.assertTrue(r["Location"].startswith(reverse("accounts:login")))

    def test_public_pages_stay_public(self):
        for name in ("analyzer:home", "analyzer:analyze", "analyzer:about", "insights:story", "insights:model_card", "accounts:login"):
            self.assertEqual(self.client.get(reverse(name)).status_code, 200, name)

    def test_a_signed_in_user_can_use_the_user_pages(self):
        self.client.force_login(F.make_user())
        for name in self.PROTECTED:
            self.assertEqual(self.client.get(reverse(name)).status_code, 200, name)

    def test_a_normal_user_is_refused_the_staff_area_and_the_admin_site(self):
        self.client.force_login(F.make_user())
        for url in ("/staff/", "/staff/usage.json", "/admin/", "/admin/analyzer/prediction/"):
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url).status_code, 403)

    @GATE
    def test_the_staff_area_needs_the_access_code_even_for_a_normal_user_who_knows_it(self):
        self.client.force_login(F.make_user())
        r = self.client.post(reverse("accounts:admin_code"), {"code": CODE})
        self.assertEqual(r.status_code, 403)                       # not an administrator identity, so the code step refuses
        self.assertEqual(self.client.get("/staff/").status_code, 403)

    def test_logout_needs_post_and_ends_the_session(self):
        self.client.force_login(F.make_user())
        self.assertEqual(self.client.get(reverse("accounts:logout")).status_code, 405)
        self.client.post(reverse("accounts:logout"))
        self.assertEqual(self.client.get(reverse("analyzer:history")).status_code, 302)

    def test_next_parameter_cannot_redirect_to_another_site(self):
        self.client.force_login(F.make_user())
        r = self.client.get(reverse("accounts:login") + "?next=https://evil.example/steal")
        self.assertEqual(r.status_code, 302)
        self.assertEqual(r["Location"], reverse("analyzer:analyze"))


class AdministratorGateTests(TestCase):
    def setUp(self):
        self.admin = F.make_user("admin@example.test", staff=True)

    def test_staff_accounts_get_the_administrator_role_and_others_do_not(self):
        self.assertEqual(self.admin.profile.role, Profile.Role.ADMIN)
        self.assertEqual(F.make_user("someone@example.test").profile.role, Profile.Role.USER)

    def test_anonymous_staff_area_requests_go_to_the_administrator_sign_in(self):
        for url in ("/staff/", "/admin/"):
            r = self.client.get(url)
            self.assertEqual(r.status_code, 302, url)
            self.assertTrue(r["Location"].startswith(reverse("accounts:admin_login")), r["Location"])

    @GATE
    def test_password_alone_is_not_enough(self):
        r1, _ = sign_in_admin(self.client, self.admin, code=None)
        self.assertEqual(r1.status_code, 302)
        self.assertTrue(r1["Location"].startswith(reverse("accounts:admin_code")))
        for url in ("/staff/", "/admin/"):
            r = self.client.get(url)
            self.assertEqual(r.status_code, 302, url)
            self.assertTrue(r["Location"].startswith(reverse("accounts:admin_code")), r["Location"])

    @GATE
    def test_password_and_code_open_the_staff_area_and_the_admin_site(self):
        sign_in_admin(self.client, self.admin)
        self.assertEqual(self.client.get("/staff/").status_code, 200)
        self.assertEqual(self.client.get("/admin/").status_code, 200)
        self.assertContains(self.client.get("/staff/"), "Staff area")

    @GATE
    def test_a_wrong_code_is_refused_and_recorded_without_storing_it(self):
        sign_in_admin(self.client, self.admin, code=None)
        r = self.client.post(reverse("accounts:admin_code"), {"code": "wrong-guess-123"})
        self.assertContains(r, "not correct")
        self.assertEqual(self.client.get("/staff/").status_code, 302)
        attempt = AdminGateAttempt.objects.filter(kind="code").latest("created_at")
        self.assertFalse(attempt.success)
        self.assertNotIn("wrong-guess-123", repr(list(AdminGateAttempt.objects.values())))

    @GATE
    def test_the_code_is_never_logged_or_echoed(self):
        with self.assertLogs("toxiscan_web.accounts", "INFO") as logs:
            r1, r2 = sign_in_admin(self.client, self.admin)
            self.client.post(reverse("accounts:admin_code"), {"code": "another-wrong-code"})
        self.assertNotIn(CODE, "\n".join(logs.output))
        self.assertNotIn("another-wrong-code", "\n".join(logs.output))
        self.assertNotIn(PASSWORD, "\n".join(logs.output))
        self.assertNotIn(CODE.encode(), self.client.get("/staff/").content)

    @override_settings(TOXISCAN_ADMIN_CODE="")
    def test_with_no_code_configured_the_staff_area_stays_closed(self):
        sign_in_admin(self.client, self.admin, code=None)
        for guess in ("", "anything", "None"):
            r = self.client.post(reverse("accounts:admin_code"), {"code": guess})
            self.assertNotEqual(r.status_code, 302)
        self.assertEqual(self.client.get("/staff/").status_code, 302)
        self.assertFalse(services.check_code(""))

    @override_settings(TOXISCAN_ADMIN_CODE=CODE, TOXISCAN_ADMIN_MAX_FAILURES=3, TOXISCAN_ADMIN_LOCK_MINUTES=15)
    def test_repeated_wrong_codes_lock_further_attempts_even_with_the_right_code(self):
        sign_in_admin(self.client, self.admin, code=None)
        for _ in range(3):
            self.client.post(reverse("accounts:admin_code"), {"code": "nope"})
        r = self.client.post(reverse("accounts:admin_code"), {"code": CODE})
        self.assertEqual(r.status_code, 429)
        self.assertContains(r, "Too many", status_code=429)
        self.assertEqual(self.client.get("/staff/").status_code, 302)

    @override_settings(TOXISCAN_ADMIN_CODE=CODE, TOXISCAN_ADMIN_MAX_FAILURES=3)
    def test_repeated_wrong_passwords_lock_the_sign_in_for_that_address(self):
        for _ in range(3):
            self.client.post(reverse("accounts:admin_login"), {"username": self.admin.username, "password": "wrong-password-1"})
        r = self.client.post(reverse("accounts:admin_login"), {"username": self.admin.username, "password": PASSWORD})
        self.assertEqual(r.status_code, 429)
        r = self.client.post(reverse("accounts:admin_login"), {"username": "someone-else", "password": "x"})
        self.assertEqual(r.status_code, 429)                      # the lock is per address as well as per user name

    @GATE
    def test_a_normal_user_cannot_use_the_administrator_sign_in(self):
        user = F.make_user("normal@example.test")
        r = self.client.post(reverse("accounts:admin_login"), {"username": user.username, "password": PASSWORD})
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "not valid for an administrator")
        self.assertEqual(self.client.get("/staff/").status_code, 302)

    @GATE
    def test_a_staff_account_without_the_administrator_role_is_refused(self):
        odd = F.make_user("odd@example.test", staff=True, role=Profile.Role.USER)
        r = self.client.post(reverse("accounts:admin_login"), {"username": odd.username, "password": PASSWORD})
        self.assertContains(r, "not valid for an administrator")

    @GATE
    def test_the_verified_gate_expires(self):
        sign_in_admin(self.client, self.admin)
        self.assertEqual(self.client.get("/staff/").status_code, 200)
        with mock.patch("accounts.services.time.time", return_value=time.time() + 3 * 3600):
            r = self.client.get("/staff/")
        self.assertEqual(r.status_code, 302)
        self.assertTrue(r["Location"].startswith(reverse("accounts:admin_code")))

    @GATE
    def test_a_gate_verified_for_one_user_does_not_work_for_another(self):
        sign_in_admin(self.client, self.admin)
        session = self.client.session
        session[services.SESSION_KEY]["user"] = self.admin.pk + 999
        session.save()
        self.assertEqual(self.client.get("/staff/").status_code, 302)

    @GATE
    def test_the_session_key_changes_when_the_code_is_accepted(self):
        sign_in_admin(self.client, self.admin, code=None)
        before = self.client.session.session_key
        self.client.post(reverse("accounts:admin_code"), {"code": CODE})
        self.assertNotEqual(before, self.client.session.session_key)

    @GATE
    def test_signing_out_clears_the_gate(self):
        sign_in_admin(self.client, self.admin)
        self.client.post(reverse("accounts:logout"))
        self.assertEqual(self.client.get("/staff/").status_code, 302)

    @GATE
    def test_next_is_only_followed_inside_this_site(self):
        sign_in_admin(self.client, self.admin)
        r = self.client.get(reverse("accounts:admin_login") + "?next=https://evil.example/x")
        self.assertEqual(r["Location"], reverse("staff:dashboard"))

    @GATE
    def test_forms_are_csrf_protected(self):
        c = Client(enforce_csrf_checks=True)
        self.assertEqual(c.post(reverse("accounts:admin_login"), {"username": "a", "password": "b"}).status_code, 403)
        c.force_login(self.admin)
        self.assertEqual(c.post(reverse("accounts:admin_code"), {"code": CODE}).status_code, 403)

    @GATE
    def test_the_staff_dashboard_shows_counts_and_a_usage_chart_feed(self):
        sign_in_admin(self.client, self.admin)
        r = self.client.get("/staff/usage.json")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(len(data["labels"]), 14)
        self.assertEqual([d["label"] for d in data["datasets"]], ["Model A", "Model B", "Model C"])


class GoogleSignInTests(TestCase):
    def _request(self):
        request = RequestFactory().get("/")
        request.session = SessionStore()
        request._messages = FallbackStorage(request)
        return request

    def _login(self, user, verified=True):
        email = EmailAddress(user=user, email=user.email, verified=verified, primary=True)
        return SocialLogin(user=user, account=SocialAccount(provider="google", uid="1234"), email_addresses=[email])

    def test_a_normal_verified_google_account_is_accepted(self):
        user = F.make_user("g@example.test")
        SocialAdapter().pre_social_login(self._request(), self._login(user))          # does not raise

    def test_an_existing_staff_account_can_never_be_entered_through_google(self):
        for kwargs in ({"staff": True}, {"staff": True, "role": Profile.Role.USER}):
            user = F.make_user(f"s{len(kwargs)}@example.test", **kwargs)
            with self.subTest(**kwargs), self.assertRaises(ImmediateHttpResponse) as caught:
                SocialAdapter().pre_social_login(self._request(), self._login(user))
            self.assertEqual(caught.exception.response.status_code, 302)

    def test_a_google_address_that_is_not_verified_is_refused(self):
        user = F.make_user("u@example.test")
        with self.assertRaises(ImmediateHttpResponse):
            SocialAdapter().pre_social_login(self._request(), self._login(user, verified=False))

    def test_a_user_created_through_google_is_never_staff(self):
        user = User(email="n@example.test", is_staff=True, is_superuser=True)
        populated = SocialAdapter().populate_user(self._request(), self._login(user), {"email": "n@example.test"})
        self.assertFalse(populated.is_staff)
        self.assertFalse(populated.is_superuser)

    def test_local_sign_up_and_password_pages_are_closed(self):
        before = User.objects.count()
        self.assertEqual(self.client.get("/auth/signup/").status_code, 404)
        self.assertEqual(self.client.post("/auth/signup/", {"email": "x@example.test", "password1": "a-b-c-12345", "password2": "a-b-c-12345"}).status_code, 404)
        self.assertEqual(self.client.get("/auth/password/reset/").status_code, 404)
        self.assertEqual(User.objects.count(), before)

    # Pin the "not configured" state explicitly: settings read the developer's local .env, which may hold real Google credentials.
    @override_settings(GOOGLE_CONFIGURED=False, SOCIALACCOUNT_PROVIDERS={"google": {"SCOPE": ["profile", "email"]}})
    def test_the_sign_in_page_explains_when_google_is_not_configured(self):
        r = self.client.get(reverse("accounts:login"))
        self.assertContains(r, "not set up")
        self.assertNotContains(r, "Continue with Google")
        self.assertEqual(self.client.get("/auth/google/login/").status_code, 404)    # a clean 404, not an error

    @override_settings(GOOGLE_CONFIGURED=True, SOCIALACCOUNT_PROVIDERS={"google": {"SCOPE": ["profile", "email"], "APP": {
        "client_id": "test-client-id", "secret": "test-secret-value", "key": ""}}})
    def test_when_configured_the_button_starts_a_google_sign_in_with_a_post(self):
        page = self.client.get(reverse("accounts:login"))
        self.assertContains(page, "Continue with Google")
        self.assertContains(page, 'method="post"')
        self.assertEqual(self.client.get("/auth/google/login/").status_code, 200)     # the confirmation page, no redirect on GET
        r = self.client.post("/auth/google/login/", {})
        self.assertEqual(r.status_code, 302)
        self.assertTrue(r["Location"].startswith("https://accounts.google.com/"))
        self.assertIn("client_id=test-client-id", r["Location"])
        self.assertNotIn("test-secret-value", r["Location"])                          # the client secret never leaves the server
