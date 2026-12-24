"""Administrator gate: staff identity + server-side access code, with rate limiting.

Rules (all enforced on the server):
* An administrator is an active Django STAFF user whose profile role is "administrator". Google sign-in can never produce one.
* The staff area (/admin/ and /staff/) additionally needs the access code, read from the server environment variable
  TOXISCAN_ADMIN_CODE (settings.TOXISCAN_ADMIN_CODE). If it is not set the gate stays closed.
* The code is compared in constant time, never logged, never echoed, never stored; a verified gate lasts a limited time,
  belongs to one user, and is created together with a fresh session key.
* Repeated failures (wrong password or wrong code) lock further attempts for a while, per user name and per address.
"""
from __future__ import annotations

import hmac
import logging
import time
from datetime import timedelta

from django.conf import settings
from django.utils import timezone

from .models import AdminGateAttempt, Profile

log = logging.getLogger("toxiscan_web.accounts")
SESSION_KEY = "toxiscan_admin_gate"


def client_ip(request) -> str | None:
    """The direct peer address. (X-Forwarded-For is deliberately not trusted: it can be forged by the client.)"""
    return request.META.get("REMOTE_ADDR") or None


def is_admin_identity(user) -> bool:
    if not getattr(user, "is_authenticated", False) or not user.is_active or not user.is_staff:
        return False
    profile = getattr(user, "profile", None)
    return profile is not None and profile.role == Profile.Role.ADMIN


def code_configured() -> bool:
    return bool(settings.TOXISCAN_ADMIN_CODE)


def check_code(submitted: str) -> bool:
    """Constant-time comparison. Fails closed when no code is configured."""
    expected = settings.TOXISCAN_ADMIN_CODE
    if not expected or not submitted:
        return False
    return hmac.compare_digest(submitted.encode("utf-8"), expected.encode("utf-8"))


# ------------------------------------------------------------------ rate limiting
def _failures_since_last_success(kind, field, value, since):
    qs = AdminGateAttempt.objects.filter(kind=kind, **{field: value}, created_at__gte=since)
    last_ok = qs.filter(success=True).order_by("-created_at").values_list("created_at", flat=True).first()
    if last_ok:
        qs = qs.filter(created_at__gt=last_ok)
    return qs.filter(success=False).count()


def lock_state(request, kind: str, identifier: str = "") -> tuple[bool, int]:
    """(locked, minutes_left). Locked when the recent failures for this user name OR this address reached the limit."""
    window = timedelta(minutes=settings.TOXISCAN_ADMIN_LOCK_MINUTES)
    since = timezone.now() - window
    ip = client_ip(request)
    over = False
    if ip and _failures_since_last_success(kind, "ip_address", ip, since) >= settings.TOXISCAN_ADMIN_MAX_FAILURES:
        over = True
    if identifier and _failures_since_last_success(kind, "identifier", identifier, since) >= settings.TOXISCAN_ADMIN_MAX_FAILURES:
        over = True
    return over, (settings.TOXISCAN_ADMIN_LOCK_MINUTES if over else 0)


def record_attempt(request, kind: str, identifier: str, success: bool) -> None:
    AdminGateAttempt.objects.create(kind=kind, identifier=(identifier or "")[:150], ip_address=client_ip(request), success=success)
    # The log line states the step and the outcome only (the account and address are in the audit table; never a password or code).
    log.info("administrator %s attempt: %s", kind, "success" if success else "failure")


# ------------------------------------------------------------------ session gate
def mark_verified(request) -> None:
    request.session[SESSION_KEY] = {"user": request.user.pk, "at": time.time()}
    request.session.cycle_key()                               # new session id after the privilege change


def clear_gate(request) -> None:
    request.session.pop(SESSION_KEY, None)


def gate_is_verified(request) -> bool:
    data = request.session.get(SESSION_KEY)
    if not isinstance(data, dict):
        return False
    if data.get("user") != request.user.pk:
        return False
    return (time.time() - float(data.get("at", 0))) <= settings.TOXISCAN_ADMIN_SESSION_MINUTES * 60


def admin_access_state(request) -> str:
    """'login'  not signed in
       'forbidden' signed in but not an administrator identity
       'code'  administrator identity, access code not (or no longer) verified
       'ok'    allowed"""
    user = request.user
    if not user.is_authenticated:
        return "login"
    if not is_admin_identity(user):
        return "forbidden"
    if not gate_is_verified(request):
        return "code"
    return "ok"
