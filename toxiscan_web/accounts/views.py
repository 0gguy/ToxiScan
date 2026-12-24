from datetime import timedelta
from urllib.parse import urlencode

from django.conf import settings
from django.contrib.auth import get_user_model, login, logout
from django.contrib.auth.decorators import login_required
from django.db.models import Count
from django.db.models.functions import TruncDate
from django.http import HttpResponseRedirect, JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils import timezone
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.cache import never_cache
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_http_methods, require_POST

from . import services
from .decorators import admin_required
from .forms import AdminCodeForm, AdminLoginForm
from .models import AdminGateAttempt, Profile

User = get_user_model()


def _safe_next(request, default: str) -> str:
    candidate = request.POST.get("next") or request.GET.get("next") or ""
    if candidate and url_has_allowed_host_and_scheme(candidate, allowed_hosts={request.get_host()}, require_https=request.is_secure()):
        return candidate
    return default


def _with_next(url_name: str, nxt: str) -> str:
    return f"{reverse(url_name)}?{urlencode({'next': nxt})}"


# ------------------------------------------------------------------ normal users (Google)
@never_cache
def login_view(request):
    nxt = _safe_next(request, reverse(settings.LOGIN_REDIRECT_URL))
    if request.user.is_authenticated and not request.user.is_staff:
        return redirect(nxt)
    return render(request, "accounts/login.html", {"google_configured": settings.GOOGLE_CONFIGURED, "next": nxt})


@require_POST
def logout_view(request):
    services.clear_gate(request)
    logout(request)
    return redirect(settings.LOGOUT_REDIRECT_URL)


@login_required
def profile(request):
    from analyzer.models import BatchJob, Prediction
    mine = Prediction.objects.filter(owner=request.user)
    return render(request, "accounts/profile.html", {
        "profile": request.user.profile, "n_predictions": mine.count(),
        "n_batches": BatchJob.objects.filter(owner=request.user).count(),
        "admin_identity": services.is_admin_identity(request.user),
    })


# ------------------------------------------------------------------ administrators (staff account + access code)
@never_cache
@sensitive_post_parameters("password")
@require_http_methods(["GET", "POST"])
def admin_login(request):
    nxt = _safe_next(request, reverse("staff:dashboard"))
    if request.user.is_authenticated and services.is_admin_identity(request.user):
        return redirect(nxt if services.gate_is_verified(request) else _with_next("accounts:admin_code", nxt))
    status, lock_error = 200, None
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        locked, minutes = services.lock_state(request, AdminGateAttempt.Kind.PASSWORD, username)
        form = AdminLoginForm(request, data=request.POST)
        if locked:
            form = AdminLoginForm(request)
            lock_error = f"Too many unsuccessful attempts. Please wait about {minutes} minutes and try again."
            status = 429
        elif form.is_valid():
            user = form.get_user()
            services.record_attempt(request, AdminGateAttempt.Kind.PASSWORD, username, True)
            login(request, user)
            return redirect(_with_next("accounts:admin_code", nxt))
        else:
            services.record_attempt(request, AdminGateAttempt.Kind.PASSWORD, username, False)
    else:
        form = AdminLoginForm(request)
    return render(request, "accounts/admin_login.html", {"form": form, "next": nxt, "lock_error": lock_error}, status=status)


@never_cache
@require_http_methods(["GET", "POST"])
def admin_code(request):
    nxt = _safe_next(request, reverse("staff:dashboard"))
    if not request.user.is_authenticated:
        return redirect(_with_next("accounts:admin_login", nxt))
    if not services.is_admin_identity(request.user):
        return render(request, "403.html", status=403)
    if services.gate_is_verified(request):
        return redirect(nxt)
    status, error = 200, None
    form = AdminCodeForm(request.POST or None)
    if request.method == "POST":
        locked, minutes = services.lock_state(request, AdminGateAttempt.Kind.CODE, request.user.get_username())
        if locked:
            error, status = f"Too many unsuccessful attempts. Please wait about {minutes} minutes and try again.", 429
        elif not services.code_configured():
            error = "Administrator access is not configured on this server."
        elif form.is_valid():
            if services.check_code(form.cleaned_data["code"]):
                services.record_attempt(request, AdminGateAttempt.Kind.CODE, request.user.get_username(), True)
                services.mark_verified(request)
                return HttpResponseRedirect(nxt)
            services.record_attempt(request, AdminGateAttempt.Kind.CODE, request.user.get_username(), False)
            error = "That code is not correct."
    return render(request, "accounts/admin_code.html", {"form": form, "error": error, "next": nxt}, status=status)


# ------------------------------------------------------------------ staff pages (/staff/ is guarded by the middleware too)
@admin_required
@never_cache
def staff_dashboard(request):
    from analyzer.models import BatchJob, Prediction
    since = timezone.now() - timedelta(hours=24)
    return render(request, "accounts/staff_dashboard.html", {
        "n_users": User.objects.filter(is_staff=False).count(),
        "n_admins": Profile.objects.filter(role=Profile.Role.ADMIN).count(),
        "n_predictions": Prediction.objects.count(),
        "n_batches": BatchJob.objects.count(),
        "by_model": list(Prediction.objects.values("model_id").annotate(n=Count("id")).order_by("model_id")),
        "failed_gate_24h": AdminGateAttempt.objects.filter(success=False, created_at__gte=since).count(),
        "recent_attempts": AdminGateAttempt.objects.all()[:10],
    })


@admin_required
@never_cache
def staff_usage_data(request):
    """DB-backed chart data: predictions per day and model over the last 14 days."""
    from analyzer.models import Prediction
    start = (timezone.now() - timedelta(days=13)).date()
    rows = (Prediction.objects.filter(created_at__date__gte=start).annotate(day=TruncDate("created_at"))
            .values("day", "model_id").annotate(n=Count("id")))
    days = [start + timedelta(days=i) for i in range(14)]
    counts = {(r["day"], r["model_id"]): r["n"] for r in rows}
    return JsonResponse({"labels": [d.isoformat() for d in days],
                         "datasets": [{"label": f"Model {m}", "data": [counts.get((d, m), 0) for d in days]} for m in "ABC"]})
