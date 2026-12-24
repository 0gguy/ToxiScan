from urllib.parse import urlencode

from django.conf import settings
from django.http import Http404, HttpResponseRedirect
from django.shortcuts import render
from django.urls import reverse

from . import services


def gate_response(request, state: str):
    """The response for a request that may not enter the staff area yet (None when allowed)."""
    if state == "ok":
        return None
    if state == "forbidden":
        return render(request, "403.html", status=403)
    target = reverse("accounts:admin_login" if state == "login" else "accounts:admin_code")
    return HttpResponseRedirect(f"{target}?{urlencode({'next': request.get_full_path()})}")


class AdminGateMiddleware:
    """Everything under the gated prefixes (the Django admin and /staff/) needs a signed-in administrator identity AND a
    verified access code. Enforced here for every request, so no view in those areas can forget it."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if request.path_info.startswith(tuple(settings.TOXISCAN_GATED_PREFIXES)):
            blocked = gate_response(request, services.admin_access_state(request))
            if blocked is not None:
                return blocked
        return self.get_response(request)


class GoogleSetupGuardMiddleware:
    """Until the Google OAuth credentials are configured, the Google sign-in addresses answer 404 instead of failing with
    an error. (The sign-in page itself explains what is missing.) Checked on every request, so it follows the settings."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if request.path_info.startswith("/auth/google/") and not settings.GOOGLE_CONFIGURED:
            raise Http404("Google sign-in is not configured")
        return self.get_response(request)
