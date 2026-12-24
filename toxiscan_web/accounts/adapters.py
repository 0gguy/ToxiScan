"""django-allauth adapters: Google is the only way in for normal users, and it can never reach an administrator account."""
import logging

from allauth.account.adapter import DefaultAccountAdapter
from allauth.core.exceptions import ImmediateHttpResponse
from allauth.socialaccount.adapter import DefaultSocialAccountAdapter
from django.contrib import messages
from django.shortcuts import redirect

log = logging.getLogger("toxiscan_web.accounts")


class AccountAdapter(DefaultAccountAdapter):
    def is_open_for_signup(self, request):
        return False                                           # no local sign-up; people arrive through Google


class SocialAdapter(DefaultSocialAccountAdapter):
    def is_open_for_signup(self, request, sociallogin):
        return True

    def pre_social_login(self, request, sociallogin):
        user = sociallogin.user
        # An existing staff/administrator account must never be entered through Google (it has its own sign-in and code).
        if sociallogin.is_existing and (user.is_staff or user.is_superuser):
            log.warning("a Google sign-in was refused because it matched a staff account")
            messages.error(request, "This account cannot sign in with Google. Administrators use the administrator sign-in.")
            raise ImmediateHttpResponse(redirect("accounts:login"))
        # Only accept an e-mail address that Google reports as verified.
        addresses = list(sociallogin.email_addresses)
        if not addresses or not any(a.verified for a in addresses):
            messages.error(request, "Google did not provide a verified e-mail address, so sign-in was refused.")
            raise ImmediateHttpResponse(redirect("accounts:login"))

    def populate_user(self, request, sociallogin, data):
        user = super().populate_user(request, sociallogin, data)
        user.is_staff = False
        user.is_superuser = False
        return user
