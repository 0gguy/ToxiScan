from django import forms
from django.contrib.auth.forms import AuthenticationForm


class AdminLoginForm(AuthenticationForm):
    """Administrator sign-in (staff accounts only). Normal users never use this form; they sign in with Google."""

    error_messages = {**AuthenticationForm.error_messages,
                      "invalid_login": "These details are not valid for an administrator account."}

    def confirm_login_allowed(self, user):
        super().confirm_login_allowed(user)
        from . import services
        if not services.is_admin_identity(user):
            raise forms.ValidationError(self.error_messages["invalid_login"], code="invalid_login")


class AdminCodeForm(forms.Form):
    code = forms.CharField(label="Access code", max_length=200, strip=False,
                           widget=forms.PasswordInput(attrs={"autocomplete": "off", "autofocus": True}),
                           error_messages={"required": "Please enter the access code."})
