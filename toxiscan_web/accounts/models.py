from django.conf import settings
from django.db import models


class Profile(models.Model):
    """One profile per user. `role` is the application role; administrator access ALSO needs a Django staff account
    and the server-side access code (see accounts.services)."""

    class Role(models.TextChoices):
        USER = "user", "User"
        ADMIN = "admin", "Administrator"

    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="profile")
    role = models.CharField(max_length=10, choices=Role.choices, default=Role.USER, db_index=True)
    display_name = models.CharField(max_length=150, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["user__email", "user__username"]

    def __str__(self):
        return f"{self.user.get_username()} ({self.get_role_display()})"

    @property
    def is_admin_role(self) -> bool:
        return self.role == self.Role.ADMIN


class AdminGateAttempt(models.Model):
    """Audit trail and rate-limit memory for administrator password and access-code attempts.
    It never stores a password or a code, only who tried, from where, when, and whether it worked."""

    class Kind(models.TextChoices):
        PASSWORD = "password", "Administrator sign-in"
        CODE = "code", "Access code"

    kind = models.CharField(max_length=10, choices=Kind.choices)
    identifier = models.CharField(max_length=150, blank=True, help_text="Username that was tried")
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    success = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["kind", "ip_address", "created_at"]),
                   models.Index(fields=["kind", "identifier", "created_at"])]

    def __str__(self):
        return f"{self.kind} {'ok' if self.success else 'failed'} {self.identifier or '-'} @ {self.created_at:%Y-%m-%d %H:%M}"
