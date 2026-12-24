from django.contrib import admin
from django.contrib.auth import get_user_model
from django.contrib.auth.admin import UserAdmin

from .models import AdminGateAttempt, Profile

User = get_user_model()


class ProfileInline(admin.StackedInline):
    model = Profile
    can_delete = False
    extra = 0


class ToxiScanUserAdmin(UserAdmin):
    inlines = [ProfileInline]
    list_display = ("username", "email", "is_staff", "is_active", "role", "date_joined", "last_login")
    list_filter = ("is_staff", "is_superuser", "is_active", "profile__role", "date_joined")
    search_fields = ("username", "email", "first_name", "last_name")
    ordering = ("-date_joined",)

    @admin.display(description="Role", ordering="profile__role")
    def role(self, obj):
        return obj.profile.get_role_display() if hasattr(obj, "profile") else "-"

    def get_queryset(self, request):
        return super().get_queryset(request).select_related("profile")


@admin.register(Profile)
class ProfileAdmin(admin.ModelAdmin):
    list_display = ("user", "role", "display_name", "created_at")
    list_filter = ("role", "created_at")
    search_fields = ("user__username", "user__email", "display_name")
    list_select_related = ("user",)


@admin.register(AdminGateAttempt)
class AdminGateAttemptAdmin(admin.ModelAdmin):
    """Read-only audit trail (no passwords or codes are ever stored)."""
    list_display = ("created_at", "kind", "identifier", "ip_address", "success")
    list_filter = ("kind", "success", "created_at")
    search_fields = ("identifier", "ip_address")
    date_hierarchy = "created_at"

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False


admin.site.unregister(User)
admin.site.register(User, ToxiScanUserAdmin)
admin.site.site_header = "ToxiScan administration"
admin.site.site_title = "ToxiScan admin"
