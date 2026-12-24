from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),                      # guarded by accounts.middleware.AdminGateMiddleware
    path("staff/", include("accounts.staff_urls")),       # guarded by the same middleware
    path("accounts/", include("accounts.urls")),
    path("auth/", include("allauth.urls")),               # Google sign-in endpoints (local-account pages are switched off)
    path("insights/", include("insights.urls")),
    path("", include("analyzer.urls")),
]

handler403 = "config.views.permission_denied"
