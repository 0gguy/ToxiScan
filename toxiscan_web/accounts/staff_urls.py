"""Staff-only pages, mounted under /staff/ (a prefix the AdminGateMiddleware guards for every request)."""
from django.urls import path

from . import views

app_name = "staff"

urlpatterns = [
    path("", views.staff_dashboard, name="dashboard"),
    path("usage.json", views.staff_usage_data, name="usage"),
]
