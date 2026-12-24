from django.urls import path

from . import views

app_name = "accounts"

urlpatterns = [
    path("login/", views.login_view, name="login"),
    path("logout/", views.logout_view, name="logout"),
    path("profile/", views.profile, name="profile"),
    path("admin-login/", views.admin_login, name="admin_login"),
    path("admin-code/", views.admin_code, name="admin_code"),
]
