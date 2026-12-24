from django.urls import path

from . import views

app_name = "analyzer"

urlpatterns = [
    path("", views.home, name="home"),
    path("analyze/", views.analyze, name="analyze"),
    path("about/", views.about, name="about"),
    path("history/", views.history, name="history"),
    path("history/summary.json", views.history_summary, name="history_summary"),
    path("history/<int:pk>/", views.history_detail, name="history_detail"),
    path("batches/", views.batch_list, name="batch_list"),
    path("batches/new/", views.batch_new, name="batch_new"),
    path("batches/template.csv", views.batch_template, name="batch_template"),
    path("batches/<int:pk>/", views.batch_detail, name="batch_detail"),
    path("batches/<int:pk>/download/", views.batch_download, name="batch_download"),
]
