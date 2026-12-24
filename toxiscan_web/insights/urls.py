from django.urls import path

from . import views

app_name = "insights"

urlpatterns = [
    path("story/", views.story, name="story"),
    path("story/data/<slug:slug>.json", views.chart_data, name="chart_data"),
    path("model-card/", views.model_card, name="model_card"),
]
