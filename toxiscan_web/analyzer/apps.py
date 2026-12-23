from django.apps import AppConfig


class AnalyzerConfig(AppConfig):
    name = "analyzer"
    verbose_name = "ToxiScan analyser"
    # Models are NOT loaded here: they load lazily on first use (see services/inference.py).
