from django.apps import AppConfig


class AnalyzerConfig(AppConfig):
    name = "analyzer"
    verbose_name = "ToxiScan analyser"
    # Models are NOT loaded here: they load lazily on first use (see services/inference.py).

    def ready(self):
        # Fix the inference package's project root once, at start-up, before any request is served (single-threaded).
        # A problem here must not stop `manage.py check` or the pages from working; it is logged, and model loading
        # then reports "could not be loaded" instead of silently using the wrong root (see prepare_package()).
        import logging

        from .services import inference
        try:
            inference.prepare_package()
        except Exception:                                    # noqa: BLE001
            logging.getLogger("toxiscan_web.inference").exception("could not prepare the inference package at start-up")
