"""Read-only access to the project's published benchmark aggregates (for the About page only).

Numbers are read from the existing file ai_context/research_metrics.json and shown unchanged.
If the file is missing or its layout differs, the benchmark table is simply left out - nothing is invented.
"""
from __future__ import annotations

import json
import logging

from django.conf import settings

log = logging.getLogger("toxiscan_web.research")


def load_benchmarks():
    path = settings.TOXISCAN_INFERENCE_DIR.parent / "ai_context" / "research_metrics.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        sm = data["selected_models"]
        rows = [
            ("Model A", "Banglish", sm["A"]["clean_test"]),
            ("Model B", "Bangla script", sm["B"]["clean_test"]),
            ("Model C", "Banglish", sm["C"]["clean_test"]["banglish"]),
            ("Model C", "Bangla script", sm["C"]["clean_test"]["bangla"]),
        ]
        return {
            "run_id": data.get("run_id"), "n_pairs": rows[0][2].get("n_pairs"), "note": data.get("metric_notes"),
            "rows": [{"model": m, "input": i, "binary_f1": f"{c['binary_macro_f1']:.4f}", "ml_f1": f"{c['ml_macro_f1']:.4f}"}
                     for m, i, c in rows],
        }
    except Exception:                                       # noqa: BLE001 - optional content
        log.warning("benchmark table not available (could not read research_metrics.json)")
        return None
