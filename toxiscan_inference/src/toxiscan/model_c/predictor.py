"""ToxiScanCDevelopmentPredictor: local, advisory-only development predictor for one Model C bundle.

* one comment or a list of comments, any script; never needs the paired counterpart; never calls Model A or Model B
  (it loads exactly one Model C development bundle from artifacts/model_c);
* explicit input policy (dev_protocol.json "input_policy"): invalid type, empty, > 2,000 characters, no letters
  (emoji/digit/punctuation only) and other-script inputs receive NO decision; possible English-only text is scored
  but flagged for human review; long neural inputs are scored with overlapping windows (never silently truncated)
  and flagged;
* returns JSON-serialisable dicts: input status and warnings, detected script, binary probability and decision, nine
  independent category probabilities and decisions, binary/category disagreement, model version, human-review
  recommendation and the advisory-only policy. No automatic sanctions.
"""
from __future__ import annotations

import json

import numpy as np

from . import cfg as C
from . import textprep as TP
from .scoring import load_bundle_scorer

POLICY = ("Advisory only: predictions support human moderators and must not trigger automatic sanctions. "
          "Research prototype (CSE 466 academic project); not validated on fresh or natively mixed-script data.")
UNCERTAIN_BAND = (0.35, 0.65)


class ToxiScanCDevelopmentPredictor:
    def __init__(self, bundle_dir, device: str = "cpu"):
        self.scorer, self.post, self.cfg = load_bundle_scorer(bundle_dir, device, "fp32")
        if self.cfg.get("condition") not in ("T3", "T4"):
            raise ValueError("only unified (both-script) Model C bundles may be served by this predictor")
        self.version = self.cfg["model_version"]
        self.device = device

    # ------------------------------------------------------------------ policy
    @staticmethod
    def check(text) -> tuple[str, list, dict | None]:
        if not isinstance(text, str):
            return "invalid_type", ["input must be a string"], None
        if not text.strip():
            return "empty", ["empty or whitespace-only input"], None
        if len(text) > C.MAX_INPUT_CHARS:
            return "too_long", [f"input longer than {C.MAX_INPUT_CHARS} characters is refused"], None
        p1 = TP.preprocess(text, "P1")
        si = TP.script_info(p1)
        if si["script"] == "none":
            return "unsupported_no_letters", ["no Bengali or Latin letters (emoji/digit/punctuation only): no decision"], si
        if si["script"] == "other":
            return "unsupported_script", ["mostly letters outside Bengali and Latin scripts: no decision"], si
        warn = []
        if si["script"] == "mixed":
            warn.append("mixed-script input: supported, but Model C was trained on single-script texts (constructed mixed-script diagnostic only)")
        if TP.possible_english_only(p1):
            warn.append("possible English-only input: Model C was not trained on English; low confidence")
        return "ok", warn, si

    # ------------------------------------------------------------------ prediction
    def predict(self, texts):
        single = not isinstance(texts, list)
        items = [texts] if single else list(texts)
        checks = [self.check(t) for t in items]
        ok = [i for i, (s, _, _) in enumerate(checks) if s == "ok"]
        res = [None] * len(items)
        if ok:
            sb, sm, nw = self.scorer.logits([items[i] for i in ok])
            route = [checks[i][2]["route_script"] for i in ok]
            pb, Pm, db, Dm = self.post.apply(sb, sm, np.array(route))
            t_ml = self._thresholds(route)
            for k, i in enumerate(ok):
                status, warn, si = checks[i]
                warn = list(warn)
                if nw[k] > 1:
                    warn.append(f"long input scored in {int(nw[k])} overlapping windows (max over windows); calibration not "
                                "validated for chunked inputs")
                cats = {l: {"probability": float(Pm[k, j]), "decision": bool(Dm[k, j]), "threshold": float(t_ml[k][j])}
                        for j, l in enumerate(C.LABELS)}
                dis = bool(db[k]) != bool(Dm[k].any())
                review = bool(bool(warn) or dis or (UNCERTAIN_BAND[0] < float(pb[k]) < UNCERTAIN_BAND[1]))
                res[i] = {"input_status": "ok_with_warnings" if warn else "ok", "input_warnings": warn,
                          "detected_script": {"script": si["script"], "bengali_letter_share": (None if si["bengali_share"] is None else float(si["bengali_share"]))},
                          "binary": {"label": C.BINARY, "probability": float(pb[k]), "decision": bool(db[k]),
                                     "threshold": float(self._bin_threshold(route[k]))},
                          "categories": cats, "binary_category_disagreement": dis,
                          "decision_confidence": "low" if any("English" in w for w in warn) else "normal",
                          "human_review_recommended": review, "model_version": self.version,
                          "calibration_policy": self.post.policy, "advisory_only": True, "policy": POLICY}
        for i, (s, warn, si) in enumerate(checks):
            if res[i] is None:
                res[i] = {"input_status": s, "input_warnings": warn,
                          "detected_script": None if si is None else {"script": si["script"], "bengali_letter_share": (None if si["bengali_share"] is None else float(si["bengali_share"]))},
                          "binary": None, "categories": None, "binary_category_disagreement": None, "decision_confidence": None,
                          "human_review_recommended": True, "model_version": self.version, "calibration_policy": self.post.policy,
                          "advisory_only": True, "policy": POLICY}
        json.dumps(res)                                   # guarantees JSON-serialisable output
        return res[0] if single else res

    def _part(self, route):
        return self.post.parts["all"] if self.post.policy == "K0" else self.post.parts[route]

    def _thresholds(self, routes):
        return [self._part(r).t_ml for r in routes]

    def _bin_threshold(self, route):
        return self._part(route).t_bin
