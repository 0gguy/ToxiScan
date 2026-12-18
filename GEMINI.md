# GEMINI.md — instructions for Gemini CLI

ToxiScan is an academic (CSE 466) Banglish/Bangla toxic-comment detector. The ML models are **complete and frozen**.
The next step is a **Django application** (not started; see `PROGRESS.md`).

* **Context:** read `ai_context/10_CONTEXT_INDEX.md` first, then `README.md` and `PROGRESS.md`. Load other files only when the task needs them.
* **GO rule:**
  1. Read-only discovery.
  2. Proposed scope.
  3. Explicit "GO".
  4. Bounded implementation and tests.
  5. Report, then stop.

  (`ai_context/08_DEVELOPMENT_WORKFLOW.md`)
* **Frozen:** `toxiscan_inference/src/toxiscan/`, `toxiscan_inference/artifacts/`, thresholds, calibration, label order, `docs/`, `research/`.
  Never retrain, re-run evaluations or invent findings. Use only `toxiscan_handover.ToxiScanService`.
* **Approval needed:** adapter changes, dependencies, databases, authentication, external APIs, deployment, raw-comment logging
  (`ai_context/09_PROJECT_BOUNDARIES.md`).
* **Behaviour to preserve:**
  * explicit model A/B/C choice;
  * no truncation over 2,000 characters;
  * unscored results are never "non-toxic";
  * warnings and human review are always visible.
* **Tests:** application tests; `python -I toxiscan_inference/tests/smoke_test.py` after integration changes (`--models A C` without Model B).
* **Git:** no commit or push without approval; stage named files only; no force push or history rewrite.
* **Privacy:** never read or print `.env` or secrets; never commit datasets or raw comments.
