# AGENTS.md — instructions for Codex and compatible coding agents

ToxiScan is an academic (CSE 466) Banglish/Bangla toxic-comment detector. **The ML research and models are complete and frozen.**
The remaining work is a **Django application** that calls `toxiscan_inference/`. It has not been started yet; see `PROGRESS.md`.

**Knowledge base:** start with `ai_context/10_CONTEXT_INDEX.md`, then `README.md` and `PROGRESS.md`. Read other files only as the task needs.

## Workflow (GO rule)
1. Read-only discovery first.
2. Propose the scope, the files and the tests.
3. Wait for an explicit **GO**.
4. Make a bounded change, run the tests and report.
5. Stop before the next phase.

See `ai_context/08_DEVELOPMENT_WORKFLOW.md`.

## Boundaries
* **Frozen:** `toxiscan_inference/src/toxiscan/`, `toxiscan_inference/artifacts/`, thresholds, calibration, label order, `docs/`, `research/`.
  * Do not retrain.
  * Do not re-run any evaluation script.
  * Do not invent results.
* Use `toxiscan_handover.ToxiScanService` as the only model interface. Adapter changes, new dependencies, databases, authentication, external
  APIs, deployment and raw-comment logging need owner approval (`ai_context/09_PROJECT_BOUNDARIES.md`).
* Preserve model behaviour:
  * explicit model choice;
  * no truncation (2,000-character limit: reject or route to human review);
  * unscored results are never "non-toxic";
  * warnings and human review are always shown.

## Tests
Run the application tests for the changed code. If the integration changes, also run `python -I toxiscan_inference/tests/smoke_test.py`
(add `--models A C` without Model B).

## Git and privacy
* No commit or push without approval; stage named files only; no force push or history rewrite.
* Never expose secrets or `.env`.
* Never commit datasets, workbooks or raw comments.
