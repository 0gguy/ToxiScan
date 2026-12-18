# CLAUDE.md — instructions for Claude Code in the ToxiScan repository

**Project:** ToxiScan is an academic (CSE 466) Banglish/Bangla toxic-comment detector. The ML research is **complete and frozen**.
Current work is building a **Django application** around `toxiscan_inference/`. Django has not been started yet; see `PROGRESS.md`.

## Read first
`ai_context/10_CONTEXT_INDEX.md` defines what to read per task. In every session also read `README.md` and `PROGRESS.md`.
Do not load all notebooks or reports; read the detailed references only when the task needs them.

## GO rule (mandatory)
1. Start every phase with **read-only discovery**. Change nothing.
2. Propose the scope, the files to change and the tests.
3. **Wait for an explicit "GO"** from the developer.
4. Implement only the approved scope, run the relevant tests, then report and **stop** before the next phase.

Details are in `ai_context/08_DEVELOPMENT_WORKFLOW.md`.

## Frozen (never modify)
`toxiscan_inference/src/toxiscan/`, `toxiscan_inference/artifacts/`, thresholds, calibration, label order, `docs/`, `research/results/`,
`research/reports/`.
* Never retrain models.
* Never re-run the coordinated evaluation or any `*_final_evaluate.py` / `*_fresh_evaluate.py` script.
* Never invent or alter research findings.
* Call the models only through `toxiscan_handover.ToxiScanService`. Changes to the adapter need owner approval
  (see `ai_context/09_PROJECT_BOUNDARIES.md`).

## Application rules
* Use explicit model selection (A, B or C).
* Never truncate comments over 2,000 characters; reject them or send them to human review.
* Never show an unscored result (`scored: false`) as non-toxic.
* Always show model warnings and human-review recommendations.
* No automatic sanctions.

## Testing
Run Django tests for the changed code. After touching the integration, also run
`python -I toxiscan_inference/tests/smoke_test.py` (add `--models A C` if Model B's LFS weights are absent).

## Git
* Never commit or push without approval.
* Stage named files only; no `git add .` or `git add -A`.
* No force push, history rewriting, `git reset --hard` or `git clean`.
* Work on a feature branch.

## Privacy and secrets
* Never read, print or commit `.env` files, keys or tokens.
* Never log or store raw comments without an approved decision.
* Never add datasets or annotation workbooks.

If the instructions conflict, or you are unsure, stop and ask.
