# GitHub Copilot instructions — ToxiScan

ToxiScan is an academic (CSE 466) Banglish/Bangla toxic-comment detector. The ML models are complete and **frozen**.
New work is a Django application (not started; see `PROGRESS.md`). The project knowledge base is `ai_context/`; start at
`ai_context/10_CONTEXT_INDEX.md`.

* Work in phases:
  1. Read-only discovery.
  2. Proposed scope.
  3. Explicit GO from the developer.
  4. Bounded change and tests.
  5. Stop.
* Never edit `toxiscan_inference/src/toxiscan/`, `toxiscan_inference/artifacts/`, thresholds, calibration, label order, `docs/` or `research/`.
  Never retrain models, re-run evaluations or invent research numbers.
* Call models only via `toxiscan_handover.ToxiScanService` (see `toxiscan_inference/API_CONTRACT.md`). `model_id` is always explicit.
* Behaviour to preserve:
  * reject or route to human review any comment over 2,000 characters (no truncation);
  * never present `scored: false` as non-toxic;
  * always show `warnings.model` and `human_review`.
* Adapter changes, new dependencies, databases, authentication, external APIs, deployment and raw-comment logging need owner approval.
* Suggest tests with code. No secrets in code; never reference `.env` values. No datasets or raw comments in the repository.
* Git: commits and pushes only with approval; no force push.
