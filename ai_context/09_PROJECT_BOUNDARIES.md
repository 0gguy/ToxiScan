# 09 — Project boundaries

## Frozen components (never change)
* Selected model artifacts: everything under `toxiscan_inference/artifacts/`.
* Frozen runtime behaviour: everything under `toxiscan_inference/src/toxiscan/`.
* Calibration (`calibration.json`) and thresholds (`thresholds.json`). The runtimes refuse modified bundles.
* Label order (`CATEGORY_ORDER`, `artifacts/data/label_definitions.json`).
* Authoritative research findings (`docs/`, `research/results/`, `research/reports/`).
* Completed evaluation evidence. The coordinated evaluation must **never be re-run**, and models are **never retrained** in this repository.

## Editable application components
* Django source code (project, apps, `manage.py`).
* Templates, CSS and JavaScript, plus static assets.
* Application-level input validation, before the model is called.
* Presentation and UI logic, including how results are displayed (within the rules in `06_APPLICATION_REQUIREMENTS.md`).
* Application-specific tests.
* Development documentation (`PROGRESS.md`, `DECISIONS.md`, `DEVELOPMENT_ROADMAP.md`, the application README sections).

## Approval-required changes (ask the owner first)
* Inference adapter behaviour (`toxiscan_inference/src/toxiscan_handover/`).
* New dependencies.
* Introducing a database.
* Authentication.
* External APIs.
* Deployment configuration.
* **Logging or storing raw comments.**
* Model routing, such as any automatic model selection.
* Model replacement.
* Any research claim or number shown to users.
* GitHub release decisions (pushes, visibility, licences, Model B redistribution).

The application developer may never silently change scientific results, thresholds or what a model output means.
