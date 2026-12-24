# Development roadmap — Django application (proposed)

This is the original plan, kept for history. **Status update (2026-12-24):** the application was implemented locally in one continuous effort rather than strictly phase by phase, and was **not yet committed or pushed**.
Phases 0-5 are implemented locally (see the table below); Phase 6 is partly done; Phase 7 is **not done**. Production deployment is not decided: see `toxiscan_web/DEPLOYMENT_CHECKLIST.md`.
The teammate may revise this roadmap with owner approval.
Each phase follows the GO rule (`ai_context/08_DEVELOPMENT_WORKFLOW.md`).

| Phase | Goal | Done when |
|---|---|---|
| **0. Read-only discovery** | Understand the repository, models, requirements and environment; propose an architecture | Discovery report reviewed; GO for Phase 1 |
| **1. Environment setup and inference verification** | venv, pinned inference dependencies, Git LFS content | `verify_package.py` and `smoke_test.py` pass on the teammate's machine |
| **2. Django backend foundation** | Django project and one app; settings; `ToxiScanService` created once at start-up | `manage.py check` and a basic test pass; `toxiscan_inference/` untouched |
| **3. Core inference integration** | Analysis form → explicit model choice → validation → `predict()` → result view | Tests for each `status`, including unscored and too-long input; no truncation |
| **4. Frontend design and implementation** | Templates and CSS following the UI/UX principles (`ai_context/06_APPLICATION_REQUIREMENTS.md` §E) | Responsive, accessible, warnings and human review visible; design approved |
| **5. Approved secondary features** | Only those approved: compatible-model comparison (Banglish A vs C, Bangla B vs C), batch, results dashboard, model info, spelling demo, glossary | Each feature has tests; numbers come only from `research_metrics.json` |
| **6. Application testing and refinement** | End-to-end checks, error handling, performance with Model B loaded | Test report; known limitations documented |
| **7. Demo and deployment readiness** | Demo script and run instructions; deployment only if approved | Owner sign-off |


## Local status by phase (2026-12-24)
Nothing below is committed, pushed or deployed. "Done locally" means implemented and covered by local tests. Local administrator setup was completed and tested, and a Supabase connection with the migrations was confirmed earlier (owner-reported); a complete Google sign-in has not been verified.

| Phase | Status |
|---|---|
| 0. Read-only discovery | Done (discovery and audit reports were produced) |
| 1. Environment setup and inference verification | Done locally: dedicated virtual environment, package checks and smoke tests for Models A, B and C (Model B needs its Git LFS weights, see `toxiscan_web/README_WEB.md`) |
| 2. Django backend foundation | Done locally: `toxiscan_web/` with three apps (`accounts`, `analyzer`, `insights`) instead of one |
| 3. Core inference integration | Done locally: explicit model choice, validation, every status handled, no truncation |
| 4. Frontend design and implementation | Done locally; checked in a desktop browser only; phone layouts and other browsers untested |
| 5. Approved secondary features | Done locally: batch analysis, per-user history, Data Story (charts from saved research results, including model comparisons), Model Card. A separate spelling demo is **not** implemented. Added by owner decision: Google sign-in, administrator gate, staff dashboard (D17-D28) |
| 6. Application testing and refinement | Partly done: automated tests pass locally on SQLite; real-model tests pass when enabled; **not done:** a complete Google sign-in and callback check, production administrator provisioning, phone layouts |
| 7. Demo and deployment readiness | **Not done.** No hosting decided; see `toxiscan_web/DEPLOYMENT_CHECKLIST.md` for the open decisions and blockers |
