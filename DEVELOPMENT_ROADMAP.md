# Development roadmap — Django application (proposed)

Status of every phase: **not started**. The teammate may revise this roadmap after Phase 0, with owner approval.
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
