# 10 — Context index (what an AI assistant should read, and when)

Read in levels. After the initial discovery, read **only what the current task needs**. Do not read every notebook or report in every session.

## Level 1 — every session (short)
1. The root agent instruction file for your tool (`CLAUDE.md`, `AGENTS.md`, `GEMINI.md` or `.github/copilot-instructions.md`).
2. [`README.md`](../README.md).
3. This index.
4. [`PROGRESS.md`](../PROGRESS.md) for the current status. Also read [`DEVELOPMENT_ROADMAP.md`](../DEVELOPMENT_ROADMAP.md) when planning.

## Level 2 — task-relevant
| Task | Read |
|---|---|
| Understanding the project | [01_PROJECT_OVERVIEW.md](01_PROJECT_OVERVIEW.md), [02_RESEARCH_HISTORY.md](02_RESEARCH_HISTORY.md) |
| Calling the models | [04_MODEL_INTEGRATION.md](04_MODEL_INTEGRATION.md), [03_MODEL_ARCHITECTURE.md](03_MODEL_ARCHITECTURE.md) |
| Building features or UI | [06_APPLICATION_REQUIREMENTS.md](06_APPLICATION_REQUIREMENTS.md) |
| Showing results or limitations | [05_RESEARCH_RESULTS.md](05_RESEARCH_RESULTS.md), [research_metrics.json](research_metrics.json), [07_LIMITATIONS_AND_SAFETY.md](07_LIMITATIONS_AND_SAFETY.md) |
| How to work | [08_DEVELOPMENT_WORKFLOW.md](08_DEVELOPMENT_WORKFLOW.md), [09_PROJECT_BOUNDARIES.md](09_PROJECT_BOUNDARIES.md), [`DECISIONS.md`](../DECISIONS.md) |
| Starting fresh | [11_STARTER_PROMPT.md](11_STARTER_PROMPT.md), [`ONBOARDING.md`](../ONBOARDING.md) |

## Level 3 — detailed reference (only when needed)
* [`toxiscan_inference/API_CONTRACT.md`](../toxiscan_inference/API_CONTRACT.md), [`INTEGRATION_GUIDE.md`](../toxiscan_inference/INTEGRATION_GUIDE.md),
  [`MODEL_INVENTORY.md`](../toxiscan_inference/MODEL_INVENTORY.md), and the adapter source `toxiscan_inference/src/toxiscan_handover/service.py`.
* [`docs/INDEX.md`](../docs/INDEX.md): research report, methodology, model cards (`docs/model_cards/`), limitations, licensing, and reproducibility.
* `research/results/` (saved aggregate tables and figures) and `research/reports/`.
* `research/src/`, `research/scripts/` and `research/notebooks/` hold historical research code. **Do not run** the training or evaluation scripts.

## When documents disagree (authority order)
1. The actual code and bundle files in `toxiscan_inference/`. For runtime behaviour, the frozen runtimes win.
2. `toxiscan_inference/API_CONTRACT.md` and `INTEGRATION_GUIDE.md` for the integration interface.
3. Saved results in `research/results/coordinated_final/` and `research/reports/COORDINATED_FINAL_EVALUATION_REPORT.md` for numbers.
4. `docs/` (final consolidated documentation).
5. This `ai_context/` folder, which is a summary. Report any contradiction to the owner rather than guessing.
