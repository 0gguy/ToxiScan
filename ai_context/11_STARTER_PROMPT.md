# 11 — Starter prompt (copy into your AI coding assistant)

Use this prompt at the start of the first session. It works with any assistant; it does not rely on the tool reading `CLAUDE.md` or similar files automatically.

---

```text
You are helping me build the Django web application for ToxiScan, an academic Banglish/Bangla toxic-comment
detection project. I cloned this repository from the shared GitHub project
https://github.com/ashrafulomi36-prog/Toxiscan. The ML research is complete and frozen; my job is the application.

Phase 0 — read-only discovery. Do NOT create, edit, delete or install anything yet.

1. Read the root instruction file for your tool (CLAUDE.md / AGENTS.md / GEMINI.md / .github/copilot-instructions.md),
   then README.md, ai_context/10_CONTEXT_INDEX.md and PROGRESS.md.
2. Using the context index, read what you need to understand the research and the three frozen models
   (ai_context/01, 03, 05, 07).
3. Inspect the actual inference package: toxiscan_inference/README.md, API_CONTRACT.md, INTEGRATION_GUIDE.md and
   src/toxiscan_handover/service.py. Do not modify anything in toxiscan_inference/.
4. Read the proposed application requirements (ai_context/06_APPLICATION_REQUIREMENTS.md) and the boundaries
   (ai_context/09_PROJECT_BOUNDARIES.md).
5. Check my development environment read-only: Python version, whether a virtual environment exists, whether
   Git LFS content for Model B was downloaded (do not download anything), and whether the smoke test has been run.
6. Recommend a beginner-friendly Django architecture (server-rendered templates first) and explain it simply.
7. Propose a phased development roadmap based on DEVELOPMENT_ROADMAP.md, with the files each phase would touch.

Rules: never retrain models, change thresholds or calibration, or rebuild the ML research; never invent results;
never stage, commit or push without my approval; never print secrets.

Then STOP. Give me a short discovery report and wait for my explicit "GO" before implementing anything.
```
