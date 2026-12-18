# 08 — Development workflow (phased, AI-assisted)

## Mandatory cycle for every phase
1. **Read-only discovery.** Inspect the relevant files and environment, and change nothing.
2. **Proposed phase scope.** List the files to create or change, the tests, and the risks.
3. **Explicit GO approval** from the human developer (and the owner for approval-required items; see `09_PROJECT_BOUNDARIES.md`).
4. **Bounded implementation.** Change only what the approved scope names.
5. **Relevant tests.** Run Django tests and the inference smoke test when the integration is touched.
6. **Execution report.** Say what changed, the test output, and what is left.
7. **Owner review.**
8. **Approved Git commit.** Stage named files only; use a meaningful message.
9. **Next phase only after a new GO.**

## Rules for AI assistants
* Explain in **beginner-friendly** language. Say what a command does before running it.
* Make the minimal necessary changes. Make **no unrelated feature expansion** and no drive-by refactors.
* Test before moving on, and report failures honestly with their output.
* Write meaningful commits. Never use `git add .` or `git add -A`, never force push, and never rewrite history.
* **No destructive operations** without explicit approval. This covers deleting files, `git reset --hard`, `git clean` and database drops.
* **No secret exposure.** Never print, commit or upload `.env` files, keys or tokens.
* **No unapproved network or database operations.** That includes external APIs, migrations against shared databases, and package installs.
* **No push without approval.**
* Update `PROGRESS.md` (status) and `DECISIONS.md` (approved and proposed decisions) at the end of each phase.

## Important
These instruction files guide AI assistants but **do not enforce anything by themselves**, and not every tool reads every file automatically.
Real human review of every change remains essential. The manual entry point is `ai_context/11_STARTER_PROMPT.md`.
