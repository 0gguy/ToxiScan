# Changelog

No release tag has been created.

## [Unreleased] — initial ML research release (committed locally; GitHub publication and remote-clone verification pending when this entry was written)
### Added
* `toxiscan_inference/`: a portable inference package with the three frozen models (A = B4cal, B = R9c with weights in Git LFS, C = C3aug),
  the `ToxiScanService` adapter, its API contract and integration guide, a smoke test, and a new `tests/verify_package.py` checksum verifier.
* `docs/`: consolidated research documentation, model cards and a Bangla viva guide. The release copies include wording corrections
  on multi-label terminology, binary/category disagreement, licensing wording, long-input handling, and use without Model B.
* `research/`: selected research source code and scripts, seven sanitised phase notebooks (outputs stripped), pinned requirements,
  aggregate result tables, figures F01–F10, and three research reports.
* `ai_context/`: the AI developer context system (11 documents and `research_metrics.json`).
* `README.md`, `ONBOARDING.md`, `CLAUDE.md`, `AGENTS.md`, `GEMINI.md`, `.github/copilot-instructions.md`, `DEVELOPMENT_ROADMAP.md`,
  `PROGRESS.md`, `DECISIONS.md`, `.gitignore` and `.gitattributes`.
