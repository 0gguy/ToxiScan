# Changelog

No release tag has been created.

## [Unreleased] — initial ML research release (published to `main` on 2026-12-18; no release tag has been created)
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

### Repository history
The release was published on 2026-12-18 and verified from a fresh clone of the public repository (see `PROGRESS.md`). The six release commits were then rewritten once, changing
**commit messages only**: the automatically generated AI co-author trailers were removed; every file tree, author, committer and date is unchanged, and the Git LFS pointer and object are unchanged.
An "AI Assistance" acknowledgement was added to `README.md`. Current history (oldest first):

| Commit | Subject |
|---|---|
| `831e100f` | Add frozen inference package and Git configuration |
| `d5c24928` | Add BanglaBERT-based Model B (R9c) bundle via Git LFS |
| `d4990a3e` | Add research documentation and reproducibility materials |
| `9add5c46` | Add AI developer context and coding assistant instructions |
| `81d544e0` | Add project README, onboarding and development roadmap |
| `c4de952e` | docs: update release status and record owner decisions |
| `696decac` | docs: acknowledge AI assistance in README |
| (this commit) | docs: finalize verified release and developer handover |

Earlier commit hashes may remain reachable on GitHub for a while. Django development has not started.
