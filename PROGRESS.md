# Progress

| Area | Status |
|---|---|
| ML research (datasets, cleaning, shared split, models A/B/C) | **Complete.** Selected and frozen: A = B4cal, B = R9c, C = C3aug |
| Coordinated held-out evaluation (`COORD-20261213-03`) | **Complete, run exactly once.** Must not be re-run |
| External evaluation | **Complete** (exploratory) |
| Fresh-data annotation analysis | **Complete** (AI-assisted labels; insufficient class support) |
| Fresh-data model evaluation | **Not executed** (owner decision) |
| Human linguistic spelling review | **Deferred** |
| Consolidated documentation (`docs/`) | **Complete** |
| Portable inference package (`toxiscan_inference/`) | **Complete and verified** locally (Python 3.13.1, Windows 10, CPU) |
| GitHub release | **Published** to `main` of https://github.com/ashrafulomi36-prog/Toxiscan (public), all three models, Model B under CC BY-NC-SA 4.0 for non-commercial academic use, weights stored with Git LFS. **Verified from a fresh clone of the public GitHub URL** (2026-12-18): Model B's real 440,161,832-byte weights downloaded through Git LFS, package checksums OK for all models and for A and C, smoke tests 85/85 (all models) and 58/58 (A and C), README example OK. That clone was made before a message-only history correction (below); afterwards the remote HEAD, commit messages, README and unchanged LFS pointer and object were re-verified, but the full fresh-clone run was not repeated. Only Python 3.13.1 / Windows 10 / CPU was tested |
| Git history | **Corrected once, message-only.** The automatic AI co-author trailers were removed from the six release commits (every file tree, author, committer and date unchanged); a README "AI Assistance" acknowledgement was added in a following commit. Earlier commit hashes may remain reachable on GitHub for a while |
| Django application (`toxiscan_web/`) | **Implemented locally; not yet committed or deployed.** Apps `accounts` (Google sign-in, roles, administrator gate, staff dashboard), `analyzer` (single analysis for everyone, stored predictions and history and batch analysis for signed-in users) and `insights` (Data Story, Model Card). Guest single-text analysis stores nothing (D25). Last full default test run: 252 tests passed, 19 skipped (opt-in real-model tests); the real-model run with Models A, B and C passed except for one settings test that was then fixed and re-run separately, and the whole real-model suite was not repeated after that fix. Tests use local SQLite only (D26). Earlier in the project (owner-reported, not re-verified during the documentation phase): a Supabase connection succeeded, the migrations were applied (23 tables), and temporary test databases were cleaned up with a later query finding none. Local administrator setup is complete and was tested (superuser, access-code gate, `/staff/` and `/admin/` working locally). The Google sign-in page and button work. **Not yet verified:** a complete Google sign-in and callback; production administrator provisioning and production secrets; any deployment |
| Production deployment | **Not decided and not ready.** Blockers and open decisions: `toxiscan_web/DEPLOYMENT_CHECKLIST.md` |
| Documentation (final phase) | README, web README, manual setup, deployment checklist, roadmap, onboarding, changelog and decisions synchronised with the implementation (D25-D28) |

## Log
* 2026-12-18: ML release published to GitHub `main` and verified from a fresh GitHub clone; history then corrected once (message-only, trees unchanged) and re-verified. (Django development had not started at that point.)
* 2026-12-24: Django web application implemented locally (accounts, analyzer, insights; Google sign-in, administrator gate, history, batches, Data Story, Model Card); Model C working-directory fix; guest single-text analysis without persistence; tests made SQLite-only; documentation synchronised. Nothing committed or pushed from this work; canonical repository recorded as `0gguy/ToxiScan` (D27).
* *(Teammate: add one dated line per completed phase.)*
