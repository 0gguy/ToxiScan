# Decisions

## Approved (owner)
| # | Decision |
|---|---|
| D1 | Final selected candidates: **A = B4cal** (Banglish), **B = R9c** (Bangla), **C = C3aug** (unified). Frozen |
| D2 | Thresholds and calibration are frozen: A 0.5 / 0.25 (Platt); B 0.8 / 0.4 (temperature T 1.9957 / 1.2577); C 0.5 / 0.3 (Platt) |
| D3 | No reselection, retuning or re-evaluation on the held-out test set. The coordinated evaluation ran once and is closed |
| D4 | Fresh-data evaluation closed **without execution**: insufficient class support and AI-assisted labels |
| D5 | Fresh-data labels are AI-assisted (AI draft, teammate review, AI-assisted corrections) and are not independent ground truth |
| D6 | Human linguistic spelling review is **deferred** |
| D7 | One shared GitHub repository: https://github.com/ashrafulomi36-prog/Toxiscan |
| D8 | **Explicit model selection** (A, B or C) by the user or application; no automatic router in the inference package |
| D9 | **GO rule** for all development: read-only discovery, then proposal, explicit GO, bounded change, tests and report |
| D10 | Model B weights are CC BY-NC-SA 4.0: non-commercial use only, with attribution and ShareAlike. No commercial use is claimed |
| D11 | Release scope: `toxiscan_inference/` (all three models A, B and C), `docs/`, `research/` (selected source, sanitised notebooks, aggregate results, selected reports), `ai_context/`, agent files and tracking documents (2026-12-18) |
| D12 | Publish all three frozen models. Model B (R9c) is redistributed for non-commercial academic purposes under CC BY-NC-SA 4.0, with attribution and a changes notice in `toxiscan_inference/LICENSE_NOTICES.md` (2026-12-18) |
| D13 | Only the Model B weights file is stored with Git LFS; every other file is a normal Git object (2026-12-18) |
| D14 | The repository stays **public** (instructor requirement) and the release goes to `main`. No new repository-wide licence is authorised at this time (2026-12-18) |
| D15 | Release published to `main` (2026-12-18) and verified from a fresh clone of the public repository; see `PROGRESS.md` for the evidence and its limits (Python 3.13.1 / Windows 10 / CPU only) |
| D16 | Attribution correction (2026-12-18): the automatically generated AI co-author trailers were removed from the six release commit messages by a one-time, owner-authorised rewrite of `main` (messages only; file trees, authors, dates, models and LFS objects unchanged). Future commits in this project carry no automatic AI co-author trailer. AI assistance is acknowledged in the `README.md` section "AI Assistance", and the research-method disclosures (AI-assisted annotation) are unchanged |

## Proposed (awaiting approval)
| # | Proposal |
|---|---|
| P1 | Suggested application stack: Django with server-rendered templates; no React, FastAPI, Redis, Docker or Celery unless needed |

*(Teammate: record application decisions below, marked Approved or Proposed.)*
