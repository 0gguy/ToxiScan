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

## Proposed (awaiting owner approval)
| # | Proposal |
|---|---|
| P1 | Release scope: `toxiscan_inference/` (all three models), `docs/`, `research/` (selected source, sanitised notebooks, aggregate results, selected reports), `ai_context/`, agent files, tracking documents |
| P2 | Store only the Model B weights file with Git LFS. Every other file is a normal Git object |
| P3 | Include Model B's weights in the **public** repository. This needs the owner's explicit redistribution decision under CC BY-NC-SA 4.0 |
| P4 | No project licence is assigned for now (see `docs/LICENSING_AND_DATA_USAGE.md`). Choosing one is an owner decision |
| P5 | Suggested application stack: Django with server-rendered templates; no React, FastAPI, Redis, Docker or Celery unless needed |

*(Teammate: record application decisions below, marked Approved or Proposed.)*
