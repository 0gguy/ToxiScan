# ToxiScan — Banglish Toxicity and Hate Speech Detector

**Testing how spelling variation affects comment moderation.** An academic research prototype for CSE 466 (Python Based Project
Development), East Delta University, Bangladesh. It detects toxic comments written in **Banglish** (Bangla in Latin letters) and
**Bangla** (Bengali script), and predicts nine toxicity categories.

Repository: https://github.com/0gguy/ToxiScan

> **Status:** the ML research is complete and frozen, and the portable inference package is verified. The **Django web application
> (`toxiscan_web/`) is implemented and tested locally but not yet committed to this repository, not deployed, and not production-ready.**
> Local administrator setup is done and tested, and a Supabase connection with the migrations was confirmed earlier (owner-reported). A complete Google sign-in and callback has **not** been verified yet (the login page and button work).
> Outputs are advisory: a human moderator must make every moderation decision.

The project has two parts that are documented separately:
* **Research and ML pipeline** (frozen): `research/`, `docs/`, `toxiscan_inference/`. This README and `docs/` describe it.
* **Django web application** (built on top of the frozen models): `toxiscan_web/`. Start with
  [`toxiscan_web/README_WEB.md`](toxiscan_web/README_WEB.md); the steps only you can do are in [`toxiscan_web/MANUAL_SETUP.md`](toxiscan_web/MANUAL_SETUP.md).

## 1. Research objective
To compare a Banglish specialist, a Bangla specialist and one unified model on the same held-out comment pairs, and to measure how
synthetic spelling variation (spelling variants and typing noise) changes their decisions.

## 2. Architecture
```
comment text ──► Django application (toxiscan_web/) ──► toxiscan_handover.ToxiScanService(model_id = "A" | "B" | "C")
                                                         │  frozen runtimes (input checks, features, calibration, thresholds)
                                                         ▼
                      JSON result: status · binary decision + probability · 9 categories · warnings · human-review recommendation
                                                         │
                  guests: result shown only  ·  signed-in users: result also saved to their own history (PostgreSQL)
```
The caller always chooses the model explicitly. There is no automatic script router. The web application never changes the models,
thresholds or calibration; it calls the frozen package only through `ToxiScanService`.

## 3. The three selected models
| ID | Candidate | Input script | Method | Size |
|---|---|---|---|---|
| A | B4cal | Banglish | word + character TF-IDF, calibrated linear SVM | ≈ 4 MiB |
| B | R9c | Bangla | fine-tuned BanglaBERT, temperature-calibrated | ≈ 421 MiB (weights in Git LFS); **CC BY-NC-SA 4.0** |
| C | C3aug | Banglish and Bangla | TF-IDF logistic regression with spelling augmentation | ≈ 20 MiB |

Each model predicts a **binary** toxic/non-toxic decision and nine non-mutually-exclusive toxicity categories, with separate category
predictions: Vulgar, Religious-Hostility, Troll, Insult, Loathe, Threat, Race, Sexual and Political-Chaos. The binary output is learned
separately, so it can disagree with the categories.

## 4. Verified evaluation results
Clean held-out test set (1,534 comment pairs, coordinated run `COORD-20261213-03`; macro-F1, which is **not accuracy**):

| Model, script | Binary macro-F1 | Multi-label macro-F1 |
|---|---:|---:|
| A — Banglish | 0.9518 | 0.6532 |
| B — Bangla | 0.9641 | 0.6991 |
| C — Banglish | 0.9563 | 0.6628 |
| C — Bangla | 0.9570 | 0.6635 |

* On Bangla, Model B is significantly better than C (ML-F1 difference −0.036, Holm p = 0.006).
* On Banglish, C is not significantly different from A (+0.010, p = 0.468).
* Model C gives the same binary decision on both scripts of a pair in 97.6% of cases.
* External datasets show much lower scores and heavy over-flagging.

Details: [`ai_context/05_RESEARCH_RESULTS.md`](ai_context/05_RESEARCH_RESULTS.md), [`docs/RESEARCH_REPORT.md`](docs/RESEARCH_REPORT.md).

## 5. Repository structure
```
README.md, ONBOARDING.md            start here
CLAUDE.md, AGENTS.md, GEMINI.md,    AI coding-assistant instructions (all point to ai_context/)
.github/copilot-instructions.md
ai_context/                         AI developer context system (01–11 + research_metrics.json)
toxiscan_inference/                 frozen models + ToxiScanService adapter (do not modify)
toxiscan_web/                       Django web application: apps accounts, analyzer, insights; config/, templates/, static/
docs/                               consolidated research documentation and model cards
research/                           selected research code, sanitised notebooks, aggregate results, reports
DEVELOPMENT_ROADMAP.md, PROGRESS.md, DECISIONS.md, CHANGELOG.md
```
The Django project lives in `toxiscan_web/` (`manage.py`, the apps `accounts`, `analyzer` and `insights`, templates and static files) and does not change `toxiscan_inference/`.

## 6. Getting started
### Requirements
* **Python 3.13** (verified only with 3.13.1 on Windows 10, CPU).
* **Git LFS**, needed for Model B's weights file (440,161,832 bytes). Install it from https://git-lfs.com, then run `git lfs install`.

### Clone
```bash
git clone https://github.com/0gguy/ToxiScan.git
cd ToxiScan
```
**Model B weights:** they are stored with Git LFS. When last checked, the Git LFS object was **not available** on `https://github.com/0gguy/ToxiScan`
(the download returned 404), and this has not been re-checked since. The earlier release repository `https://github.com/ashrafulomi36-prog/Toxiscan`
holds them. Without the weights, Models A and C work and Model B stays off (see "Install" and `TOXISCAN_MODELS` in the web application setup).
To skip Model B's download, see [`ONBOARDING.md`](ONBOARDING.md) (`GIT_LFS_SKIP_SMUDGE=1`, later `git lfs pull`).

### Install (inference package only)
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; macOS/Linux: source .venv/bin/activate
pip install -r toxiscan_inference/requirements-inference.txt
```
For the web application, install `toxiscan_web/requirements.txt` instead (it includes the inference requirements); see
[`toxiscan_web/README_WEB.md`](toxiscan_web/README_WEB.md).

### Smoke test (invented strings only; not an evaluation)
```bash
python -I toxiscan_inference/tests/verify_package.py      # checksums;      add --models A C without Model B
python -I toxiscan_inference/tests/smoke_test.py          # loads models;   add --models A C without Model B
```

### Minimal inference example
```python
import sys; sys.path.insert(0, "toxiscan_inference/src")     # use an absolute path in an application
from toxiscan_handover import ToxiScanService
svc = ToxiScanService(models=("A", "C"))                       # load once per process
r = svc.predict("an invented example comment", model_id="C")
if not r["scored"]:
    print("Not analysed:", r["status"])                       # never treat as non-toxic
else:
    print(r["binary"], r["warnings"]["model"], r["human_review"])
```
Full interface: [`toxiscan_inference/API_CONTRACT.md`](toxiscan_inference/API_CONTRACT.md) and
[`INTEGRATION_GUIDE.md`](toxiscan_inference/INTEGRATION_GUIDE.md).

## 7. Web application (Django)
The application in `toxiscan_web/` offers single-text analysis with an explicit model choice, per-user history, CSV batch analysis, a Data Story
with charts built from the saved research results, and a Model Card. Who can do what:

| Role | Can | Cannot |
|---|---|---|
| **Guest** (not signed in) | Analyse one text with Model A, B or C and see the real result. Read the Data Story and Model Card. | Nothing is saved. No history, saved details, batch analysis or downloads, and no staff or admin pages. |
| **Signed-in user** (Google) | Everything a guest can. Results are saved under their own account. See and open **only their own** history. Batch analysis and downloads. | Another user's records, or any administrator page. |
| **Administrator** | A separate staff sign-in plus a server-side access code, then `/staff/` and `/admin/`. Administrators can read stored prediction text and account information. | Becoming an administrator through Google. |

* Setup, commands and tests: [`toxiscan_web/README_WEB.md`](toxiscan_web/README_WEB.md).
* What needs your credentials (Supabase, Google, administrator account and code): [`toxiscan_web/MANUAL_SETUP.md`](toxiscan_web/MANUAL_SETUP.md).
* Before any real deployment: [`toxiscan_web/DEPLOYMENT_CHECKLIST.md`](toxiscan_web/DEPLOYMENT_CHECKLIST.md) (unresolved decisions and blockers are listed there).
* Older material: `ONBOARDING.md` (original teammate setup) and `DEVELOPMENT_ROADMAP.md` (original plan, with its status updated).

## 8. AI coding assistants
Assistants should begin at [`ai_context/10_CONTEXT_INDEX.md`](ai_context/10_CONTEXT_INDEX.md). The tool-independent entry point is
[`ai_context/11_STARTER_PROMPT.md`](ai_context/11_STARTER_PROMPT.md). All development follows the **GO rule**: read-only discovery,
proposal, explicit approval, bounded change, tests and report.

## 9. Research documentation
[`docs/INDEX.md`](docs/INDEX.md) lists the research report, technical methodology, model comparison, results, model cards, limitations,
reproducibility, licensing and the Bangla viva guide. For research code and saved results, see [`research/README.md`](research/README.md).

## 10. Limitations
* This is a research prototype, **not production-ready**. The web application stores submitted text for signed-in users (and administrators can read it); see `toxiscan_web/README_WEB.md`.
* The Bangla training text is a transliteration of the Banglish comments.
* Spelling perturbations are synthetic and were not validated by a linguist.
* The fresh-data evaluation was **not executed**, so real-world generalisation is unvalidated.
* High false-positive rates on external data.
* Weak Troll and Loathe categories.
* Model A scores non-Banglish text with only a warning.
* Inputs over 2,000 characters are refused and must not be truncated.

See [`ai_context/07_LIMITATIONS_AND_SAFETY.md`](ai_context/07_LIMITATIONS_AND_SAFETY.md).

## 11. Licensing
* **No licence has been chosen for this repository yet.** Until one is added, default copyright applies.
* **Model B's weights are CC BY-NC-SA 4.0**, derived from `csebuetnlp/banglabert`: non-commercial use only, attribution required,
  ShareAlike for derivatives.
  * Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
    ([legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode)).
  * Upstream model: [`csebuetnlp/banglabert`](https://huggingface.co/csebuetnlp/banglabert).
  * Attribution, the changes made, and the no-endorsement statement: [`toxiscan_inference/LICENSE_NOTICES.md`](toxiscan_inference/LICENSE_NOTICES.md).
* Models A and C use no third-party pretrained weights. That removes the non-commercial pretrained-weight restriction, but it does not
  establish redistribution or commercial rights.
* The training corpus is CC BY 4.0.

See [`docs/LICENSING_AND_DATA_USAGE.md`](docs/LICENSING_AND_DATA_USAGE.md) and
[`toxiscan_inference/LICENSE_NOTICES.md`](toxiscan_inference/LICENSE_NOTICES.md).

## 12. Data availability
No dataset, annotation workbook or per-comment prediction is included. The ToxiScan corpus is available from Mendeley Data
(DOI 10.17632/23dp3t88vk.1, CC BY 4.0). The fresh-data annotations are not published.

## 13. Current status
| Component | Status |
|---|---|
| ML research, model selection, coordinated evaluation | complete |
| Documentation and portable inference package | complete |
| Fresh-data evaluation | not executed (owner decision) |
| Django web application (`toxiscan_web/`) | implemented and tested locally; local administrator setup done; Supabase connection and migrations owner-reported as successful; **a complete Google sign-in is not yet verified; not committed or deployed** |
| Production deployment | **not decided**; blockers in [`toxiscan_web/DEPLOYMENT_CHECKLIST.md`](toxiscan_web/DEPLOYMENT_CHECKLIST.md) |

See [`PROGRESS.md`](PROGRESS.md).

## 14. Acknowledgements

### AI Assistance

Claude Code was used as an AI-assisted development tool for implementation, debugging, documentation and Git workflow. The project owner reviewed and approved the work, and AI assistance does not replace human review.

AI assistance in the research itself is disclosed separately and is unchanged: the fresh-data annotations were AI-drafted, reported as reviewed by a teammate, then AI-assisted-corrected and accepted by the project owner, so they are not independent human ground truth, and the fresh-data evaluation was not executed (see [`docs/LIMITATIONS_AND_FUTURE_WORK.md`](docs/LIMITATIONS_AND_FUTURE_WORK.md) and [`research/reports/FINALISATION_PROMPT_3B_OWNER_DECISION_CLOSURE.md`](research/reports/FINALISATION_PROMPT_3B_OWNER_DECISION_CLOSURE.md)). The AI-assistant instruction files (`CLAUDE.md`, `AGENTS.md`, `GEMINI.md`, `.github/copilot-instructions.md`) and the `ai_context/` folder are part of the development workflow for the project teammate. Third-party attribution (for example BanglaBERT for Model B) is in [`toxiscan_inference/LICENSE_NOTICES.md`](toxiscan_inference/LICENSE_NOTICES.md).
