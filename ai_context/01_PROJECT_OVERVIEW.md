# 01 — Project overview

## Title and academic context
**ToxiScan — Banglish Toxicity and Hate Speech Detector: Testing How Spelling Variation Affects Comment Moderation.**
Course project for CSE 466 (Python Based Project Development), East Delta University, Bangladesh.
ML research owner: Masnoon Mohammad Tahseen Islam. The application (Django) is developed by a teammate.
This document does not list other team members or instructor details; see the project's own records for those.

## Research problem
Social-media comments from Bangladesh are written in two scripts:

* **Banglish**: Bangla written in Latin letters (romanised), with no standard spelling (`valo`, `bhalo` and `balo` can all mean "good").
* **Bangla**: Bangla written in the Bengali script (বাংলা).
* **Mixed-script**: one comment that combines both scripts (and sometimes English). The research has only constructed diagnostics for this case, with no benchmark.

Moderation tools trained on one spelling often fail on another. The project asks two questions. How well can classical and neural models
detect toxic comments in each script? And how much does realistic spelling variation hurt them?

## What the models predict
* **Binary toxicity detection:** is the comment toxic (yes/no)? It comes with a calibrated probability and a frozen threshold.
* **Multi-label toxicity classification:** nine non-mutually-exclusive toxicity categories, each with a separate category prediction.
  A comment may have zero, one or several categories. Category probabilities are separate per-category outputs; they are **not a
  softmax** and need **not sum to one**.
* **The nine categories, in fixed order:** Vulgar-based, Religious-Hostility, Troll-based, Insult-based, Loathe-based, Threat-based,
  Race-based, Sexual-based, Political-Chaos.
* In the **dataset**, a comment is toxic if at least one category is positive. The **exported models** predict the binary output and
  the categories through separately learned outputs, so a model's binary decision and its category decisions **can disagree**
  (the response marks this as `extras.binary_category_disagreement`, and review is recommended).

## Why spelling variation matters
The same Banglish word appears in many spellings, and users drop vowels, merge words and make typing errors. A model that memorised
one spelling may miss toxic content, or flag benign content, when the spelling changes. The study measured this with **synthetic**
spelling perturbations. These perturbations were not validated by a linguist.

## Three selected (frozen) models
| ID | Candidate | Script | One-line description |
|---|---|---|---|
| A | B4cal | Banglish | word + character TF-IDF, calibrated linear SVM |
| B | R9c | Bangla | fine-tuned BanglaBERT (transformer), temperature-calibrated |
| C | C3aug | Banglish **and** Bangla | one TF-IDF logistic-regression model trained with spelling augmentation |

## Current status (December 2026)
* **ML research: complete.** Models selected and frozen; one coordinated held-out evaluation completed; documentation and a
  portable inference package prepared.
* **Fresh-data evaluation: not executed (owner decision).** Human linguistic spelling review: deferred.
* **GitHub release:** prepared, committed and verified locally. The owner approved publishing all three models to `main`; GitHub publication and remote-clone verification were pending when this file was committed. See `PROGRESS.md` for the current status.
* **Django application: not started** in this repository. That is the next phase.

## Responsibilities
| ML research owner | Application developer (teammate) |
|---|---|
| Owns the models, thresholds, calibration, research claims and documentation | Builds the Django application around `toxiscan_inference/` |
| Approves any change to the inference package, model routing or research text | Proposes architecture and phases; implements only after GO |
| Approves releases, pushes and licence decisions | Writes application tests; keeps `PROGRESS.md` and `DECISIONS.md` current |
