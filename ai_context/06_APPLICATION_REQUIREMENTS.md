# 06 — Proposed application requirements (Django)

Status: **proposed**. The teammate refines the scope in Phase 0 discovery, and the owner approves it. Nothing here is implemented yet.

## A. Core MVP (confirmed requirements)
1. **Single-comment analysis.** A text box (up to 2,000 characters, with a live counter) and a submit button.
2. **Explicit model choice** of A, B or C, with a short note on which script each supports. There is no hidden automatic routing.
3. **Input validation in the form:** empty input, over-length input (**reject or route to human review; never truncate**), and a script hint.
4. **Binary result:** Toxic or Not toxic, shown with the calibrated probability and the model's threshold.
5. **Nine category results** in the fixed order, each with its probability bar, threshold marker and decision.
6. **Probability visualisation** that is calibrated and honest. Bars run from 0 to 1, and the threshold is visible.
   Do not show a percentage "confidence" that suggests certainty.
7. **Model warnings** (`warnings.model`), shown verbatim.
8. **Human-review recommendation** (`human_review.recommended` and its reasons), clearly visible.
9. **Safe error handling.** A generic user message; details only in the server log, which must not include the raw comment.
10. **Unscored inputs** (`scored: false`) are shown as "Not analysed: <reason>". They are **never** shown as non-toxic.

## B. Recommended secondary features (only if approved)
* **Side-by-side comparison of compatible models only:**
  * **Banglish:** Model A versus Model C.
  * **Bangla:** Model B versus Model C.
  * Mixed-script and unsupported-script comparisons are **not** benchmark evidence; label them as such or do not offer them.
* **Batch analysis.** A small list or upload of comments; show `status` for each row.
* **Research results dashboard,** built from `ai_context/research_metrics.json`, with labelled sources. Never show invented or recomputed numbers.
* **Model information page,** using `svc.model_info()` and the model cards.
* **Spelling-variation demonstration.** The user edits the spelling and sees the change in the output. Label it as an illustration, not an evaluation.
* **Glossary or tooltips** for macro-F1, probability, threshold, calibration, multi-label and human review.

## C. The application must not
* retrain models, modify calibration or change thresholds;
* invent or alter model performance;
* silently truncate comments;
* display an unscored result as non-toxic;
* automatically ban or remove users, or take any automatic sanction, based solely on model output;
* log or store raw comments without an approved privacy decision.

## D. Suggested architecture (beginner-friendly; alternatives may be proposed in discovery)
* **Django with server-rendered templates** (Django Template Language), plain CSS, and a little vanilla JavaScript (character counter, collapsible details).
* One Django app (for example `moderation/`). Create the `ToxiScanService` once, for example in `AppConfig.ready()` or as a module-level singleton.
* Use Django forms for validation and the default SQLite database **only if** storage is approved. The MVP needs no database writes.
* Do **not** introduce React, FastAPI, Redis, Docker, Celery or other infrastructure unless the owner approves a real need.
* Place `manage.py` and the Django project at the repository root, or in a new folder, **without moving or editing `toxiscan_inference/`**.

## E. UI/UX principles
* Present the app as a professional academic research prototype. Use a calm visual identity and no marketing claims.
* Leave adequate breathing space, avoid feature congestion, and keep one main task per page.
* Use clear, consistent navigation (for example Analyse · Compare · Results · About the models).
* Keep the visual identity consistent across pages, with one accent colour and a readable type scale.
* Use a responsive layout that works on mobile and desktop.
* Ensure accessible colour contrast (WCAG AA). Never rely on colour alone: pair red/green with text or icons.
* Use smooth but restrained transitions, and respect `prefers-reduced-motion`.
* Clearly separate **model decisions**, **per-comment probabilities** and **benchmark metrics**. Use different labels and different screen areas.
* Explain technical terms in context.
* Make warnings and human-review indicators clear and impossible to miss.
* Make no misleading confidence claims. State that "Advisory only — a human moderator decides".
* The final visual design is **not** chosen here. The teammate proposes it in Phase 4.
