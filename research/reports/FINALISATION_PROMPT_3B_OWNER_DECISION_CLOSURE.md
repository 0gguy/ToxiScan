# Prompt 3B closure note — owner decision on the fresh-data evaluation

*Added during Finalisation Prompt 4 (2026-12-16). This note **supplements** `reports/FINALISATION_PROMPT_3B_REPORT.md`; that report and the
evidence under `artifacts/finalisation/human_validation/analysis/` (including `OUTPUT_CHECKSUMS.json`) are **unchanged** and remain the
record of the annotation analysis.*

## Status

**ANNOTATION_ANALYSIS_COMPLETE — FRESH EVALUATION NOT EXECUTED: OWNER DECISION**

(The Prompt 3B report closed with "FRESH EVALUATION AWAITING OWNER AUTHORISATION". That authorisation was not given; this note records the owner's decision.)

## Owner decision
The owner decided **not** to execute the proposed fresh-data evaluation. Recorded reasons, from the Prompt 3B evidence:

1. Banglish had enough support only for a **reduced 24-comment exploratory sample** (12 toxic + 12 non-toxic), exactly at the reduced floor.
2. Native-Bangla (9 toxic / 41 non-toxic eligible) and mixed-script (9 toxic / 16 non-toxic eligible) samples did **not** meet the frozen minimum class-support requirement.
3. The labels are **AI-assisted**: AI drafts, reported teammate review of those drafts, then AI-assisted correction drafts that the owner accepted. They are not independent human ground truth.
4. Only one toxicity category (Insult-based) had enough support in the proposed Banglish sample, so category macro-F1 could not be reported.
5. The sample was too small and methodologically limited to justify building another evaluation mechanism within this project's scope.

## What was and was not done
| | |
|---|---|
| Fresh-data model inference | **not executed** (no model scored any fresh comment) |
| Guarded fresh-data evaluator | **not built** |
| Protocol v1.2 addendum | remains **PROPOSED**; **not approved** for inference; no authorisation exists or was prepared |
| Proposed selection files (`selection_proposed/*_PROPOSED.csv`) | preserved as evidence only; not sealed, not used |
| Human linguistic spelling review (279 items) | **deferred**; review inventory preserved |
| Annotation artifacts (original, AI draft, human-reviewed, correction-draft, final workbooks; analysis outputs) | **preserved** unmodified |
| Fresh-data performance results / human-validation findings | **none exist**; none are claimed |

## Consequence for the project's claims
No claim in the final documentation rests on the fresh data. Real-world and native/mixed-script generalisation remain **unvalidated**;
this is listed as a limitation and future work in `docs/final/LIMITATIONS_AND_FUTURE_WORK.md`.
