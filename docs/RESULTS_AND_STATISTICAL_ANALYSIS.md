# Results and statistical analysis — reference annex

> **Repository note.** These documents were written in the research workspace. In this repository, `CF/` = `research/results/coordinated_final/`, `CR/` = `research/results/coordinated_reporting/`, `docs/final/` = `docs/`, `handover/toxiscan_inference/` = `toxiscan_inference/`. Other `artifacts/…` and `reports/…` paths refer to the **owner's local research archive** and are intentionally not included here (see `research/README.md`).

The narrative and headline tables are in [RESEARCH_REPORT.md](RESEARCH_REPORT.md) §8–§10. This annex lists **where the complete saved tables are**, restates the statistical conventions, and clarifies comparison status. No result here was regenerated; all numbers come from saved outputs of run `COORD-20261213-03` (`artifacts/finalisation/coordinated_final/`, "CF") and its derived tables (`artifacts/finalisation/coordinated_reporting/tables`, "CR/tables").

## 1. Where each result lives
| Result | Authoritative file | Derived table / figure |
|---|---|---|
| Clean metrics for all 12 systems × script (accuracy, precision, recall, FPR/FNR, F1, ECE, Brier, nine per-category F1/precision/recall/support) | `CF/clean_metrics.csv` | [T01](../research/results/coordinated_reporting/tables/T01_clean_performance_all.md), [T03](../research/results/coordinated_reporting/tables/T03_selected_systems_clean.md), [T04](../research/results/coordinated_reporting/tables/T04_per_category_f1.md), [F01](../research/results/coordinated_reporting/figures/F01_selected_clean_by_script.png), [F05](../research/results/coordinated_reporting/figures/F05_per_category_f1.png) |
| Balanced / worst-script / gap summaries | `CF/clean_metrics.csv` (`SUMMARY_*` rows) | [T02](../research/results/coordinated_reporting/tables/T02_script_summary_balanced_worst_gap.md) |
| Robustness (clean vs perturbed, severities, families) | `CF/robustness_metrics.csv` | [T05](../research/results/coordinated_reporting/tables/T05_robustness_core.md), [T08](../research/results/coordinated_reporting/tables/T08_perturbation_family_s2.md), [T09](../research/results/coordinated_reporting/tables/T09_R_bal_point_estimates.md), [F03](../research/results/coordinated_reporting/figures/F03_robustness_by_severity.png), [F04](../research/results/coordinated_reporting/figures/F04_perturbed_vs_degradation.png) |
| Normalisation recovery | `CF/robustness_metrics.csv` | [T06](../research/results/coordinated_reporting/tables/T06_normalisation_recovery.md) |
| Unicode / formatting | `CF/robustness_metrics.csv` | [T07](../research/results/coordinated_reporting/tables/T07_unicode_formatting_diagnostics.md) |
| Primary family P1–P6 (Holm) | `CF/comparisons_primary.csv` | [T10](../research/results/coordinated_reporting/tables/T10_primary_family_holm.md), [F08](../research/results/coordinated_reporting/figures/F08_comparisons_forest.png) |
| Secondary family S1–S5 (Holm) | `CF/comparisons_secondary.csv` | [T11](../research/results/coordinated_reporting/tables/T11_secondary_family_holm.md) |
| Descriptive comparisons (no decisions) | `CF/comparisons_descriptive.csv` | [T12](../research/results/coordinated_reporting/tables/T12_descriptive_intervals_only.md) |
| Cross-script consistency | `CF/consistency_metrics.csv` | [T13](../research/results/coordinated_reporting/tables/T13_cross_script_consistency.md), [F06](../research/results/coordinated_reporting/figures/F06_cross_script_consistency.png) |
| Long-input sensitivity | `CF/long_input_metrics.csv` | [T14](../research/results/coordinated_reporting/tables/T14_long_input_sensitivity.md) |
| Calibration | `CF/clean_metrics.csv` (ECE, Brier) | [F07](../research/results/coordinated_reporting/figures/F07_calibration_ece.png) |
| External results and overlaps | `CF/external_results.csv`, `CF/external/*.csv`, `CF/external_boc_heldout_overlap.csv` | [T15](../research/results/coordinated_reporting/tables/T15_external_results.md), [T15b](../research/results/coordinated_reporting/tables/T15b_external_overlap.md), [T15c](../research/results/coordinated_reporting/tables/T15c_boc_paired.md), [F09](../research/results/coordinated_reporting/figures/F09_external_binary.png) |
| Development vs held-out | validation tables of each model | [T16](../research/results/coordinated_reporting/tables/T16_dev_vs_test.md), [F02](../research/results/coordinated_reporting/figures/F02_dev_vs_test.png) |
| Performance vs documented latency | export measurements (earlier phases) | [T17](../research/results/coordinated_reporting/tables/T17_performance_vs_documented_latency.md), [F10](../research/results/coordinated_reporting/figures/F10_performance_vs_latency.png) |

## 2. Conventions
- **Unit of analysis:** the 1,534 test *pairs*. Both script versions of a pair stay together in every bootstrap (they are not independent). Model A is scored on the Banglish version, Model B on the Bangla version, Model C on both.
- **Intervals:** 95% percentile intervals from a pair-cluster bootstrap with 2,000 resamples (seed 42). A source-row-block interval is also reported as a sensitivity analysis (it treats contiguous original-row blocks as clusters; blocks are *not* verified independent sources).
- **Multiplicity:** Holm correction within each *declared family* (primary P1–P6; secondary S1–S5). Descriptive comparisons carry no p-values for decision and are not used to change any candidate. An unadjusted interval is flagged as such (P3's CI).
- **Significant ≠ important; non-significant ≠ equivalent.** No equivalence margin was predeclared. Statements such as "numerically ahead" mean only the point estimate.
- **Not in the intervals:** neural training-seed variance (development seed differences of 0.01–0.015 ML-F1 were observed), validation-reuse optimism, source/time shift.

## 3. Status of each comparison
| Class | Items | Used for |
|---|---|---|
| Primary (frozen before Model B/C scoring) | P1–P6 | the project's headline statistical statements |
| Secondary | S1–S5 | supporting evidence (S4: C3aug degrades less on Banglish TYP-S2, Holm p = 0.03; S1–S3 binary differences not significant) |
| Descriptive | D1… (e.g. D2: R9 vs C3aug, +0.024 balanced ML-F1) | reported, **not acted on** |
| Exploratory external | BOC, TB-OLID, Mendeley | different label definitions; Mendeley not independent; unpaired for B4cal on TB-OLID/Mendeley (Model A has aggregates only) |
| Reused | all Model A held-out numbers | previously known results |
| First-time | Model B (R9c, B2b_aug, F5c), Model C (C3aug, C4, R9) held-out numbers | scored once in the coordinated run |

## 4. Selected-model summary (verified against `CF/clean_metrics.csv`)
| System | Script | Binary macro-F1 | ML macro-F1 |
|---|---|---|---|
| B4cal | Banglish | 0.9518 | 0.6532 |
| R9c | Bangla | 0.9641 | 0.6991 |
| C3aug | Banglish | 0.9563 | 0.6628 |
| C3aug | Bangla | 0.9570 | 0.6635 |
| C3aug balanced (ML) | — | 0.9566 | 0.6632 |
| A+B reference balanced (ML) | — | 0.9580 | 0.6762 |
The A+B row is an analytical combination of two separately selected single-script systems, **not** an implemented router, ensemble or additional trained model.

## 5. Model A chronology reminder
Model A's held-out results come from its single guarded test run (2026-12-04) and were reused (`rescored: false`). The comparison protocol was frozen after those results were known and before Model B/C scoring. See [RESEARCH_REPORT.md §8](RESEARCH_REPORT.md#8-evaluation-methodology).
