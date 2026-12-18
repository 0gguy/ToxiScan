# ToxiScan: Final A/B/C Comparative Analysis

*Banglish Toxicity and Hate Speech Detector: Testing How Spelling Variation Affects Comment Moderation. CSE 466, East Delta University.*

> **Evaluation status.** This analysis is based on the **completed** one-shot coordinated held-out evaluation (run `COORD-20261213-03`, 2026-12-13). The ledger is in state `completed`, all output checksums verify, and both the internal and external stages finished.
>
> - **Model A**'s held-out numbers were obtained earlier and are **reused, not new**.
> - **Models B and C** were evaluated on held-out data **for the first time**, exactly once.
> - All results are **internal test evidence** from one corpus. **Real-world validation (human review, fresh data) is still pending.**
>
> The full technical record is in `reports/COORDINATED_FINAL_EVALUATION_REPORT.md`.

Evidence labels: **[Verified]** means checked against a saved artifact. **[Interpretation]** and **[Recommendation]** mark judgement. **[Not executed]** marks work that was not done.

Abbreviations:
- `CF/` = `artifacts/finalisation/coordinated_final/`
- `CR/` = `artifacts/finalisation/coordinated_reporting/`
- ML-F1 = multi-label macro-F1 over 9 toxicity categories.
- Binary F1 = toxic vs non-toxic macro-F1.

> **Revision 2 (2026-12-15, Prompt 3A):** reporting corrections applied (ledger count, wording of statistical, robustness, licensing and resource statements, BOC arithmetic, roadmap). **No numerical result and no sealed evaluation artifact was changed.** The previous version is preserved in `artifacts/finalisation/human_validation/preparation/report_history/`; see `artifacts/finalisation/human_validation/preparation/REPORTING_CORRECTIONS_LOG.md`.

---

## 1. The three models

| | Model A | Model B | Model C |
|---|---|---|---|
| Input | Banglish (romanised) | Bangla (Bengali script) | both scripts, one model |
| Selected candidate | **B4cal**: word + character TF-IDF linear SVM with Platt calibration | **R9c**: extended BanglaBERT fine-tune, recalibrated | **C3aug**: unified TF-IDF Logistic Regression trained with spelling augmentation |
| Alternatives evaluated | 7 saved references (B3o, B2a, B3_matched, XLM-R, B3n, B3aug, ENS) | B2b_aug (classical), F5c (XLM-R) | C4 (classical SVM), R9 (XLM-R; failed development eligibility) |
| Held-out evidence | reused from Model A's earlier test run | first time, this run | first time, this run |

**Shared test set.** All models use the same held-out test set: **1,534 source comment pairs**. Each pair is one Banglish comment and its Bangla transliteration. Model C is scored on both versions (3,068 texts), but these are still 1,534 underlying comments, not 3,068 independent ones.

**The A+B "specialist reference"** combines Model A's decision on the Banglish version with Model B's decision on the Bangla version. It is an **analytical yardstick**, not a built system.

## 2. Clean performance

![Clean performance](../results/coordinated_reporting/figures/F01_selected_clean_by_script.png)

[Verified: `CF/clean_metrics.csv`]

| System | Script | Binary F1 | ML-F1 | False-positive rate | Calibration error (binary ECE) |
|---|---|---|---|---|---|
| A: B4cal | Banglish | 0.952 | 0.653 | 0.051 | 0.012 |
| B: R9c | Bangla | **0.964** | **0.699** | **0.030** | 0.019 |
| C: C3aug | Banglish | 0.956 | 0.663 | 0.049 | 0.015 |
| C: C3aug | Bangla | 0.957 | 0.664 | 0.055 | 0.016 |
| A+B reference | balanced | 0.958 | 0.676 | — | — |
| C: C3aug | balanced | 0.957 | 0.663 | — | — |

**Model C alternatives** (balanced ML-F1): C4 0.666, R9 0.687.

**Model B alternatives** (Bangla ML-F1): B2b_aug 0.670, F5c 0.656.

[Interpretation]
- **Binary detection is strong everywhere.** All systems are around 0.95–0.96.
- **Category detection is harder.** ML-F1 is 0.65–0.70. The weakest categories for every system are Loathe-based (≈ 0.48) and Troll-based (0.47–0.60) (`CR/figures/F05_per_category_f1.png`).
- **R9c is the strongest single system on Bangla.** Its advantage comes mainly from Religious-Hostility (0.87), Insult (0.69) and Troll (0.60).
- **C3aug performs almost identically on both scripts.** The gap is 0.0007.

## 3. Statistical findings

All comparisons were **declared before** Model B/C were scored. They use a pair-level bootstrap (2,000 resamples) that keeps both scripts of a comment together. Holm correction is applied within each family. [Verified: `CF/comparisons_primary.csv`, `comparisons_secondary.csv`]

![Comparisons](../results/coordinated_reporting/figures/F08_comparisons_forest.png)

| Question (primary family) | Difference | 95% CI | Holm p | Verdict |
|---|---|---|---|---|
| P1: C3aug vs B4cal, Banglish ML-F1 | +0.010 | [−0.004, +0.023] | 0.47 | no significant difference |
| P2: C3aug vs R9c, Bangla ML-F1 | **−0.036** | [−0.055, −0.016] | **0.006** | **R9c significantly better** |
| P3: C3aug vs A+B, balanced ML-F1 | −0.013 | [−0.027, −0.001] (not multiplicity-adjusted) | 0.15 | not significant after correction; inconclusive |
| P4: Banglish SYN-S2 degradation (C − A) | −0.008 | [−0.022, +0.005] | 0.47 | no significant difference |
| P5: Bangla SYN-S2 degradation (C − B) | **−0.023** | [−0.040, −0.005] | **0.045** | **C3aug degrades significantly less** |
| P6: balanced perturbed ML-F1, R_bal (C − A+B) | +0.002 | [−0.010, +0.014] | 0.78 | no significant difference |

**Secondary family.**
- **S4: Banglish TYP-S2 degradation.** C3aug degrades significantly less than B4cal (−0.019, Holm p = 0.03).
- **S1–S3: binary differences.** None is significant (Holm p = 1.0).

**Reading the results correctly** [Interpretation]:
- *Statistically significant* ≠ *important*. P2, about 3.6 F1 points, is both. P5 is significant but small and borderline.
- *Not significant* ≠ *equivalent*. P1, P3 and P6 do **not** show that the systems are equally good. They show that this test set cannot separate them. No equivalence margin was predeclared.
- The intervals do not include uncertainty from neural training seeds.

## 4. Spelling robustness (the project's central question)

The project title asks how spelling variation affects moderation. The evaluation tests this with **synthetic** spelling variants at three severities (S1–S3):
- **SYN**: Banglish-style phonetic and orthographic variants;
- **TYP**: typing errors.

Model A's saved Banglish variants were reused. Bangla variants come from Model B's frozen generator. Every system saw **identical** variants.

![Robustness by severity](../results/coordinated_reporting/figures/F03_robustness_by_severity.png)

[Verified: `CF/robustness_metrics.csv`, `CR/tables/T05`, `T09`]

| System · script | Clean ML-F1 | SYN-S2 perturbed | drop | TYP-S2 perturbed | drop | S2 binary decisions flipped |
|---|---|---|---|---|---|---|
| B4cal · Banglish | 0.653 | 0.636 | 0.017 | 0.631 | 0.023 | 3.5% / 4.0% |
| C3aug · Banglish | 0.663 | **0.654** | **0.009** | **0.659** | **0.004** | 2.4% / 3.1% |
| R9c · Bangla | 0.699 | **0.664** | 0.035 | **0.661** | 0.038 | 4.9% / 5.7% |
| C3aug · Bangla | 0.663 | 0.651 | **0.012** | 0.636 | 0.028 | 2.2% / 2.7% |

**Findings** [Interpretation]:
1. **Spelling variation reliably hurts moderation.**
   - For the four selected system-script combinations at moderate severity (S2), category F1 falls by 0.4–3.8 points and 2–6% of toxic/non-toxic decisions flip.
   - Damage **generally increases with severity** but not in every condition: for example, C3aug on Bangla typing noise drops 2.8 points at S2 but 2.3 points at S3. At the highest severity the largest drop is R9c under TYP-S3 (8.5 points).
2. **C3aug is the most stable model**, which is consistent with its augmented training. However, the training augmentation and the test variants come from related generators, so this advantage may be **optimistic**.
3. **Stability is not the same as accuracy.** On Bangla, R9c drops more but still scores **higher** than C3aug after perturbation (`CR/figures/F04_perturbed_vs_degradation.png`).
4. **Overall perturbed performance is numerically close but equivalence is not shown.** R_bal is C3aug 0.650 vs A+B 0.648 (difference +0.002, 95% CI [−0.010, +0.014], Holm p = 0.78). The interval allows a small difference in either direction.
5. **Unicode is not spelling.** Canonical Unicode changes (NFD, precomposed forms) and non-breaking spaces had **no effect** on any model. These are representation changes, not spelling mistakes. Inserting zero-width joiners reduced ML-F1 for R9 (2.2 points), F5c (1.3), B2b_aug (1.1), C4 (0.9) and C3aug (0.5) but did not change R9c.
6. **Normalisation helps little.**
   - Model A's adopted fuzzy normaliser recovers about 1 point on Banglish SYN-S2, reproducing its earlier result.
   - The conservative Bangla normaliser recovers **nothing**. This was expected from development, because its dictionary is tiny.
   - Normalisation remains an advisory option only.
7. **Natural Bangla spelling evidence is too small to interpret.** Only 8 eligible pairs exist.

All synthetic variants are **linguistically unverified** until human review is completed.

## 5. Cross-script consistency

![Consistency](../results/coordinated_reporting/figures/F06_cross_script_consistency.png)

[Verified: `CF/consistency_metrics.csv`]

**Same toxic/non-toxic decision for both versions of a comment:**
- C3aug **97.6%** vs A+B **94.6%**.

**Identical category set:**
- C3aug 80.5% vs A+B 57.3%.

[Interpretation]
- A single unified model treats the two scripts far more consistently than two separate specialists.
- Agreement is not accuracy. C3aug is wrong on *both* versions more often (3.1% vs 1.5%), so some of its consistency comes from shared mistakes.

## 6. Development vs held-out, and the outside world

**Development vs held-out** [Verified: `CR/tables/T16`]
- Validation-to-test changes are small: ML-F1 −0.012 (B4cal), −0.006 (R9c), −0.007 / −0.011 (C3aug).
- So the development estimates were not badly over-optimistic **within this corpus**.

**Source-block diagnostic** [Verified: Model C Phase 2]
- C3aug falls from 0.676 to 0.501 ML-F1 when contiguous source-row blocks are held out.
- This is a 0.175 *diagnostic* gap, not a proven causal effect. It warns that genuinely new sources may be much harder.

**External data** [Verified: `CF/external_results.csv`]

![External](../results/coordinated_reporting/figures/F09_external_binary.png)

| Dataset | Script | Notes | Best result |
|---|---|---|---|
| BOC (43,611 comments) | Bangla | separate public dataset, eligible under the frozen plan; overlaps removed (344 development + 47 newly found held-out, 1 row in both = 390 unique) | R9c 0.831 vs C3aug 0.786; paired difference −0.045 [−0.049, −0.041] |
| TB-OLID (4,995) | Banglish | separate public dataset, eligible under the frozen plan (independence beyond overlap screening not established); different "offensive" definition | C3aug 0.606, against B4cal's earlier aggregate of 0.609 (unpaired) |
| Mendeley (4,453) | Banglish | **exploratory**: shares origin with ToxiScan | C3aug 0.633, B4cal aggregate 0.626 |
| Karim v2 | Bangla | **excluded**: 2.2% overlap exceeds the 1% rule | not scored |

[Interpretation]
- Every system loses a great deal on external data. On the Banglish sets, false-positive rates are 54–68%.
- The causes are partly genuine distribution shift and partly different label definitions.
- The internal test results should **not** be read as expected real-world accuracy.

## 7. Answers to the research questions

| Question | Answer | Evidence |
|---|---|---|
| Does spelling variation affect toxicity moderation? | **Yes.** For the selected systems, moderate (S2) synthetic variation costs 0.4–3.8 category-F1 points and flips 2–6% of decisions. Damage generally increases with severity, though not in every condition. (Human validation of the variants is pending.) | §4; `CF/robustness_metrics.csv` |
| Does a unified model (C) beat the Banglish specialist (A) on Banglish? | **Not shown.** Numerically +1 point, not significant. | P1, S1 |
| Does C beat the Bangla specialist (B) on Bangla? | **No.** R9c is significantly better (+3.6 points). | P2; BOC external |
| Can one unified model replace the specialist pair? | **Not established.** Balanced clean −1.3 points (not significant after correction), perturbed performance numerically close (not shown equivalent), consistency higher. | P3, P6, §5 |
| Is the unified model more robust to spelling variation? | **Partly.** It degrades significantly less in 2 of 4 tests (Bangla SYN-S2; Banglish TYP-S2), but R9c's absolute perturbed Bangla performance is still higher. | P4, P5, S4, S5 |
| Does normalisation fix spelling noise? | **Only marginally.** About +1 point for Model A's fuzzy normaliser on Banglish; zero for Bangla. | §4 |

## 8. Practical advantages and disadvantages

[Verified: documented export measurements from earlier phases, taken in separate sessions; no new timing. Interpretation where noted.]

| | A + B specialist pair | C (C3aug) unified |
|---|---|---|
| Bangla category F1 (ML macro-F1) | **higher** (R9c 0.699) | 0.664 |
| Banglish category F1 (ML macro-F1) | 0.653 | 0.663 (not significantly different) |
| Robustness (degradation) | larger drops | **smaller drops** |
| Cross-script consistency | 94.6% | **97.6%** |
| Speed (median single call) | B4cal 6.4 ms; R9c 20.8 ms | **≈ 3 ms** |
| Size | B4cal small; R9c 421 MB | **19 MiB** |
| Deployment complexity | needs a script router and two models | **one model** |
| Model-weight licence (documented; dataset and dependency licences not audited) | R9c weights **non-commercial** (CC BY-NC-SA 4.0); B4cal has no third-party weights | no third-party neural weights |
| Calibration (binary ECE) | 0.012 / 0.019 | 0.015 / 0.016 |

[Interpretation]
- **The A+B pair** suits an academic setting that prioritises the best Bangla category accuracy.
- **C3aug** suits a lightweight and more script-consistent deployment, at the cost of about 3.6 Bangla points. It has no non-commercial neural weights, but that does not make a deployment licence-unrestricted: dataset and dependency licences have not been audited, and commercial use would need a separate review.
- **Either way**, outputs must remain **advisory**: a human moderator makes the final decision.

**The selected models do not change:** A = B4cal, B = R9c, C = C3aug. R9 (Model C's neural alternative) scored highest on several held-out measures, but it failed the predeclared development rule. Promoting it now would turn test results into selection data. [Recommendation] Study it in a future, separately validated protocol.

## 9. Limitations

- **Model A timing.** Model A's test results were known before this comparison protocol was frozen. The protocol was frozen before B/C were scored.
- **Test-set history.** The shared test set was not pristine at project level (earlier exploratory analysis; one incidental aggregate exposure). No evidence of test-driven model selection was found.
- **Bangla data.** The Bangla data are **transliterations** of the Banglish comments, not independently collected native Bangla. Natural Bangla spelling evidence is minimal.
- **Synthetic perturbations.** These are not human-validated, and they are related to the augmentation generators.
- **Uncertainty.** Validation data were reused during development. Seed uncertainty is not in the intervals. Source-row blocks are not proven independent sources.
- **External labels.** External label definitions differ from ToxiScan's. Mendeley is not independent.
- **Deployment.** Model B's deployment windowing differs from its benchmark. Model B's weights are non-commercial only.
- **Safety.** No production-safety guarantee is established.

## 10. Future work

1. **Human linguistic review** of the synthetic Banglish and Bangla spelling variants. Pending. [Not executed]
2. **Fresh evaluation data**: new Banglish, native-Bangla and natural mixed-script comments. Pending. [Not executed]
3. A new, predeclared development protocol to study R9 and C4 with independent evaluation.
4. Better handling of the weakest categories (Loathe, Troll), and reduction of external false positives.
5. Larger natural-spelling Bangla resources and richer Bangla normalisation dictionaries.

## 11. Remaining finalisation workflow

- **Prompt 3A**: reporting corrections, fresh-data audit and human-validation preparation.
- **Prompt 3B**: analysis of genuine completed annotations and the fresh-data evaluation.
- **Prompt 4**: consolidated documentation and portable integration handover.
- **Prompt 5**: GitHub preparation and owner-reviewed release.
- Django implementation belongs to another teammate and is outside this workflow.
