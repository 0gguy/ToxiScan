# Model comparison — practical summary

> **Repository note.** These documents were written in the research workspace. In this repository, `CF/` = `research/results/coordinated_final/`, `CR/` = `research/results/coordinated_reporting/`, `docs/final/` = `docs/`, `handover/toxiscan_inference/` = `toxiscan_inference/`. Other `artifacts/…` and `reports/…` paths refer to the **owner's local research archive** and are intentionally not included here (see `research/README.md`).

Verified values from the coordinated held-out evaluation (see [RESULTS_AND_STATISTICAL_ANALYSIS.md](RESULTS_AND_STATISTICAL_ANALYSIS.md)); resource figures are *documented export measurements from earlier phases, taken in separate sessions — not a controlled head-to-head comparison.*

| | **A: B4cal** | **B: R9c** | **C: C3aug** |
|---|---|---|---|
| Role | Banglish specialist | Bangla specialist | one unified model |
| Input | Banglish | Bangla | both (mixed accepted, flagged) |
| Method | word+char TF-IDF, linear SVM, Platt | fine-tuned BanglaBERT, temperature scaling | word+char TF-IDF, logistic regression, Platt, spelling augmentation |
| Binary macro-F1 (test) | 0.9518 | **0.9641** | 0.9563 Banglish / 0.9570 Bangla |
| Multi-label macro-F1 (test) | 0.6532 | **0.6991** | 0.6628 / 0.6635 |
| Statistical status | — | R9c > C3aug on Bangla, **significant** (Holm p = 0.006) | vs B4cal on Banglish: **not established** (+0.010, CI −0.004…+0.023) |
| Spelling degradation (SYN-S2, ML-F1) | 0.017 | 0.035 | 0.009 / 0.012 |
| Perturbed score (SYN-S2, ML-F1) | 0.636 | **0.664** | 0.654 / 0.651 |
| Same binary decision on both scripts | needs router (A+B 94.6%) | | **97.6%** |
| Median single call (export benchmark) | 6.4 ms | 20.8 ms | ≈ 3.1 ms |
| Size / memory (export benchmark) | 4.1 MiB / +11 MiB | ≈ 421 MB / +1.26 GB | 19.2 MiB / peak 724 MiB |
| Neural-weight licence | none | **CC BY-NC-SA 4.0, non-commercial** | none |
| Needs a script router? | yes (A for Banglish, B for Bangla — application-level; **no router exists in the project**) | | no |
| Weak spots | Troll, Loathe; scores non-Banglish text if not filtered | Loathe; windowed long inputs; weight licence | Troll, Loathe; mixed-script only diagnostically supported |

## Reading the trade-off
- **Maximum Bangla accuracy** → Model B (accept the heavier runtime and the non-commercial licence).
- **One simple, light, script-consistent component** → Model C (accept ≈ 3.6 ML-F1 points lower on Bangla than the specialist).
- **Banglish:** A and C are not statistically separable on the internal test set; C is numerically higher and degrades less under typing noise.
- **Equivalence between the unified and the specialist pair is not demonstrated**; the choice is a practical trade-off, not a proven ranking.
- **R9 and C4** (Model C alternatives) are kept as research references; R9 scored higher on several held-out metrics but was ineligible under the frozen development rule and is not promoted.
- Outputs of all three are **advisory**; internal test scores do not predict real-world accuracy (external false-positive rates 54–68% on Banglish sets).
