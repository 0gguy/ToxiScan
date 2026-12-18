# 05 — Research results (verified reference)

All numbers here were re-read from the saved aggregate files in `research/results/coordinated_final/`, from run `COORD-20261213-03`.
Machine-readable copy: [`research_metrics.json`](research_metrics.json). **Do not invent, round up or recompute results in the application.**

## Key distinctions
* **Macro-F1 ≠ accuracy.** Macro-F1 averages the F1 of each class (binary: toxic and non-toxic; multi-label: the nine categories).
* **Benchmark score ≠ per-comment probability.** "0.95 macro-F1" describes the test set. A probability of 0.83 on one comment is the model's
  calibrated estimate for that comment. It is not "83% accurate".
* A live spelling demonstration in the app is an illustration. It is **not** a new scientific evaluation.

## Data
* Corpus: 10,234 Banglish–Bangla pairs, of which **10,158 retained** (76 excluded).
* Shared split: train 7,092 / validation 1,532 / **test 1,534 pairs**.
* The Bangla text is a transliteration of the Banglish text.

## Clean held-out test (n = 1,534 pairs)
| Model, script | Binary macro-F1 | Multi-label macro-F1 | Binary FPR | Binary FNR |
|---|---:|---:|---:|---:|
| A (B4cal), Banglish | 0.9518 | 0.6532 | 0.0512 | 0.0453 |
| B (R9c), Bangla | 0.9641 | 0.6991 | 0.0302 | 0.0415 |
| C (C3aug), Banglish | 0.9563 | 0.6628 | 0.0486 | 0.0389 |
| C (C3aug), Bangla | 0.9570 | 0.6635 | 0.0551 | 0.0311 |
| C (C3aug), balanced over both scripts | 0.9566 | 0.6632 | | |
| A+B specialist reference (analytical combination, **not** a deployed system) | 0.9580 | 0.6762 | | |

Model A's test numbers are *reused* from its single earlier test run (2026-12-04) and were not rescored in the coordinated run.
For per-category F1, see `docs/model_cards/` and `research/results/coordinated_final/clean_metrics.csv`.
Troll-based and Loathe-based are the weakest categories for every model (F1 about 0.47–0.60).

## Primary statistical comparisons (paired bootstrap, block CIs, Holm-corrected)
| ID | Comparison (ML macro-F1) | Estimate | 95% block CI | Holm p |
|---|---|---:|---|---:|
| P1 | C minus A, clean Banglish | +0.010 | [−0.006, +0.025] | 0.468 (not significant) |
| P2 | C minus B, clean Bangla | **−0.036** | [−0.060, −0.015] | **0.006** (B significantly better) |
| P3 | C minus A+B reference, balanced | −0.013 | [−0.031, +0.004] | 0.148 |
| P4 | SYN-S2 Banglish degradation, C minus A | −0.008 | [−0.021, +0.003] | 0.468 |
| P5 | SYN-S2 Bangla degradation, C minus B | −0.023 | [−0.051, −0.005] | 0.045 (C degrades less) |
| P6 | Balanced S2 robustness | +0.002 | [−0.017, +0.021] | 0.776 |

## Spelling robustness (synthetic, moderate severity S2; not linguistically validated)
* A: ML-F1 0.653 → 0.636 (SYN) / 0.631 (TYP).
* B: 0.699 → 0.664 / 0.661.
* C, Banglish: 0.663 → 0.654 / 0.659. C, Bangla: 0.663 → 0.651 / 0.636.

B degrades more than C but still scores higher on Bangla. Normalisers recovered little or nothing.

## Cross-script consistency (same binary decision on both scripts of a pair)
C3aug 97.6% versus the A+B reference 94.6%. For the same category set: 80.5% versus 57.3%. These figures include shared errors.

## External evaluation (binary, exploratory; label definitions differ)
| Dataset | Script | Model | n | Binary macro-F1 | FPR |
|---|---|---|---:|---:|---:|
| TB-OLID | Banglish | C3aug / B4cal | 4,995 | 0.606 / 0.609 | 0.601 / — |
| Mendeley 58sff5bdxd (not independent) | Banglish | C3aug / B4cal | 4,453 | 0.633 / 0.626 | 0.538 / — |
| BOC | Bangla | R9c / C3aug | 43,611 | 0.831 / 0.786 | 0.258 / 0.316 |

Expect heavy over-flagging on new sources.

## Practical size and speed (earlier one-session export measurements; not a controlled comparison)
* A: about 4 MiB, about 6 ms per call.
* B: about 421 MiB, load about 6 s, about 21 ms per call, about 1.3 GB extra RAM.
* C: about 19 MiB, load about 2 s, about 3 ms per call.

## Not available
* No fresh-data results: that evaluation was **not executed**.
* No human-validated spelling results: that review was **deferred**.
