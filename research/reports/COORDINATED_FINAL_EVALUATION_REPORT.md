# ToxiScan: Coordinated Final Held-out Evaluation Report

**Finalisation Prompt 2, Authorised Revision 2. Run `COORD-20261213-03`.**

> **Evaluation status: COMPLETE.** The one-shot coordinated held-out evaluation ran exactly once (2026-12-13, 23:03:10 to 23:32:06). The process exited with code 0.
>
> - The ledger is in state `completed`. Its hash chain is intact. It contains exactly one `evaluation_started` record and one terminal `evaluation_completed` record.
> - `coordinated_run.json` records `completion_status = "complete"`. Both the internal and the external stages completed.
> - All 21 internal output checksums and all 29 final output checksums verify.
> - Model A was **not** rescored; its saved predictions were reused. Model B (R9c, B2b_aug, F5c) and Model C (C3aug, C4, R9) were scored on the internal held-out partition **for the first time**, and only once.
> - The selected models are unchanged: **A = B4cal, B = R9c, C = C3aug**.
> - Human linguistic review and fresh-data validation are **still pending**.

Evidence labels: **[Verified]** means checked against a saved artifact. **[Interpretation]**, **[Assumption]** and **[Recommendation]** mark judgement. **[Not executed]** marks work that was not done.

Unless stated otherwise, every number comes from `artifacts/finalisation/coordinated_final/`, which this report abbreviates as `CF/`. The derived tables and figures in `artifacts/finalisation/coordinated_reporting/` (abbreviated `CR/`) were built from saved outputs only. No reporting step ran any inference.

> **Revision 2 (2026-12-15, Prompt 3A):** reporting corrections applied (ledger count, wording of statistical, robustness, licensing and resource statements, BOC arithmetic, roadmap). **No numerical result and no sealed evaluation artifact was changed.** The previous version is preserved in `artifacts/finalisation/human_validation/preparation/report_history/`; see `artifacts/finalisation/human_validation/preparation/REPORTING_CORRECTIONS_LOG.md`.

---

## 1. Executive summary

**Three comparisons.**
- **Banglish (C3aug vs B4cal).** C3aug is numerically ahead on clean multi-label (ML) macro-F1: +0.0096, 95% CI [−0.0038, 0.0225], Holm-adjusted p = 0.468. The difference is **not statistically supported**. This is not evidence that the two are equivalent. [Verified: `CF/comparisons_primary.csv`, P1]
- **Bangla (C3aug vs R9c).** C3aug is **significantly worse** than R9c on clean ML macro-F1: −0.0356 [−0.0551, −0.0163], p_Holm = 0.006. The source-row-block interval also excludes 0. [Verified: P2]
- **Unified model vs the A+B specialist reference (balanced clean ML macro-F1).** C3aug is numerically behind: −0.0130. Its ordinary 95% pair-cluster interval [−0.0265, −0.0009] excludes 0 and the raw p is 0.037, but that interval is **not adjusted for multiplicity**. The Holm-adjusted test is **not significant** (p_Holm = 0.148), and the block-sensitivity interval [−0.0311, 0.0035] includes 0. The comparison is **inconclusive**. It does not show that C3aug matches the specialist reference, and it does not show that C3aug is worse. [Verified: P3]

**Robustness to synthetic spelling variation.**
- At SYN-S2 on Bangla, C3aug degrades **significantly less** than R9c: −0.0229, p_Holm = 0.045 [Verified: P5].
- At TYP-S2 on Banglish, C3aug degrades **significantly less** than B4cal: −0.0188, p_Holm = 0.030 [Verified: secondary S4].
- Lower degradation does **not** mean higher perturbed performance. R9c still has the higher absolute perturbed ML-F1 on Bangla: 0.664 vs 0.651 (SYN-S2) and 0.661 vs 0.636 (TYP-S2).
- The balanced S2 robustness summary R_bal is numerically close: C3aug 0.6500 vs A+B 0.6481, a difference of +0.0019 (95% CI [−0.0100, 0.0143], p_Holm = 0.776). The interval is compatible with a small difference in either direction. The result is **not significant, and equivalence is not demonstrated** (no equivalence margin was predeclared). [Verified: P6, `CR/tables/T09`]

**Binary toxicity detection.**
- All selected systems reach binary macro-F1 between 0.952 and 0.964.
- None of the binary C3aug-vs-specialist differences is significant (S1–S3, p_Holm = 1.0). [Verified: `CF/comparisons_secondary.csv`]

**Generalisation.** Held-out performance is close to development performance. ML macro-F1 changes from validation to test by −0.012 (B4cal), −0.006 (R9c), −0.007 (C3aug Banglish) and −0.011 (C3aug Bangla). [Verified: `CR/tables/T16_dev_vs_test.csv`]

**External evaluation.** All three datasets completed.
- **BOC** (Bangla; 44,001 original rows, 344 development overlaps and 47 newly detected held-out overlaps, of which 1 row is in both sets, so 390 unique exclusions; 43,611 rows evaluated): R9c binary macro-F1 0.831, C3aug 0.786. The paired difference is −0.045 [−0.049, −0.041].
- **TB-OLID** (Banglish; 4,995 rows): C3aug 0.606, against Model A's previously reported aggregate of 0.609. This comparison is unpaired.
- On both external Banglish sets, false-positive rates are high (0.54–0.68). [Verified: `CF/external_results.csv`, `CF/external_summary.json`]

**Candidate decision.** No candidate, threshold, calibration or normaliser was changed. R9 numerically leads Model C on held-out data: it is +0.024 balanced ML-F1 above C3aug in descriptive comparison D2. However, R9 failed the frozen development eligibility rule, so it is **not promoted**. It is recorded as a future research question.

---

## 2. Owner authorisation and preflight

**Authorisation file** (`CF/AUTHORISATION.json`). [Verified]
- The owner created it. Its SHA-256 is `fd10db1c8d7c0c9a7aa778a03bad831d1b47f6a5db5a8c625b3b891d53145036`, both before and after the run.
- Run `COORD-20261213-03`, schema v2, owner Masnoon Mohammad Tahseen Islam, dates 2026-12-13.
- Its keys exactly match the rev2 template, with `template` and `_instructions` removed.
- Every pinned hash equals the rev2 values:
  - manifest `c16b7830…`;
  - readiness `1ee5244b…`;
  - failure policy `fa16b96f…`;
  - split fingerprint `5e6569af…`.
- The authorisation file was not created, edited or repaired by the assistant.

**Opening checks** (`artifacts/finalisation/coordinated_prompt2_logs/opening_checks_rev2.out`, `audit_p2r2_open.out`). All passed. [Verified]

| Check | Result |
|---|---|
| Evaluator manifest rev2 | 174 entries, 0 mismatches; all 6 frozen configs match |
| Protected files | 1,785 unchanged; 0 changed, 0 missing, 0 added |
| Output directory | contained only `AUTHORISATION.json`; no ledger, no lock |
| Prior Model B/C held-out outputs | none (`model_b/phase2/final_test` empty; `model_c/phase2/final_test` absent) |
| Model A thresholds | all 8 systems use their own frozen thresholds, equal to `phase3.analysis.thresholds()` |
| External artifacts | originals and pickle-free compat files match their pins |
| Loaders | external stage uses the compat loaders; no `joblib.load` and no `allow_pickle=True` in the external path |
| Failure policy | `seal_internal` runs before the external stage; all terminal events are implemented |
| Bootstrap | 2,000 replicates, seed 42; block = `source_row // 500` |
| Estimands, families, candidates | 6 primary, 6 secondary, 6 descriptive; inventory B4cal / R9c / C3aug; unchanged against the rev1 manifest |
| Environment | identical to the lock |

**Metadata-only preflight.** `scripts/coordinated_final_evaluate.py --preflight-only` exited 0 with "Preflight passed. No held-out content was accessed (--preflight-only)." [Verified: `coordinated_prompt2_logs/preflight_only_rev2_COORD-20261213-03.out`]

## 3. Candidate inventory

The inventory is frozen in `artifacts/finalisation/pretest/configs/candidate_inventory.json`. [Verified]

| Model | Selected | Alternatives / references | Held-out evidence status |
|---|---|---|---|
| A (Banglish) | **B4cal** | B3o, B2a, B3_matched, XLMR, B3n, B3aug, ENS (rejected ensemble) | **Previously known**: saved predictions reused, never rescored |
| B (Bangla) | **R9c** | B2b_aug (classical fallback), F5c (permissive neural fallback) | **First-time** held-out scoring |
| C (unified) | **C3aug** | C4 (classical), R9 (neural; failed frozen development eligibility) | **First-time** held-out scoring |

F4c and F1_B2bcal are frozen Model B references. They were deliberately **not** scored.

## 4. Integrity verification

**Before the run.** All checks in section 2 passed.

**After the run** (`scripts/finalisation_reporting/verify_coordinated_outputs.py`, which reads saved files only). Output: `CR/post_run_verification.json` and `coordinated_prompt2_logs/post_run_verification.out`. All checks passed (`all_ok = true`). [Verified]

- **Ledger.** The hash chain verifies. The state is `completed`. There is 1 `evaluation_started`, 1 `internal_completed` and 1 terminal event, plus 6 `model_scored` events (R9c, B2b_aug, F5c, C3aug, C4, R9). `internal_completed` precedes `external_started`.
- **Checksums.**
  - `internal_output_checksums.json`: 21 files, all match. Its own SHA-256 (`5e06bb95…`) equals the value recorded in the ledger's `internal_completed` event.
  - `output_checksums.json`: 29 files, all match.
- **Predictions.** All 7 prediction files load with `allow_pickle=False`. They contain no object arrays, no non-finite values and no probabilities outside [0, 1]. Each clean `pair_id` vector equals the label file's `pair_id` order (1,534 pairs).
- **Model A thresholds.** `CF/model_a_thresholds_used.json` matches each system's own frozen thresholds for all 8 systems.
- **Model A reproduction.** The coordinated clean metrics for all 8 Model A systems reproduce Model A's original recorded test metrics (`artifacts/phase3/final_test/test_metrics_long.csv`). Binary and ML macro-F1 differences are exactly 0.0, and ECE differences are ≤ 5e-10 (floating-point rounding).

## 5. Evaluation execution and ledger

The run was launched once, in the background, with output captured to `coordinated_prompt2_logs/coordinated_run_COORD-20261213-03.out`. That log records the wrapper start, the evaluator's single summary line, `EXIT_CODE=0` and the wrapper end. [Verified]

**Ledger:** `CF/coordinated_test_ledger.jsonl`, SHA-256 `ae287e05…`, **14 events**; hash chain verified (re-verified in Prompt 3A).

| # | Event | Time | Key content |
|---|---|---|---|
| 1 | `evaluation_started` | 23:03:20 | run ID, operator, all frozen hashes (authorisation, protocol, inventory, manifest, readiness, failure policy, compat, split, Model A ledger, B/C frozen configs) |
| 2 | `content_loaded` | 23:03:52 | 1,534 test pairs; 26,078 Banglish and 46,020 Bangla perturbation rows |
| 3 | `model_a_reused` | 23:03:53 | 8 systems, `rescored: false`, per-system frozen thresholds |
| 4–9 | `model_scored` ×6 | 23:09:38 – 23:30:09 | R9c 345.0 s, B2b_aug 7.6 s, F5c 447.7 s, C3aug 13.4 s, C4 12.4 s, R9 749.7 s |
| 10 | `analysis_completed` | 23:31:06 | 6 primary, 6 secondary |
| 11 | `internal_completed` | 23:31:06 | 21 files sealed, failure policy rev2 |
| 12 | `external_started` | 23:31:06 | |
| 13 | `external_completed` | 23:32:05 | 14 external rows; tb_olid, mendeley and boc all completed |
| 14 | `evaluation_completed` | 23:32:05 | terminal event; `completion_status = complete`; `selected_unchanged` = B4cal / R9c / C3aug; 1,725.3 s |

**Start-before-access.** `evaluation_started` was written and fsynced (23:03:20) before `content_loaded` (23:03:52). No output file existed when the start record was checked. [Verified]

**Lock.** The lock `CF/coordinated_evaluation.lock` (run COORD-20261213-03, pid 23000) is retained as evidence, as the frozen policy requires.

**Runtime.**
- Total 1,725.3 s (28 min 45 s); internal stage 1,666.0 s; external stage about 59 s.
- Precision: CPU float32.
- Hardware: i5-12400F (12 logical CPUs), 16,223 MB RAM.

**Resource usage.**
- System-wide free RAM ranged from 2,952 to 4,713 MB during the run. Free disk was about 188.7 GB throughout. [Verified: `coordinated_prompt2_logs/resource_samples_COORD-20261213-03.csv`]
- **Per-process memory and CPU for the evaluator were not captured.** The sampler matched only the venv launcher stub (PID 17464), not the interpreter child (PID 23000). This is recorded as deviation DEV-P2R2-1 (section 24). [Not executed]

## 6. Model A prediction reuse

[Verified: ledger event 3; `CF/predictions/MODEL_A_saved.npz` SHA-256 `044bbf3f…`; `CF/model_a_thresholds_used.json`]

- All 8 Model A systems were read from their saved held-out predictions (`artifacts/phase3/final_test/predictions/*__{base,bench}.npz`). **No Model A classifier was loaded or called.**
- Each system was decided with **its own** frozen thresholds. For example, B4cal uses binary 0.50 with category thresholds of 0.25. B3o uses binary 0.55 with per-category thresholds.
- The resulting metrics are identical to Model A's original test evaluation (section 4). **Model A's held-out results are therefore previously known results, re-reported here, not new evidence.**

## 7. Model B held-out results (first-time, Bangla, n = 1,534)

[Verified: `CF/clean_metrics.csv`; `CR/tables/T01_clean_performance_all.md`]

| Candidate | Role | Binary macro-F1 | ML macro-F1 | ML micro-F1 | Precision | Recall | FPR | FNR | Binary ECE | Brier | ML macro ECE | Bin./cat. disagreement |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **R9c** | selected | **0.9641** | **0.6991** | **0.6900** | 0.9699 | 0.9585 | 0.0302 | 0.0415 | 0.0193 | 0.0310 | 0.0317 | 0.0026 |
| B2b_aug | classical fallback | 0.9531 | 0.6703 | 0.6607 | 0.9499 | 0.9573 | 0.0512 | 0.0427 | 0.0138 | 0.0359 | 0.0194 | 0.0698 |
| F5c | neural fallback | 0.9550 | 0.6560 | 0.6503 | 0.9444 | 0.9676 | 0.0577 | 0.0324 | 0.0176 | 0.0400 | 0.0240 | 0.0280 |

- R9c leads every Model B candidate on binary F1, ML F1 and FPR.
- The descriptive comparisons confirm R9c's ML lead: B2b_aug − R9c = −0.029 [−0.049, −0.010] and F5c − R9c = −0.043 [−0.063, −0.023] (D4, D5; intervals only).
- B2b_aug has the best calibration (binary ECE 0.014).

## 8. Model C held-out results (first-time, both scripts)

[Verified: `CF/clean_metrics.csv` SUMMARY rows; `CR/tables/T02`]

Balanced = (Banglish + Bangla) / 2. Worst = the lower of the two scripts. Gap = |Banglish − Bangla|. Pooled = macro-F1 over all 3,068 texts, which are 1,534 source pairs and not independent comments.

| Candidate | ML Banglish | ML Bangla | **ML balanced** | ML worst | ML gap | ML pooled | Binary balanced | Binary worst |
|---|---|---|---|---|---|---|---|---|
| **C3aug** | 0.6628 | 0.6635 | **0.6632** | 0.6628 | 0.0007 | 0.6632 | 0.9566 | 0.9563 |
| C4 | 0.6637 | 0.6688 | 0.6663 | 0.6637 | 0.0050 | 0.6663 | 0.9547 | 0.9544 |
| R9 | 0.6706 | 0.7038 | 0.6872 | 0.6706 | 0.0331 | 0.6872 | 0.9550 | 0.9511 |

- C3aug is the most script-balanced candidate (gap 0.0007).
- R9 leads on ML F1, especially in Bangla. The interval for D2 (R9 − C3aug) is +0.024 [0.006, 0.041].
- R9 failed the frozen development eligibility rule. **It is not promoted** (section 21).
- C4 − C3aug = +0.003 [−0.005, 0.012] (D1). The interval includes 0.

**Per-script detail for C3aug** (`CR/tables/T03`):

| Script | Binary macro-F1 | Precision | Recall | FPR | FNR | Binary ECE | ML macro ECE |
|---|---|---|---|---|---|---|---|
| Banglish | 0.956 | 0.953 | 0.961 | 0.049 | 0.039 | 0.015 | 0.021 |
| Bangla | 0.957 | 0.947 | 0.969 | 0.055 | 0.031 | 0.016 | 0.022 |

## 9. Selected A/B/C comparison

![Selected clean performance](../results/coordinated_reporting/figures/F01_selected_clean_by_script.png)

| System | Input | Binary macro-F1 | ML macro-F1 | FPR | Binary ECE | Evidence |
|---|---|---|---|---|---|---|
| Model A B4cal | Banglish | 0.9518 | 0.6532 | 0.051 | 0.012 | previously known |
| Model B R9c | Bangla | 0.9641 | 0.6991 | 0.030 | 0.019 | first-time |
| Model C C3aug | Banglish | 0.9563 | 0.6628 | 0.049 | 0.015 | first-time |
| Model C C3aug | Bangla | 0.9570 | 0.6635 | 0.055 | 0.016 | first-time |
| A+B specialist reference | both | balanced 0.9580 | balanced **0.6762**, worst 0.6532, gap 0.046 | n/a | n/a | analytical |

The **A+B specialist reference** is analytical. It combines B4cal's saved Banglish prediction with R9c's prediction on the paired Bangla text. It is **not** an implemented router or an ensemble.

**Answers to the five comparison questions:**

1. **Does C beat A on Banglish?**
   - Numerically yes: +0.0096 ML (P1) and +0.0046 binary (S1).
   - Neither difference is statistically supported (p_Holm 0.468 and 1.0).
   - Practically, the ML difference is about one F1 point. [Interpretation] **Inconclusive.**
2. **Does C beat B on Bangla?**
   - **No.** R9c is ahead by 0.036 ML (p_Holm 0.006), which is significant and practically meaningful (about 3.6 points).
   - The binary difference (−0.007, S2) is not significant.
3. **Does a unified model match or exceed the specialist?**
   - Balanced clean ML: −0.013 (p_Holm 0.148). Worst-script ML: +0.0096 (S6, p_Holm 1.0). Balanced binary: −0.001 (S3, p_Holm 1.0). R_bal: +0.002 (P6, p_Holm 0.776).
   - **Not established either way.** Non-significance is not equivalence, and no equivalence margin was predeclared.
4. **Which system is better per script?**
   - Banglish: C3aug is numerically ahead of B4cal, but not significantly.
   - Bangla: R9c is significantly ahead of C3aug.
   - Model A and Model B are **not ranked against each other**, because they score different script inputs.
5. **What is the trade-off?** See section 20.
   - C3aug is one classical model with a 19 MiB bundle and a documented export latency of about 3 ms per call. It contains no non-commercial neural weights, but **no complete licensing audit has been performed** (see section 20).
   - The specialist pair needs a router plus two models, and R9c's BanglaBERT-based weights are restricted to non-commercial use (CC BY-NC-SA 4.0).
   - R9c buys about 3.6 Bangla ML points over C3aug. C3aug is better balanced across scripts and degrades less under synthetic noise.

## 10. Binary and category performance

![Per-category F1](../results/coordinated_reporting/figures/F05_per_category_f1.png)

[Verified: `CR/tables/T04_per_category_f1.md`, `T04b_category_support.md`]

**Test category support:** Vulgar 234, Religious-Hostility 107, Troll 150, Insult 269, Loathe 209, Threat 150, Race 92, Sexual 228, Political-Chaos 142.

| Category | B4cal BL | C3aug BL | R9c BN | C3aug BN |
|---|---|---|---|---|
| Vulgar-based | 0.741 | 0.748 | 0.775 | 0.747 |
| Religious-Hostility | 0.787 | 0.787 | **0.872** | 0.811 |
| Troll-based | 0.466 | 0.514 | **0.599** | 0.504 |
| Insult-based | 0.584 | 0.620 | **0.694** | 0.618 |
| Loathe-based | 0.476 | 0.492 | 0.492 | 0.481 |
| Threat-based | 0.689 | 0.679 | 0.699 | 0.700 |
| Race-based | 0.698 | 0.714 | 0.699 | 0.713 |
| Sexual-based | 0.724 | 0.728 | 0.727 | 0.697 |
| Political-Chaos | 0.712 | 0.683 | 0.734 | 0.699 |

[Interpretation]
- **Loathe-based** (about 0.48–0.49) and **Troll-based** (0.47–0.60) are the hardest categories for every system.
- R9c's Bangla advantage comes mainly from Religious-Hostility, Troll and Insult.
- The binary decision and the category decisions are almost perfectly consistent for R9c (disagreement 0.003). They are much less consistent for the classical models (B4cal 0.054; C3aug 0.063 / 0.068).
- Per-category F1 values have no confidence intervals in the frozen outputs. Small-support categories (Race, n = 92; Religious, n = 107) are therefore imprecise.

## 11. Spelling robustness (synthetic, linguistically unverified)

![Robustness by severity](../results/coordinated_reporting/figures/F03_robustness_by_severity.png)

**Perturbation sets.** The Banglish perturbations are Model A's **saved** test perturbations; no new Model A benchmark was generated. The Bangla perturbations come from the common frozen Model B generator (`mb2-perturb-1.0`). Competing models scored the identical variants. [Verified: `CF/perturbation_provenance_*.csv`, `CF/perturbation_coverage_*.csv`]

**Coverage (complete / partial / unchanged).**
- Banglish SYN-S2: 1,506 / 25 / 3. TYP-S2: 1,512 / 21 / 1. NAT-S2: 591 / 445 / 498.
- Bangla SYN-S2: 1,488 / 39 / 7. TYP-S2: 1,505 / 27 / 2. NAT: only 8 eligible pairs.

Degradation is computed only on each condition's eligible (changed) cohort, against that same cohort's clean score.

**Multi-label macro-F1 at S2** [Verified: `CR/tables/T05_robustness_core.md`]:

| System · script | SYN-S2 perturbed | SYN-S2 abs. degradation | TYP-S2 perturbed | TYP-S2 abs. degradation | SYN-S2 binary flip rate |
|---|---|---|---|---|---|
| B4cal · Banglish | 0.6364 | 0.0170 | 0.6308 | 0.0226 | 0.035 |
| C3aug · Banglish | **0.6544** | **0.0086** | **0.6591** | **0.0038** | 0.024 |
| R9c · Bangla | **0.6637** | 0.0353 | **0.6614** | 0.0377 | 0.049 |
| C3aug · Bangla | 0.6507 | **0.0124** | 0.6359 | 0.0278 | 0.022 |
| R9 · Bangla | 0.6806 | 0.0239 | 0.6696 | 0.0343 | 0.064 |

**Severity (ML abs. degradation, S1 → S2 → S3).**
- B4cal Banglish SYN: 0.011 → 0.017 → 0.043.
- R9c Bangla TYP: 0.021 → 0.038 → **0.085**.
- C3aug Bangla TYP: 0.008 → 0.028 → 0.023 (**S3 is lower than S2**; the same non-monotonic pattern occurs for the B2b_aug Bangla TYP condition, 0.007 → 0.020 → 0.019, and, among Model A references, for B3aug Banglish SYN, 0.003 → −0.002 → 0.015).

![Perturbed vs degradation](../results/coordinated_reporting/figures/F04_perturbed_vs_degradation.png)

**R_bal** is the mean perturbed ML-F1 over {Banglish, Bangla} × {SYN-S2, TYP-S2} [Verified: `CR/tables/T09`]: C3aug **0.6500**, A+B 0.6481, R9 0.6547, C4 0.6417. P6 (C3aug − A+B) = +0.0019 [−0.010, 0.014], p_Holm 0.776.

**Natural spelling variation (Banglish NAT, n = 1,036 eligible).** B4cal NAT-S2 degradation is 0.0098; C3aug is −0.0033. **Bangla NAT has only 8 eligible pairs** and is flagged `insufficient_support`. It is **not interpreted**.

**Canonical Unicode and formatting (Bangla)** [Verified: `CR/tables/T07`]:
- **U-NFD**, **U-PRECOMPOSED** and **NBSP** spacing produce zero change for every model. These are canonical representation changes, **not spelling mistakes**.
- **ZWJ insertion** reduces ML-F1 by 0.022 for R9, 0.013 for F5c, 0.011 for B2b_aug, 0.009 for C4 and 0.005 for C3aug. R9c is unaffected.

**Family breakdown at S2** (`CR/tables/T08`). The largest R9c drops are keyboard-adjacent (0.058), omission (0.044) and sibilant (0.039) edits. Some families have very small cohorts (ksha/kha n = 38; chandrabindu n = 79) and should be read with caution.

[Interpretation] For the four selected system-script combinations at moderate severity (S2), synthetic spelling variation costs between 0.4 and 3.8 ML-F1 points and flips 2–6% of binary decisions (alternatives range up to 4.2 points, e.g. R9 on Banglish SYN-S2). Degradation **generally increases with severity** but is not monotonic in every condition (see the cases listed above). C3aug degrades less than the specialists, which is consistent with its augmentation. However, augmentation and evaluation share the same generator family, so this advantage is **generator-matched and may be optimistic**. All synthetic variants remain **linguistically unverified** until human review.

## 12. Normalisation results (advisory path only)

[Verified: `CR/tables/T06_normalisation_recovery.md`]

Recovery = normalised-perturbed F1 − perturbed F1. Clean-text cost = clean F1 − normalised-clean F1, so a negative value is a small gain.

| System · script | Normaliser | SYN-S2 ML recovery | TYP-S2 ML recovery | NAT-S2 ML recovery | Clean-text cost |
|---|---|---|---|---|---|
| B4cal · Banglish | N2 (Model A adopted fuzzy) | **+0.0099** | +0.0039 | +0.0111 | −0.0016 |
| B4cal · Banglish | N1 | −0.0017 | −0.0023 | +0.0106 | −0.0012 |
| C3aug · Banglish | Model C N1 | −0.0011 | −0.0038 | −0.0039 | −0.0006 |
| R9c / B2b_aug / F5c / C3aug / C4 / R9 · Bangla | N1 | **0.0000** | **0.0000** | (n = 8, not interpreted) | 0.0000 |

- Bangla N1 recovery is exactly zero. This is the **documented, expected** behaviour of the frozen conservative Bangla dictionary, not an evaluation fault:
  - Model B's validation P3/P4 also gave exactly 0.000.
  - Model C's Bangla N1 dictionary has only 2 safe mappings.
  - Normalised and raw Bangla perturbed predictions are identical (maximum |Δp| = 0.0).
- Model A's N2 SYN-S2 recovery (+0.0099) reproduces its previously reported +0.010.
- Normalised decisions stay **advisory**. No normaliser was promoted to primary.

## 13. Cross-script consistency

![Consistency](../results/coordinated_reporting/figures/F06_cross_script_consistency.png)

[Verified: `CF/consistency_metrics.csv`] These measures use the same 1,534 source pairs; the both-perturbed rows use the eligible cohort.

| System | Condition | n | Binary agreement | Exact category agreement | Mean category Jaccard | Both wrong (binary) |
|---|---|---|---|---|---|---|
| C3aug | clean | 1,534 | **0.976** | 0.805 | 0.892 | 0.031 |
| C4 | clean | 1,534 | 0.978 | 0.819 | 0.907 | 0.035 |
| R9 | clean | 1,534 | 0.948 | 0.669 | 0.807 | 0.019 |
| A+B specialist | clean | 1,534 | 0.946 | 0.573 | 0.739 | 0.015 |
| C3aug | both SYN-S2 | 1,525 | 0.964 | 0.742 | 0.846 | 0.035 |
| C3aug | both TYP-S2 | 1,532 | 0.953 | 0.732 | 0.838 | 0.033 |

[Interpretation]
- C3aug gives much more consistent decisions across the two scripts than the specialist pair.
- Agreement is **not accuracy**. C3aug's higher "both wrong" rate (0.031 vs 0.015) shows that part of its agreement consists of shared errors.
- Paired transliterations do not show how either system behaves on natural mixed-script comments.

**Not available in the frozen outputs** [Not executed]:
- agreement with only one script perturbed;
- normalised-path agreement;
- probability differences;
- the "only one correct" breakdown;
- specialist agreement under perturbation.

These were not computed in reporting, to avoid creating new post-hoc analyses.

## 14. Long-input sensitivity

[Verified: `CF/long_input_metrics.csv`, `CR/tables/T14`]

- **Benchmark recipes were preserved.** BanglaBERT benchmarks truncate at 128 tokens, R9 uses its frozen windowing, and classical models score the whole text.
- **Affected inputs:** R9c 1 (Bangla), F5c 4, R9 4 per script; 0 for every classical model.
- **Common within-limit sensitivity cohort:** 1,530 pairs. Four source pairs were excluded from the sensitivity analysis only; the primary results use all 1,534.
- **Effect:** every system's ML and binary macro-F1 changes by at most 0.0010 (R9c ML: 0.6991 full vs 0.6999 within limit). No material difference.

Model B's held-out benchmark uses truncation, while its deployment export uses overlapping windows. **This benchmark does not validate deployment-time windowed probabilities.**

## 15. Calibration and error analysis

![Calibration](../results/coordinated_reporting/figures/F07_calibration_ece.png)

| System · script | Binary ECE | Binary Brier | ML macro ECE | FPR | FNR |
|---|---|---|---|---|---|
| B4cal · Banglish | **0.0124** | 0.0367 | 0.0212 | 0.051 | 0.045 |
| C3aug · Banglish | 0.0152 | 0.0335 | 0.0213 | 0.049 | 0.039 |
| R9c · Bangla | 0.0193 | **0.0310** | 0.0317 | **0.030** | 0.042 |
| C3aug · Bangla | 0.0159 | 0.0352 | 0.0223 | 0.055 | 0.031 |
| R9 · Banglish / Bangla | 0.0245 / 0.0247 | 0.0429 / 0.0371 | 0.029 / 0.030 | 0.051 / 0.043 | 0.047 / 0.039 |

[Interpretation]
- All selected systems are well calibrated on the internal test (binary ECE ≤ 0.02).
- R9c has the lowest false-positive rate. C3aug errs slightly towards over-flagging on Bangla (FPR 0.055, FNR 0.031).
- Calibration degrades sharply on external data (section 18).
- Reliability curves were not drawn because they would require new aggregation over individual predictions.

## 16. Primary statistical family (Holm-corrected, frozen)

![Comparisons](../results/coordinated_reporting/figures/F08_comparisons_forest.png)

[Verified: `CF/comparisons_primary.csv`]

- Group-cluster bootstrap over 1,534 source pairs, 2,000 replicates, seed 42. Both scripts and all perturbations of a pair are resampled together.
- Block CI = sensitivity analysis over 21 contiguous source-row blocks.
- "SPEC" = B4cal on Banglish and R9c on Bangla.

| ID | Estimand (frozen sign) | Estimate | 95% CI (pair) | Block CI | p (raw) | **p_Holm** | Reading |
|---|---|---|---|---|---|---|---|
| P1 | C3aug − B4cal, clean Banglish ML-F1 | +0.0096 | [−0.0038, 0.0225] | [−0.0063, 0.0255] | 0.156 | 0.468 | not supported |
| P2 | C3aug − R9c, clean Bangla ML-F1 | **−0.0356** | [−0.0551, −0.0163] | [−0.0597, −0.0154] | 0.001 | **0.006** | **R9c better** |
| P3 | C3aug − A+B, balanced clean ML-F1 | −0.0130 | [−0.0265, −0.0009] | [−0.0311, 0.0035] | 0.037 | 0.148 | not supported after Holm |
| P4 | Banglish SYN-S2 degradation, C − A (+ = C degrades more) | −0.0085 | [−0.0215, 0.0048] | [−0.0211, 0.0027] | 0.201 | 0.468 | not supported |
| P5 | Bangla SYN-S2 degradation, C − B | **−0.0229** | [−0.0404, −0.0051] | [−0.0506, −0.0050] | 0.009 | **0.045** | **C3aug degrades less** |
| P6 | R_bal, C − A+B | +0.0019 | [−0.0100, 0.0143] | [−0.0170, 0.0208] | 0.776 | 0.776 | not supported |

**Significance vs practical importance** [Interpretation]:
- P2 (3.6 ML points) is both significant and practically meaningful.
- P5 (2.3 points less degradation) is significant, but only just (p_Holm 0.045). It is generator-matched and does not overturn R9c's higher absolute perturbed F1.
- **P3** shows why the two columns must be read together: its ordinary 95% interval excludes 0, but that interval is not multiplicity-adjusted; the Holm-adjusted test (p_Holm 0.148) is not significant, so the primary-family conclusion is **inconclusive**.
- No primary result supports equivalence; no equivalence test was predeclared. Numerical closeness (P1, P6) and non-significance are not evidence of equivalence.

## 17. Secondary and descriptive comparisons

**Secondary family** (Holm-corrected) [Verified: `CF/comparisons_secondary.csv`]:

| ID | Estimand | Estimate | 95% CI | p_Holm |
|---|---|---|---|---|
| S1 | binary macro-F1 Banglish, C3aug − B4cal | +0.0046 | [−0.0026, 0.0117] | 1.000 |
| S2 | binary macro-F1 Bangla, C3aug − R9c | −0.0072 | [−0.0190, 0.0046] | 1.000 |
| S3 | balanced binary macro-F1, C3aug − A+B | −0.0013 | [−0.0085, 0.0055] | 1.000 |
| S4 | TYP-S2 Banglish ML degradation, C3aug − B4cal | **−0.0188** | [−0.0322, −0.0049] | **0.030** |
| S5 | TYP-S2 Bangla ML degradation, C3aug − R9c | −0.0099 | [−0.0278, 0.0085] | 1.000 |
| S6 | worst-script clean ML-F1, C3aug − A+B | +0.0096 | [−0.0054, 0.0210] | 1.000 |

**Descriptive comparisons** (intervals only, no hypothesis test) [Verified: `CF/comparisons_descriptive.csv`]:

| ID | Estimand | Estimate | 95% CI |
|---|---|---|---|
| D1 | C4 − C3aug, balanced ML | +0.0031 | [−0.0046, 0.0116] |
| D2 | R9 − C3aug, balanced ML | +0.0240 | [0.0065, 0.0409] |
| D3 | R9 − A+B, balanced ML | +0.0110 | [−0.0034, 0.0247] |
| D4 | B2b_aug − R9c, Bangla ML | −0.0288 | [−0.0493, −0.0100] |
| D5 | F5c − R9c, Bangla ML | −0.0431 | [−0.0632, −0.0233] |
| D6 | R9 − C3aug, R_bal | +0.0046 | [−0.0112, 0.0193] |

**Chronology.**
- The coordinated protocol was frozen **after** Model A's earlier test evaluation but **before** any Model B/C held-out scoring.
- No exploratory comparisons were added; all 18 estimands are the frozen plan.
- Pair-bootstrap intervals do **not** include training-seed uncertainty.

## 18. External overlap and evaluation

![External](../results/coordinated_reporting/figures/F09_external_binary.png)

[Verified: `CF/external_results.csv`, `CF/external/*.csv`, `CF/external_summary.json`, `CF/external_boc_heldout_overlap.csv`]

The external evaluation is binary only; the category schemes differ. All thresholds are frozen, and external results influence nothing.

**Overlap checks.**
- **Exact** = identical text.
- **Normalised** = NFKC, lower-case, mentions/URLs/non-letters removed.
- **Near-duplicate** = character 3–5-gram TF-IDF cosine ≥ 0.90.

| Dataset | Script | Status | Rows | Exclusions | Cohort | Licence |
|---|---|---|---|---|---|---|
| TB-OLID | Banglish | eligible under the frozen plan (labelled independent there; independence rests on surface-overlap screening only) | 5,000 | 5 (Model A's saved flags; 0 held-out overlap) | 4,995 | AGPL-3.0 |
| Mendeley 58sff5bdxd | Banglish | **exploratory only** (shared origin with ToxiScan) | Model A post-exclusion set | dev + held-out + internal (Model A flags) | 4,453 | CC BY 4.0 |
| BOC | Bangla | eligible (dev overlap 0.78% < 1%) | 44,001 | 344 dev + **47 held-out**; 1 row is in both, so **390 unique** (44,001 − 390 = 43,611). Held-out match types: 3 exact, 32 normalised, 44 near-duplicate (categories overlap; 47 rows have any match) | 43,611 | CC BY 4.0 as documented in the Model B external loader (`src/toxiscan/model_b/phase2/external.py`); not restated in the evaluation outputs |
| Karim v2 | Bangla | **excluded** (2.2% dev overlap > 1% policy) | — | — | not scored | — |

**Results** (binary):

| Dataset | Model | Source | n | Binary macro-F1 | Precision | Recall | FPR | ECE |
|---|---|---|---|---|---|---|---|---|
| TB-OLID | C3aug | Model C saved predictions, re-aggregated | 4,995 | 0.606 | 0.568 | 0.869 | 0.601 | 0.259 |
| TB-OLID | C4 | re-aggregated | 4,995 | 0.608 | 0.568 | 0.863 | 0.595 | 0.265 |
| TB-OLID | R9 | re-aggregated | 4,995 | 0.573 | 0.550 | 0.910 | 0.676 | 0.325 |
| TB-OLID | B4cal | **Model A saved aggregate** (no rows) | 4,995 | 0.609 | — | — | — | — |
| Mendeley | C3aug | Model C **new** scoring (exploratory) | 4,453 | 0.633 | 0.623 | 0.819 | 0.538 | 0.205 |
| Mendeley | C4 | new scoring | 4,453 | 0.623 | 0.616 | 0.809 | 0.547 | 0.225 |
| Mendeley | R9 | new scoring | 4,453 | 0.623 | 0.615 | 0.833 | 0.565 | 0.283 |
| Mendeley | B4cal | Model A saved aggregate | 4,453 | 0.626 | — | — | — | — |
| BOC | **R9c** | Model B saved predictions, re-aggregated | 43,611 | **0.831** | 0.869 | 0.908 | 0.258 | 0.094 |
| BOC | B2b_aug | re-aggregated | 43,611 | 0.783 | 0.845 | 0.859 | 0.298 | 0.080 |
| BOC | F5c | re-aggregated | 43,611 | 0.785 | 0.828 | 0.903 | 0.354 | 0.129 |
| BOC | C3aug | Model C saved predictions, re-aggregated | 43,611 | 0.786 | 0.840 | 0.877 | 0.316 | 0.075 |
| BOC | C4 | re-aggregated | 43,611 | 0.785 | 0.846 | 0.863 | 0.297 | 0.079 |
| BOC | R9 | re-aggregated | 43,611 | 0.794 | 0.844 | 0.886 | 0.310 | 0.115 |

**Paired BOC comparison.** C3aug − R9c binary macro-F1 = **−0.0450** [−0.0491, −0.0410]. This is a paired row bootstrap over 2,000 replicates on the verified common B/C cohort, and it is exploratory.

[Interpretation]
- **Shift.** External performance falls sharply for every system. Banglish FPR is 0.54–0.68, and predicted-toxic rates of 0.68–0.79 exceed the true positive rates of 0.48–0.52.
- **Causes.** This reflects both distribution shift and label-definition mismatch. OLID-style "offensive" and BOC "bully" labels are not ToxiScan toxicity.
- **TB-OLID comparison.** The C3aug vs B4cal comparison is **unpaired**: Model A has only an aggregate result, although on the same post-exclusion cohort.
- **Mendeley.** It is **not independent** evidence.
- **BOC.** R9c retains a clear advantage over C3aug on Bangla, consistent with internal P2.
- **Comparison with Model B's earlier report.** Model B Phase 2 reported R9c BOC = 0.831 on 43,657 rows, before the held-out overlap check. The new held-out exclusion removed 46 further rows without changing the result to three decimals.

## 19. Development-to-test gaps

![Dev vs test](../results/coordinated_reporting/figures/F02_dev_vs_test.png)

[Verified: `CR/tables/T16_dev_vs_test.md`. Development = the validation partition (n = 1,532); test = n = 1,534. Sources: `artifacts/phase3/figures/data/f14_validation_vs_test.csv` (Model A), `artifacts/model_b/phase2/metrics/validation_clean_metrics.csv`, `artifacts/model_c/phase2/metrics/validation_clean_metrics.csv`.]

| System · script | Validation ML-F1 | Test ML-F1 | Δ ML | Validation binary | Test binary | Δ binary |
|---|---|---|---|---|---|---|
| B4cal · Banglish | 0.6653 | 0.6532 | −0.012 | not extracted | 0.9518 | — |
| R9c · Bangla | 0.7046 | 0.6991 | −0.006 | 0.9556 | 0.9641 | +0.009 |
| C3aug · Banglish | 0.6697 | 0.6628 | −0.007 | 0.9517 | 0.9563 | +0.005 |
| C3aug · Bangla | 0.6745 | 0.6635 | −0.011 | 0.9491 | 0.9570 | +0.008 |
| R9 · Bangla | 0.6862 | 0.7038 | +0.018 | 0.9458 | 0.9589 | +0.013 |

[Interpretation]
- Gaps are small: within ±0.02 for every candidate. Selected models lose about 0.6–1.2 ML points, and binary F1 is slightly higher on test.
- This is consistent with limited selection optimism from repeated validation use. It does **not** rule out shared-source optimism, because validation and test come from the same corpus.
- **Retained diagnostic (C3aug source-block, from Model C Phase 2).** Group-random ML-F1 0.6761 vs corrected block-held-out ML-F1 0.5010, a gap of 0.1751. This is a **diagnostic row-block gap**, not a verified independent-source causal effect. It warns that performance on genuinely new sources may be much lower than these internal results.

## 20. Resource and licensing considerations

The figures below are documented export measurements from earlier phases, taken in separate sessions. **No new timing was measured.** Peak working set and additional RSS are reported separately and are never mixed.

| Bundle | Disk | Median single-call CPU latency (export) | Memory (definition) | Licence of weights | Source |
|---|---|---|---|---|---|
| Model A `modelA_v1` (B4cal) | — | 6.4 ms | additional RSS on load 11 MiB | no third-party weights | `MODEL_C_PHASE_2_REPORT.md` cross-model table |
| Model B `modelB_v1` (R9c) | 421 MB | 20.8 ms | RSS increase ~1.26 GB | **CC BY-NC-SA 4.0 (non-commercial)** | `MODEL_B_PHASE_2_REPORT.md` |
| Model B fallback (B2b_aug) | 13 MB | 1.8 ms | RSS increase ~0.20 GB | no third-party model weights; dependency licences not audited here | same |
| Model C `modelC_v1` (C3aug) | 19.2 MiB | 3.1 ms (3.0 ms in the cross-model table; F10 uses 3.0) | peak RSS 724 MiB | no neural weights; component and dependency licences not audited here | `MODEL_C_PHASE_2_REPORT.md` |
| Model C alt R9 | 1,075 MiB | 23.0 ms | peak RSS 3,086 MiB | XLM-R MIT | same |

**Run time in this evaluation (CPU fp32, batch scoring of the whole benchmark: clean plus all perturbation conditions).** R9 749.7 s; F5c 447.7 s; R9c 345.0 s; C3aug 13.4 s; C4 12.4 s; B2b_aug 7.6 s. These are wall-clock stage times from the ledger. They are **not comparable** with the export single-comment latencies in the table above (different workload, batching and sessions), and **the evaluator process's own CPU and memory measurements are unavailable** (deviation DEV-P2R2-1); none were estimated or reconstructed.

![Performance vs latency](../results/coordinated_reporting/figures/F10_performance_vs_latency.png)

[Interpretation]
- On the documented export measurements, C3aug is about 7× faster per call than R9c and about 20× smaller on disk (sizes were reported as MB and MiB in different documents, so the ratio is approximate).
- **Licensing must be separated into four questions, and only part of the first has been examined:**
  1. *Model-weight licensing* (documented): R9c's BanglaBERT-derived weights are CC BY-NC-SA 4.0, i.e. non-commercial academic use only; C3aug and B4cal contain no third-party neural weights.
  2. *Dataset licensing*: the ToxiScan corpus is CC BY 4.0 (Mendeley 10.17632/23dp3t88vk.1); external datasets carry their own licences (TB-OLID AGPL-3.0). No audit of how dataset licences propagate to trained models or derived artifacts has been done.
  3. *Dependency licensing*: Python packages and any normaliser resources used at inference have **not** been audited in this evaluation.
  4. *Use*: the models are suitable for academic demonstration. Potential commercial deployment would need a separate licensing review and the safety validation that is still pending.
- The specialist pair needs a router plus two models, but makes only one call per comment.

## 21. Frozen candidate retention

**The selected models are unchanged: Model A = B4cal, Model B = R9c, Model C = C3aug.** No threshold, calibration, normaliser, export bundle or candidate role was changed. [Verified: ledger `selected_unchanged`; protected-file audit]

**Held-out leaders (reported, not acted on):**
- clean Bangla ML: R9 0.704 > R9c 0.699;
- clean Banglish ML: R9 0.6706 > C4 0.6637 > ENS 0.6630 > C3aug 0.6628 > B3o 0.6587 > … > B4cal 0.6532;
- clean Banglish binary: C3aug 0.956;
- clean Bangla binary: R9c 0.964;
- Model C balanced ML: R9 0.687;
- R_bal: R9 0.655.

[Recommendation] Treat R9's numerical held-out lead, and C4's numerical closeness to C3aug (D1 interval includes 0; equivalence is not demonstrated), as **future research questions**. Each would require a new development protocol and an independent evaluation set. Test results must not become selection data.

## 22. Research limitations

1. Model A's held-out evaluation took place earlier. Its numbers here are reused, not new.
2. The shared test partition was not pristine at project level.
3. Pre-split EDA and an incidental aggregate newline-count exposure occurred earlier.
4. Model C's accidental access to a Model A test summary happened after Model C's candidate selection was frozen.
5. No evidence of test-driven candidate selection was found.
6. The validation partition was reused repeatedly during development.
7. The Bangla data consist of **transliterated paired representations**, not an independently collected native-Bangla corpus.
8. Synthetic spelling perturbations have **not** been human-validated.
9. Natural Bangla spelling evidence is minimal: NAT has n = 8 and is not interpreted.
10. Fresh Banglish, native-Bangla and mixed-script data are **pending**.
11. Pair-bootstrap intervals do not capture neural training-seed uncertainty.
12. Source-row blocks are not confirmed independent sources.
13. Model B's deployment long-input policy (overlapping windows) differs from its truncation benchmark.
14. Model C's standalone package still needs source dependencies and `label_definitions.json`.
15. Model B's BanglaBERT-based weights are restricted to **non-commercial** use (CC BY-NC-SA 4.0).
16. No production-safety or automatic-moderation guarantee is established. All predictions remain **advisory**.
17. Augmentation and evaluation perturbations share generator families, so the robustness advantages are generator-matched.
18. External label definitions differ from ToxiScan's, and Mendeley shares its origin with ToxiScan.
19. Chronology: the comparison protocol was frozen after Model A's test results were known, but before any B/C held-out scoring.

## 23. Human review and fresh-data status

- **Human linguistic review of perturbations: pending.** [Not executed]
- **Fresh Banglish, native-Bangla and mixed-script data collection and evaluation: pending.** [Not executed]

Successful internal held-out evaluation does **not** substitute for either.

## 24. Execution deviations

| ID | Deviation | Impact |
|---|---|---|
| DEV-P2R2-1 | The resource sampler matched only the venv launcher process (PID 17464), not the interpreter child (PID 23000). Evaluator per-process peak memory and CPU time were **not recorded**; only system-wide free RAM (2,952–4,713 MB) and disk were captured. | Resource reporting only. Measurements cannot be recreated without a second run, which is prohibited, so none are estimated. |
| DEV-P2R2-2 | The new reporting code lives in `scripts/finalisation_reporting/` (outside the frozen tree). Two coding errors were found and fixed before any evidence was written: a wrong `thresholds()` call signature and an over-broad pair-ID key pattern. | None. Both scripts read saved files only. |
| DEV-P2R2-3 | Figure F10 initially plotted B4cal's bare-classifier latency (2.4 ms). It was corrected to the documented export single-call latency (6.4 ms), so that bare and full-pipeline latencies are not mixed. | Reporting only. |
| History | **v0** (COORD-20261213-01) stopped at the engineering check: B4cal thresholds were applied to all Model A systems. **rev1** (COORD-20261213-02) stopped at the engineering check: RD-2, pickled object arrays in Model C's external file. **Neither accessed held-out content.** No ledger existed before this run. Evidence: `coordinated_prompt2_logs/engineering_check_stop*.json`, `pretest/history/`. | Preserved; no impact on this run. |

No automatic retries, restarts, lock removal, ledger resets or separate B/C evaluators occurred.

## 25. Output inventory and checksums

**Evaluation outputs** (`CF/`; checksums in `CF/output_checksums.json`, SHA-256 `b6380f9d…`, 29 files):
- **Predictions:** `predictions/{MODEL_A_saved, R9c, B2b_aug, F5c, C3aug, C4, R9}.npz`.
- **Labels and thresholds:** `test_labels_pair_aligned.npz`, `model_a_thresholds_used.json`.
- **Perturbations:** `perturbation_{provenance,coverage}_{banglish,bangla}.csv`.
- **Metrics:** `{clean,robustness,consistency,long_input}_metrics.csv`.
- **Comparisons:** `comparisons_{primary,secondary,descriptive}.csv`.
- **Run records:** `internal_run.json`, `internal_output_checksums.json` (21 files, SHA-256 `5e06bb95…`), `coordinated_run.json`.
- **External:** `external_results.csv`, `external/{tb_olid,mendeley_58sff5bdxd,boc}_results.csv`, `external_boc_heldout_overlap.csv`, `external_summary.json`.
- **Ledger:** `coordinated_test_ledger.jsonl` (SHA-256 `ae287e05…`).
- **Lock:** `coordinated_evaluation.lock`.

**Reporting assets** (`CR/`; hashes in `CR/assets_manifest.json`):
- `tables/T01–T17` (CSV + Markdown);
- `figures/F01–F10` (PNG);
- `post_run_verification.json`.

**Logs** (`artifacts/finalisation/coordinated_prompt2_logs/`):
- `opening_checks_rev2.out`;
- `audit_p2r2_open.out`, `audit_p2r2_close.out`;
- `preflight_only_rev2_COORD-20261213-03.out`;
- `coordinated_run_COORD-20261213-03.out`;
- `resource_samples_COORD-20261213-03.csv`;
- `post_run_verification.out`.

## 26. Final integrity verification

See the closing audit in `coordinated_prompt2_logs/audit_p2r2_close.out` and `pretest/audit/audit_p2r2_close.json`.

The closing audit ran at 23:38:12. [Verified]

| Check | Result |
|---|---|
| Protected files (vs. opening set of 1,785) | **0 changed, 0 missing.** 2 expected **new** files were added: the reporting scripts `scripts/finalisation_reporting/{verify_coordinated_outputs,build_coordinated_report_assets}.py`. These are new artifacts, not modifications. |
| Original datasets (`Banglish.xlsx`, `Bangla.xlsx`, `Banglish.ipynb`) | unchanged; match the project and published hashes |
| Shared split / fingerprint / inner split | unchanged (7,092 / 1,532 / 1,534; fingerprint `5e6569af…`; DEV_SEL 722, DEV_CAL 717 identical) |
| Model A | export, frozen candidates, original test ledger (28/28 outputs) and saved predictions unchanged |
| Model B / Model C | frozen candidates, export pins and validation ledgers unchanged; `model_b/phase2/final_test` still empty; `model_c/phase2/final_test` absent. No separate B/C evaluator was run. |
| Evaluator source and manifest rev2 | 174/174 entries match |
| Readiness / failure policy / authorisation | `1ee5244b…` / `fa16b96f…` / `fd10db1c…`, all unchanged |
| Dependency lock | environment identical to the lock (149 packages) |
| Coordinated ledger | chain valid; state `completed`; exactly 1 `evaluation_started`; 1 terminal event |
| Output checksums | internal 21/21 and final 29/29 re-verified after reporting |
| v0 / rev1 / rev2 evidence | `pretest/history/rev1/SHA256SUMS.txt` 17/17 OK; v0 history (11 files) present; rev2 evidence and logs preserved |
| Model fitting / rescoring | no neural or classical training; Model A not rescored; no additional held-out execution |
| Django / Git | not started / none performed |

**Tests.** The finalisation test suite (`tests/test_finalisation_pretest.py`) was **not** re-run after the evaluation. It exercises synthetic evaluator runs designed for the pre-evaluation state. The verification above uses read-only checks instead.

## 27. Remaining owner actions

1. Review this report and `ABC_FINAL_COMPARATIVE_ANALYSIS.md`.
2. Decide whether to accept the evaluation as final, given deviation DEV-P2R2-1 (missing per-process resource data).
3. Arrange the human linguistic review of synthetic perturbations, and fresh-data collection.
4. Decide whether R9 / C4 warrant a future development protocol. They cannot be selected from these results.
5. Remaining finalisation workflow (correction, Prompt 3A):
   - **Prompt 3A**: reporting corrections, fresh-data audit and human-validation preparation (no model inference).
   - **Prompt 3B**: analysis of genuine completed human annotations and the fresh-data evaluation (owner authorisation required).
   - **Prompt 4**: consolidated documentation and portable integration handover.
   - **Prompt 5**: GitHub preparation and owner-reviewed release.
6. Django implementation belongs to another teammate and is outside this workflow. No Git operations were performed.
