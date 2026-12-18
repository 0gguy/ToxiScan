# Model card — Model C: C3aug (unified Banglish / Bangla model)

> **Repository note.** These documents were written in the research workspace. In this repository, `CF/` = `research/results/coordinated_final/`, `CR/` = `research/results/coordinated_reporting/`, `docs/final/` = `docs/`, `handover/toxiscan_inference/` = `toxiscan_inference/`. Other `artifacts/…` and `reports/…` paths refer to the **owner's local research archive** and are intentionally not included here (see `research/README.md`).

*Research prototype, CSE 466 academic project. Advisory only.*

| | |
|---|---|
| **Selected candidate** | **C3aug** (`modelC_union_lr_aug`), model version `modelC-modelC_union_lr_aug`, export `modelC_v1` (`manifest` SHA-256 `5e76a97a…`). Alternatives (not selected, not in the handover): `modelC_v1_alt_C4` (union SVM), `modelC_v1_alt_R9` (XLM-R) |
| **Architecture** | union word (1–2-gram) + character (`char_wb` 2–5-gram) TF-IDF → logistic regression (binary C = 16; categories one-vs-rest C = 4; balanced; liblinear); trained on both script instances **plus ≈ 14,148 synthetic spelling variants** (Model A and Model B generators); Platt calibration from out-of-fold scores (policy K0); global thresholds |
| **Intended input** | one comment in **Banglish or Bangla script** (one model for both), ≤ 2,000 characters |
| **Supported / unsupported** | Supported: Banglish, Bangla. Scored with a warning: mixed-script (only a constructed diagnostic supports it) and English-only. **Not scored:** empty, non-string, > 2,000 characters, mostly other scripts (`unsupported_script`), no Bengali/Latin letters (`unsupported_no_letters`) |
| **Training data** | both columns of the ToxiScan corpus (CC BY 4.0, DOI 10.17632/23dp3t88vk.1): shared split train partition, 7,092 pairs → 14,184 instances (the Bangla instance is a **transliteration** of the Banglish one: one source, not two independent observations) plus synthetic variants |
| **Labels / order** | `is_toxic` plus nine categories: Vulgar-based, Religious-Hostility, Troll-based, Insult-based, Loathe-based, Threat-based, Race-based, Sexual-based, Political-Chaos (nine non-mutually-exclusive toxicity categories, with separate category predictions; probabilities are not a softmax and need not sum to one; the binary prediction is a separately learned output) |
| **Outputs** | binary probability/decision/threshold, nine category probabilities/decisions/thresholds, detected script and Bengali-letter share, informational N1 path, warnings, review reasons |
| **Frozen thresholds / calibration** | binary 0.5; every category 0.3; Platt scaling per output (`model/calibration.json`) |

## Performance
| Evidence | Banglish binary / ML | Bangla binary / ML | Balanced ML |
|---|---|---|---|
| Validation (n = 1,532 pairs) | 0.9517 / 0.6697 | 0.9491 / 0.6745 | 0.6721 |
| **Held-out test (n = 1,534 pairs) — first-time, scored once** | **0.9563 / 0.6628** | **0.9570 / 0.6635** | ≈ **0.6632** (binary 0.9566) |
Per-category test F1 (Banglish / Bangla): Vulgar 0.748/0.747, Religious-Hostility 0.787/0.811, Troll 0.514/0.504, Insult 0.620/0.618, Loathe 0.492/0.481, Threat 0.679/0.700, Race 0.714/0.713, Sexual 0.728/0.697, Political-Chaos 0.683/0.699.
Versus the specialists: Banglish ML-F1 +0.010 over B4cal (**not statistically established**, CI [−0.004, +0.023]); Bangla ML-F1 **−0.036 vs R9c (significant)**; balanced −0.013 vs the A+B reference (inconclusive after Holm correction). Equivalence with the specialists is **not demonstrated**.
R9 (XLM-R alternative) scored higher on several held-out metrics (balanced ML 0.6872) but failed the frozen development eligibility rule and was **not promoted**.

## Robustness and consistency (synthetic, linguistically unvalidated; generator-matched to its augmentation)
ML-F1 at S2: Banglish 0.663 → 0.654 (SYN) / 0.659 (TYP); Bangla 0.663 → 0.651 / 0.636; 2.2–3.1% of binary decisions flip. It degrades significantly less than R9c on Bangla SYN-S2 and than B4cal on Banglish TYP-S2; absolute perturbed Bangla score remains below R9c's. Same binary decision on both scripts of a pair: 97.6% (A+B reference 94.6%); same category set 80.5% (57.3%) — includes shared errors. Conservative N1 normaliser (validation, Model C Phase 2): recovers ≈ 0.002 ML-F1 on Banglish SYN-S2 (not significant) and exactly 0 on Bangla.

## External evaluation (binary, exploratory)
TB-OLID (Banglish): 0.606 (FPR 0.601, ECE 0.259). Mendeley 58sff5bdxd (not independent): 0.633 (FPR 0.538). BOC (Bangla): 0.786 (FPR 0.316). Strong over-flagging and label-definition mismatch.

## Known failure modes and limitations
Weakest categories Troll-based and Loathe-based; large drop on new source blocks (ML-F1 0.676 → 0.501 in the corrected diagnostic); heavy over-flagging on external data; mixed-script behaviour backed only by 110 constructed items; English-only text scored but unvalidated; long inputs are limited by the 2,000-character cap; augmentation advantage may be optimistic; the unified model is below the Bangla specialist on Bangla.

## Dependencies and resources
scikit-learn 1.9.1, numpy 2.5.5, scipy 1.18.1, joblib 1.6.0, pandas 3.1.2, regex 2026.12.2, emoji 2.16.0; CPU only, offline; **no neural weights** (the package does not need PyTorch for Model C). Source modules from the research package and `label_definitions.json` are required. **Earlier export benchmark** (`reports/MODEL_C_PHASE_2_REPORT.md`, one session): 19.2 MiB, load 2.2 s, median / p95 single call 3.1 / 6.2 ms, batch 0.38 ms per item, peak RSS 724 MiB. Not a controlled comparison.

## Licence and use
No third-party model weights (scikit-learn BSD-3-Clause; bundle states "Research prototype (CSE 466 academic project)"). Trained on a CC BY 4.0 dataset (attribution; propagation to the model unreviewed). **No project licence has been chosen.** Intended for **academic research and demonstration**; commercial deployment not cleared.

## Human oversight
Advisory only. Every flagged comment and every comment with a review reason (uncertainty band 0.35–0.65, binary/category disagreement, normalisation changes a decision, Threat-based, mixed-script or English-only warning) goes to a human moderator. No automatic sanction.
