# ToxiScan — Consolidated Research Report

> **Repository note.** These documents were written in the research workspace. In this repository, `CF/` = `research/results/coordinated_final/`, `CR/` = `research/results/coordinated_reporting/`, `docs/final/` = `docs/`, `handover/toxiscan_inference/` = `toxiscan_inference/`. Other `artifacts/…` and `reports/…` paths refer to the **owner's local research archive** and are intentionally not included here (see `research/README.md`).

**Banglish Toxicity and Hate Speech Detector: Testing How Spelling Variation Affects Comment Moderation**
CSE 466 Python Based Project Development, East Delta University. Project owner: Masnoon Mohammad Tahseen Islam.
Compiled 2026-12-16 (Finalisation Prompt 4) from the project's saved reports and result tables. No new experiment was run for this document.

> **How to read the evidence labels.** *Verified* = checked against a saved result table (path given). *Reused* = Model A's held-out numbers, known before the
> comparison protocol was frozen. *First-time* = Model B/C held-out numbers, obtained once in run `COORD-20261213-03`. *Validation* = development-partition finding.
> *Descriptive* = reported but not used to choose or change anything. *Exploratory* = external datasets with different label definitions. *Not executed* = planned or proposed but not done.
> Paths such as `CF/…` mean `artifacts/finalisation/coordinated_final/…`; `CR/…` means `artifacts/finalisation/coordinated_reporting/…`.
> The map from every claim to its file is in [RESEARCH_EVIDENCE_INDEX.md](RESEARCH_EVIDENCE_INDEX.md).

---

## 1. Abstract

**Problem.** Banglish — Bengali written in Latin letters — has no standard spelling (*bhalo / valo / balo*, *tomar / tmr*). A moderation model trained on one set of
spellings may miss the same insult written differently, or flag harmless text that looks unusual. ToxiScan asks how much spelling variation hurts automated detection of
toxic and hateful comments in Banglish and Bangla, and what can be done about it.

**Approach.** Three selected models were built and compared on one corpus of 10,158 retained comment pairs (each a Banglish comment and its Bangla-script transliteration),
using one shared, leakage-controlled split: **Model A** (Banglish specialist: calibrated linear SVM on word + character TF-IDF, *B4cal*), **Model B** (Bangla specialist:
fine-tuned BanglaBERT, recalibrated, *R9c*) and **Model C** (one unified TF-IDF logistic regression for both scripts, trained with spelling augmentation, *C3aug*).
Each makes a binary toxic/non-toxic decision and nine non-mutually-exclusive toxicity categories, with separate category predictions (the binary prediction comes from its own learned output and can disagree with the categories). Candidates were chosen on development data under predeclared rules; thresholds and
calibration were frozen; the held-out test partition (1,534 pairs) was then scored once for Models B and C (Model A's earlier test result was reused).

**Main verified findings.**
- Binary detection is strong on the internal test set (macro-F1 0.952–0.964); category detection is harder (multi-label macro-F1 0.653–0.699). Troll-based and Loathe-based are the weakest categories for every system.
- The Bangla specialist is **significantly better** than the unified model on Bangla (ML-F1 0.699 vs 0.664; difference −0.036 for the unified model, Holm p = 0.006).
- On Banglish the unified model is numerically ahead of the specialist (0.663 vs 0.653) but the difference is **not statistically established** (CI −0.004 to +0.023).
- Synthetic spelling variation reliably hurts moderation (0.4–3.8 category-F1 points at moderate severity; 2–6% of binary decisions flip). The unified model degrades less in some conditions, but the Bangla specialist still scores higher in absolute terms on perturbed Bangla.
- The unified model is far more consistent across the two scripts (97.6% vs 94.6% same binary decision), partly because it shares mistakes.
- External data show large distribution shift and label-definition differences: binary macro-F1 falls to 0.57–0.63 on Banglish sets (false-positive rates 54–68%).

**Limitations.** The Bangla text is a *transliteration* of the Banglish text, not independent native Bangla; spelling perturbations are synthetic and linguistically unvalidated; augmentation and test perturbations share generator families;
the test partition is not pristine at project level; a fresh-data evaluation was **not executed**; model outputs are advisory and no production-safety guarantee exists.

---

## 2. Introduction and problem statement

**Banglish.** Bengali is commonly typed in Latin letters on social media. There is no orthography: one word has many spellings (*tomar*, *tmr*, *tumar*), vowels are dropped,
letters repeat, English words are phonetically spelled, and the same text may mix Bengali and Latin scripts.

**Two scripts, one language.** The same comment can appear in Bangla script or in Banglish. A moderation system for a Bangladeshi audience must meet both, and mixed-script comments.

**Tasks.**
- *Binary toxicity detection:* is the comment toxic or not? In the **dataset's ground truth**, `is_toxic = 1` when at least one of the nine toxicity categories is positive. The exported models, however, predict the binary label and the categories through **separately learned outputs (heads)**: a binary prediction is **not** calculated from the predicted categories, so binary and category predictions can disagree.
- *Multi-label classification:* which of nine categories apply? There are **nine non-mutually-exclusive toxicity categories, with separate category predictions** (a comment may have zero, one or several; category probabilities are not a softmax and need not sum to one): Vulgar-based, Religious-Hostility, Troll-based, Insult-based, Loathe-based, Threat-based, Race-based, Sexual-based, Political-Chaos.

**Why spelling matters.** Models see surface forms. A bag-of-character-n-grams model sees a different feature set for *faltu* and *faltoo*; a subword tokenizer splits them differently. If a model
learned the toxic spelling but not its variant, a moderator's tool would be easy to evade or would behave inconsistently.

---

## 3. Research objectives and questions

The questions below are those the project actually posed and reported on (see `reports/ABC_FINAL_COMPARATIVE_ANALYSIS.md` §7 and the frozen protocols); no hypothesis was added afterwards.

| # | Question | Where answered |
|---|---|---|
| Q1 | Does spelling variation affect toxicity moderation? | §9.4 |
| Q2 | How well can a Banglish specialist (Model A) perform? | §9.1 |
| Q3 | How well can a Bangla specialist (Model B) perform? | §9.1 |
| Q4 | How well can one unified model (Model C) perform on both scripts? | §9.1 |
| Q5 | What are the specialist-versus-unified trade-offs (accuracy, robustness, consistency, cost)? | §9.2–9.7, §10 |
| Q6 | Do normalisation and spelling augmentation help? | §9.4 |
| Q7 | How well do the models generalise to external data? | §9.6 |

---

## 4. Dataset and preprocessing

**Source.** The ToxiScan corpus (Mendeley Data, DOI 10.17632/23dp3t88vk.1, CC BY 4.0 as recorded in the Model B Prompt 1 report; the local files matched the published SHA-256 values).
`Banglish.xlsx` and `Bangla.xlsx` each hold **10,234** rows × 11 columns (text, nine category labels, `Non-Toxic`) with identical labels row by row. Labels come from majority voting per the public description;
per-annotator votes are not released and the annotator count and transliteration method are **not verified**. The platform, consent and collection provenance of the comments are not documented in the data record.
[Verified: `reports/PHASE_1_REPORT.md` §2, §6; `reports/MODEL_B_PHASE_1_REPORT.md` §5]

**The Bangla file is a transliteration.** Evidence: English words appear phonetically spelled in Bangla script; Latin diacritics leak into the Bangla text; word counts correlate at r = 0.9999.
The Bangla column is therefore a **transliterated representation of the Banglish comments, not an independently collected native-Bangla corpus.** Consequently the two script versions
of a comment are **not two independent observations**: they share one source, one annotation event and one set of labels. All models are evaluated at the level of 1,534 test *pairs*;
Model C's 3,068 test texts are 1,534 comments each seen twice, and every bootstrap resamples pairs, never single texts. Model B's Bangla scores reflect a transliterator's output rather than natural Bangla writing.

**Cleaning.** A stable `pair_id` was created before any removal. Duplicate detection used derived keys only (original text is never modified). **10,234 → 10,158 retained; 76 unique pairs excluded:**

| Exclusion reason | Pairs |
|---|---|
| redundant exact copy (identical in both scripts, same labels; first copy kept) | 51 |
| conflicting-label duplicate group (11 groups; whole group quarantined) | 22 |
| contradictory annotation (toxic label plus `Non-Toxic = 1`) | 2 |
| unlabelled (no label set) | 1 |
| missing/empty text; invalid label value | 0; 0 |

The earlier exploratory analysis had looked only at the Banglish file and found 12 conflicting-duplicate pairs; checking both scripts found 22. No label was changed or guessed;
no spelling normalisation, stemming or stop-word removal was applied to the data. Fifteen pairs have suspected alignment problems (14 emoji-only Bangla sides) and were kept and flagged.

**Class distribution (retained, n = 10,158).** Toxic 5,075 (49.96%); non-toxic 5,083. Per category: Insult-based 1,793 (17.65%), Vulgar-based 1,560 (15.36%), Sexual-based 1,523 (14.99%), Loathe-based 1,394 (13.72%),
Threat-based 1,004 (9.88%), Troll-based 998 (9.82%), Political-Chaos 947 (9.32%), Religious-Hostility 714 (7.03%), Race-based 615 (6.05%). The authoritative category order used by every model, export and output is
**Vulgar-based, Religious-Hostility, Troll-based, Insult-based, Loathe-based, Threat-based, Race-based, Sexual-based, Political-Chaos** (`artifacts/data/label_definitions.json`).

**Shared split.** One manifest (`artifacts/splits/split_manifest.csv`, SHA-256 `d274ed7c…0e20`; fingerprint `5e6569af…a78c`) serves all three models and was never regenerated.
Leakage groups (9,959) are formed by union-find over exact, strong-key (punctuation/emoji/zero-width stripped) and accepted near-duplicate links (char 3–5-gram TF-IDF cosine ≥ 0.80 candidates, accepted by sequence-matcher ratio ≥ 0.90 / 0.95) **in either script**;
whole groups are allocated by group-aware iterative multi-label stratification (adapted from Sechidis et al. 2011; ratios 70/15/15; seed 42). 155 groups have more than one member (354 pairs); 0 groups cross partitions; all 14 leakage checks pass.

| Partition | Pairs | Share |
|---|---|---|
| Train | 7,092 | 69.8% |
| Validation | 1,532 | 15.1% |
| Test (held-out) | 1,534 | 15.1% |

**Development subdivisions (Models B and C).** Within train, **FIT** (5,653 pairs) fits models, **DEV_SEL** (722) selects models and settings, **DEV_CAL** (717) fits calibration and thresholds; the official validation partition (1,532) was scored once per model family for the development comparison.
Rare-category floor: ≥ 92 positives per category in validation and in test.

**A structural warning.** The original row number alone predicts toxicity (balanced accuracy 0.892, ROC-AUC 0.969): the files are stored in large label-homogeneous batches. This is strong evidence of source/batch structure.
Every phase therefore reports a "block-held-out" diagnostic next to ordinary scores (§10). Parts of the corpus are also templated (e.g. a 10-pair template family).

---

## 5. Models and experimental design

All development decisions used training folds, DEV_SEL/DEV_CAL or the validation partition; the test partition was not used for training, tuning, threshold choice or selection.

### 5.1 Model A — Banglish specialist (text: Latin-letter Banglish only)
| Role | Candidates |
|---|---|
| **Selected** | **B4cal** — word + character (`char_wb`) TF-IDF → linear SVM (C = 0.3, class-balanced), per-output Platt calibration, cross-fitted thresholds |
| Trained and evaluated; descriptive references | B3o (word+char LR), B2a, B3_matched (matched-cost references), B3n (trained on normalised text), B3aug (trained with one synthetic variant per training comment), XLM-R, ENS (classical + XLM-R ensemble) |
| Rejected | ENS (failed the +0.01 development rule); XLM-R (research reference only: lower accuracy, worse calibration under noise, ~140× the memory, ~9× the latency); a character CNN and MuRIL (MuRIL's category head failed to learn at two learning rates) |

Phase 2 tried 12 neural runs (CharCNN, XLM-R base, MuRIL base) inside a fixed budget; none beat the classical models on validation (ML-F1: B3o 0.666, B4cal 0.665, XLM-R 0.593, CharCNN 0.577).

### 5.2 Model B — Bangla specialist (text: Bengali script only)
| Role | Candidates |
|---|---|
| **Selected** | **R9c** — BanglaBERT (`csebuetnlp/banglabert`, rev `9ce791f3…`) fine-tuned jointly for binary + nine categories (16-epoch schedule, lr 2e-5, seed 42, max 128 tokens), recalibrated on CPU fp32 with temperature scaling |
| Classical fallback (evaluated, not selected) | B2b_aug — character TF-IDF + LR with augmentation |
| Permissive neural fallback (evaluated, **not eligible** under the binary-F1 rule) | F5c — XLM-R (MIT) |
| Earlier/reference | F4/F4c (Prompt 1 BanglaBERT; R9c vs F4c not significant), F1 (B2b classical), CharCNN (rejected: ML-F1 0.57), l3cube Bengali-BERT (audited, not trained); R10 (official BanglaBERT normaliser preprocessing — no benefit, not adopted) |

Prompt 1 validation: BanglaBERT 0.699 vs best classical 0.670 (+0.029, Holm p = 0.010) and vs XLM-R (+0.041).

### 5.3 Model C — unified model (one model, both scripts)
| Role | Candidates |
|---|---|
| **Selected** | **C3aug** — union word + character TF-IDF → logistic regression (binary C = 16, multilabel C = 4, class-balanced), trained on both script instances plus ≈14k synthetic variants (Model A's and Model B's generators), Platt calibration from out-of-fold scores |
| Alternatives (evaluated, not selected) | **C4** (union SVM; exported as an alternative); **R9** (XLM-R 16-epoch; strongest on several held-out metrics but **failed predeclared development eligibility**) |
| Reference/rejected | C0 dummy, C1 word LR, T1–T4 matched transfer designs, R1 CharCNN (≈0.57), R2 XLM-R; **BanglaBERT for Model C was skipped by rule** (Banglish unknown-token rate 0.92% > 0.5% limit) |

Development result: unified systems tied on balanced validation ML-F1 (C4 0.667, C3 0.665, R2 0.665); combined training gave no measurable in-script gain over matched single-script training (no primary matched comparison survived Holm correction).

**Why classical models were competitive.** *Interpretation, not a general law:* the training set is small (≈ 7,000 comments); Banglish is poorly represented in multilingual pretraining; character n-grams capture misspelt fragments directly;
and the strong binary signal here is lexical. This does **not** show that classical models beat deep models in general. Where a neural model had Bangla-specific pretraining and Bangla-script text (Model B), it was better:
BanglaBERT beat the best classical Bangla model significantly on validation and R9c remained significantly ahead of C3aug on the test set. Seed variance for neural models (~0.01–0.015 ML-F1) is as large as several architecture differences.

**Cross-cutting techniques.** *Class weighting* (balanced for classical models; no positive weighting for BanglaBERT after comparison); *augmentation* (§6); *calibration* (§7); *threshold optimisation* (global threshold, cross-fitted).

---

## 6. Spelling-variation methodology

Perturbation families (generated deterministically and logged edit by edit; negations, identity/religious/political terms, URLs, emoji and punctuation are never edited):
- **NAT** — naturally observed alternative spellings mined from the *training* data (e.g. *tomar → tmr*). Because the normaliser uses the same dictionary, NAT recovery is optimistic. For Bangla only 8 eligible pairs exist, so Bangla NAT is not interpreted.
- **SYN** — synthetic phonetic/orthographic rules (vowel omission and substitution, phonetic consonant swaps, consonant doubling, abbreviation; Bangla analogues from Model B's generator `mb2-perturb-1.0`; Banglish from Model A's `p3-perturb-1.0`).
- **TYP** — typing noise (keyboard typos, letter repetition, spacing errors).
- **Severity:** S1 = one edited word, S2 = two, S3 = several. The headline condition is **S2** (moderate).
- **Unicode/format variants (Bangla):** canonical NFD / precomposed forms, zero-width joiner/non-joiner insertion, non-breaking spaces.
- **Cohorts:** results are computed on the *eligible changed* items (comments in which the generator actually changed something), comparing each clean comment with its perturbed version. Every system saw identical variants.
- **Normalisation:** N1 = exact dictionary lookup; N2 = N1 plus conservative fuzzy matching (Model A; adopted on validation by a predeclared rule); Bangla uses a small conservative dictionary (2 safe mappings at the Model C stage). Normalisers are advisory second paths, never the decision.
- **Augmentation:** training on one synthetic variant per training comment (B3aug, B2b_aug, C3aug).
- **Cross-script consistency:** for each pair, do the two script versions get the same decision?

**Spelling variation is not Unicode representation.** NFD versus precomposed forms and non-breaking spaces are *representation* changes: they had **no effect** on any model. Zero-width joiner insertion is a formatting change with small effects (0.5–2.2 ML-F1 points; none on R9c). Neither is "spelling".

**Degradation versus absolute performance.** *Degradation* = clean score − perturbed score. *Absolute perturbed performance* = the perturbed score itself. A model can degrade less yet still score lower after perturbation if it started lower; the project reports both and never uses one as evidence for the other.

**Limitations kept explicit.** (i) Augmentation and test perturbations come from related generators, so C3aug's robustness advantage is **generator-matched** and may be optimistic. (ii) The synthetic variants have **not** received completed human linguistic validation (a 279-item review inventory was prepared and the review is deferred). (iii) Natural Bangla spelling evidence is minimal.

---

## 7. Model selection methodology

Selection used only development evidence and rules written before the evidence existed (frozen protocols with recorded hashes; decision and deviation logs).
- **Model A:** the "simplest comparable model" rule on validation chose B4cal before any test access; B3aug's better robustness was reported but **not** used to switch models.
- **Model B:** R9c was chosen on DEV_SEL/validation among eligible candidates (R9c vs F4c not significant; recalibration in CPU fp32 for deployment parity).
- **Model C:** the frozen rule — within 0.010 of the best balanced and worst-script validation ML-F1, with binary-F1 and ECE margins, plus cost — selected **C3aug**. R9 had the highest balanced validation ML-F1 (0.6763) but failed two predeclared margins (Banglish binary F1 0.9354 vs best 0.9517 — more than 0.010 below; Banglish ECE 0.031 > 0.03) and is ~8× slower and 57× larger.
- **Why R9 was not promoted after the test.** On held-out data R9 is +0.024 balanced ML-F1 above C3aug (descriptive comparison D2). Promoting it would turn test results into selection data, so the frozen candidates were **not** revised: **A = B4cal, B = R9c, C = C3aug.** R9 is recorded as a future research question for a separately validated protocol.

---

## 8. Evaluation methodology

**Metrics.** *Binary macro-F1* (mean of the toxic-class and non-toxic-class F1) and *multi-label macro-F1* (mean of nine per-category F1) are the primary scores. F1 is not accuracy: accuracy is the share of correct decisions; macro-F1 weights classes equally and, for categories, ignores true negatives.
The binary test set is nearly balanced (772 toxic, 762 non-toxic), so binary accuracy and binary macro-F1 are nearly equal here (e.g. B4cal 0.9518 vs 0.9518) — this will not hold on imbalanced data, and the nine categories are far from balanced. Also reported: precision, recall, false-positive and false-negative rates, Brier score, expected calibration error (ECE), per-category support, subset accuracy and Hamming loss (`CF/clean_metrics.csv`).

**Robustness.** Clean-versus-perturbed degradation on eligible changed cohorts; share of binary decisions flipped; balanced cross-script robustness R_bal = mean perturbed ML-F1 over {Banglish, Bangla} × {SYN-S2, TYP-S2}.

**Statistics.** Pair-level (cluster) bootstrap, 2,000 resamples, seed 42, keeping both scripts of a pair together; 95% percentile intervals; **Holm correction within each declared family** (six primary comparisons P1–P6; a secondary family; descriptive comparisons not used for decisions).
Source-block sensitivity: the same comparison with contiguous source-row blocks as clusters. **Non-significance is not equivalence:** no equivalence margin was predeclared, so a non-significant difference shows only that this test set cannot separate the systems; intervals exclude neural training-seed uncertainty.

**External evaluation.** Binary only, thresholds frozen, nothing tuned. Overlap with ToxiScan removed by exact text, normalised text and char 3–5-gram TF-IDF cosine ≥ 0.90.

**Test-set chronology (important).**
1. The earlier exploratory analysis examined the full corpus before the split, including what became the test partition; the project test set is therefore **not pristine**.
2. Model A's single guarded test run took place earlier (2026-12-04; ledger with one access). Its predictions were **reused**, not regenerated, in the coordinated evaluation (the ledger records `rescored: false`); Model A's numbers are previously known results.
3. The comparison protocol was frozen **after** Model A's test results were known but **before** any Model B/C held-out scoring.
4. Models B and C were scored on the shared held-out partition **for the first time, exactly once**, in `COORD-20261213-03` (2026-12-13, 28 min 45 s, one-shot hash-chained ledger of 14 events, exactly one start and one successful terminal event).
5. **No model, threshold, calibration or candidate was selected or modified using coordinated held-out results.**
6. Disclosed incidental exposures: a one-line row count over all retained rows (Model B), and one Model A test-robustness summary field printed after Model C's selection was frozen (not used).
Validation data were reused repeatedly during development (selection optimism applies).

---

## 9. Results

### 9.1 Clean held-out performance (n = 1,534 test pairs; `CF/clean_metrics.csv`)

| System | Script | Binary macro-F1 | Multi-label macro-F1 | False-positive rate | Binary ECE | Evidence |
|---|---|---|---|---|---|---|
| **A: B4cal** | Banglish | **0.9518** | **0.6532** | 0.0512 | 0.0124 | Reused (Model A test) |
| **B: R9c** | Bangla | **0.9641** | **0.6991** | 0.0302 | 0.0193 | First-time |
| **C: C3aug** | Banglish | **0.9563** | **0.6628** | 0.0486 | 0.0152 | First-time |
| **C: C3aug** | Bangla | **0.9570** | **0.6635** | 0.0551 | 0.0159 | First-time |
| C: C3aug | balanced | 0.9566 | **≈ 0.6632** | | | First-time |
| A+B analytical reference | balanced | 0.9580 | **≈ 0.6762** | | | Mixed |

(Verified against `CF/clean_metrics.csv`; the A+B figure is Model A's Banglish result combined with Model B's Bangla result as an *analytical yardstick* — it is **not** an implemented router, ensemble or trained model.)
Alternatives (descriptive): C4 balanced ML 0.6663; **R9 0.6872** (not promoted); B2b_aug Bangla 0.6703; F5c Bangla 0.6560.

### 9.2 Category-wise F1 (test)
| Category (support) | A: B4cal Banglish | B: R9c Bangla | C: C3aug Banglish | C: C3aug Bangla |
|---|---|---|---|---|
| Vulgar-based (234) | 0.741 | 0.775 | 0.748 | 0.747 |
| Religious-Hostility (107) | 0.787 | **0.872** | 0.787 | 0.811 |
| Troll-based (150) | 0.466 | **0.599** | 0.514 | 0.504 |
| Insult-based (269) | 0.584 | **0.694** | 0.620 | 0.618 |
| Loathe-based (209) | 0.476 | 0.492 | 0.492 | 0.481 |
| Threat-based (150) | 0.689 | 0.699 | 0.679 | 0.700 |
| Race-based (92) | 0.698 | 0.699 | 0.714 | 0.713 |
| Sexual-based (228) | 0.724 | 0.727 | 0.728 | 0.697 |
| Political-Chaos (142) | 0.712 | 0.734 | 0.683 | 0.699 |
R9c's Bangla advantage comes mainly from Religious-Hostility, Insult-based and Troll-based. Loathe-based (≈ 0.48) and Troll-based are the weakest categories for every system; small categories (Race-based, 92 positives) have wide uncertainty.

### 9.3 Statistical comparisons (primary family, Holm-corrected; `CF/comparisons_primary.csv`)
| ID | Comparison | Difference | 95% CI | Holm p | Reading |
|---|---|---|---|---|---|
| P1 | C3aug − B4cal, Banglish ML-F1 | +0.010 | [−0.004, +0.023] | 0.47 | not established |
| P2 | C3aug − R9c, Bangla ML-F1 | **−0.036** | [−0.055, −0.016] | **0.006** | **R9c better** |
| P3 | C3aug − (A+B), balanced ML-F1 | −0.013 | [−0.027, −0.001]* | 0.15 | inconclusive |
| P4 | Banglish SYN-S2 degradation (C − A; positive = C degrades more) | −0.008 | [−0.022, +0.005] | 0.47 | not established |
| P5 | Bangla SYN-S2 degradation (C − B) | **−0.023** | [−0.040, −0.005] | **0.045** | C3aug degrades less |
| P6 | Balanced perturbed ML-F1, R_bal (C − A+B) | +0.002 | [−0.010, +0.014] | 0.78 | not established |

\*not multiplicity-adjusted. Secondary: S4 (Banglish TYP-S2 degradation, C3aug − B4cal) −0.019, Holm p = 0.03; binary differences S1–S3 all p_Holm = 1.0. Descriptive comparison D2 (R9 vs C3aug, +0.024) is reported and **not acted on**.
Statistical significance means the data are unlikely under "no difference" given the model; it says nothing about practical importance (P5 is significant but small and borderline; P2 is both significant and sizeable). Non-significant P1/P3/P6 do **not** show equivalence.

### 9.4 Spelling robustness (moderate severity S2; `CF/robustness_metrics.csv`, `CR/tables/T05`, `T09`)
| System · script | Clean ML-F1 | SYN-S2 perturbed (drop) | TYP-S2 perturbed (drop) | S2 binary decisions flipped (SYN / TYP) |
|---|---|---|---|---|
| B4cal · Banglish | 0.653 | 0.636 (0.017) | 0.631 (0.023) | 3.5% / 4.0% |
| C3aug · Banglish | 0.663 | 0.654 (0.009) | 0.659 (0.004) | 2.4% / 3.1% |
| R9c · Bangla | 0.699 | 0.664 (0.035) | 0.661 (0.038) | 4.9% / 5.7% |
| C3aug · Bangla | 0.663 | 0.651 (0.012) | 0.636 (0.028) | 2.2% / 2.7% |
- Spelling variation reliably hurts: category F1 falls 0.4–3.8 points at S2; damage generally grows with severity but **not in every condition** (C3aug Bangla TYP: 2.8 at S2, 2.3 at S3). The largest drop is R9c under TYP-S3 (8.5 points).
- Noise mainly creates false alarms (Model A's earlier test-set Phase 3 analysis, reused: non-toxic FPR +0.022 vs toxic FNR +0.013).
- Normalisation helps little: ≈ +1 point for Model A's fuzzy N2 on Banglish SYN-S2; **nothing** for the conservative Bangla normaliser.
- Canonical Unicode variants and NBSP: no effect. ZWJ insertion: −0.5 (C3aug) to −2.2 (R9) ML-F1 points, none on R9c.
- Model A's Phase 3 test-set analysis (reused, scored once earlier): noise costs 1–4 F1 points at two edited words; vowel edits and spacing hurt most; source shift (≈ −0.18 ML-F1) is about ten times larger than spelling noise (≈ −0.02).

### 9.5 Cross-script consistency (`CF/consistency_metrics.csv`)
Same binary decision on both scripts of a pair: **C3aug 97.6% vs A+B 94.6%**. Identical category set: **80.5% vs 57.3%**. Agreement is not accuracy: C3aug is wrong on *both* versions more often (3.1% vs 1.5%), so part of its consistency comes from shared mistakes.

### 9.6 External evidence (binary only; exploratory; `CF/external_results.csv`)
| Dataset | Script | Cohort | Result |
|---|---|---|---|
| BOC (CC BY 4.0) | Bangla | 43,611 (390 overlaps removed) | R9c **0.831** vs C3aug 0.786; paired difference −0.045 [−0.049, −0.041] (exploratory) |
| TB-OLID (AGPL-3.0) | Banglish | 4,995 | C3aug 0.606; Model A saved aggregate 0.609 (unpaired comparison) |
| Mendeley 58sff5bdxd (shares origin with ToxiScan) | Banglish | 4,453 | C3aug 0.633, B4cal aggregate 0.626 — **not independent**, exploratory only |
| Karim v2 | Bangla | — | **excluded** (2.2% overlap > 1% rule); not scored |
False-positive rates on the Banglish sets are 0.54–0.68; predicted-toxic rates (0.68–0.79) exceed true positive rates (0.48–0.52). Causes are partly distribution shift and partly different label definitions ("offensive", "bully" ≠ ToxiScan toxicity). Internal test scores should **not** be read as expected real-world accuracy.

### 9.7 Practical inference and export trade-offs (documented export measurements from earlier phases, separate sessions — not a controlled comparison; no new timing)
| | Model A (B4cal) | Model B (R9c) | Model C (C3aug) |
|---|---|---|---|
| Export size | 4.1 MiB | ≈ 421 MB | 19.2 MiB |
| Median single call (CPU, export benchmark) | 6.4 ms | 20.8 ms | ≈ 3.1 ms |
| Memory | ≈ 11 MiB extra after load | ≈ 1.26 GB extra | peak ≈ 724 MiB |
| Neural weights licence | none | **CC BY-NC-SA 4.0 (non-commercial)** | none |
Model B is needed for the best Bangla accuracy but is heavier, slower and licence-restricted; a router plus two models is needed for the specialist pair. The evaluator's own per-process CPU/memory was not recorded (deviation DEV-P2R2-1), so no run-time comparison is claimed from the coordinated run.

---

## 10. Discussion

1. **The Bangla specialist wins on Bangla** (P2, also BOC). BanglaBERT brings Bangla pretraining that the TF-IDF unified model lacks; R9c gains mostly on Religious-Hostility, Insult and Troll. *Which* component of the gain is responsible was not isolated here.
2. **On Banglish, the unified model is numerically ahead but not established** (P1). Do not report it as "better".
3. **The unified model degrades less in some conditions** (P5, S4) but **degradation is not absolute performance**: on perturbed Bangla R9c still scores higher (0.664 vs 0.651 at SYN-S2). Robustness gains of C3aug are partly generator-matched, so may be optimistic.
4. **Cross-script consistency** is the unified model's clearest advantage (97.6% vs 94.6%; 80.5% vs 57.3% identical category sets). It reflects one model seeing both scripts; it also includes shared errors.
5. **Equivalence is not demonstrated.** P3 and P6 are inconclusive; the interval allows a small difference either way, and no equivalence margin was set.
6. **Weak categories.** Troll-based and Loathe-based (≈ 0.47–0.60) are weak for every model; labels for these categories are noisy (62 near-duplicate pairs agree on toxicity but disagree on categories), which caps achievable multi-label F1 — a plausible, not proven, explanation.
7. **Source shift and external shift dominate.** Holding out contiguous row blocks cuts multi-label F1 by ≈ 0.17–0.18 (C3aug 0.676 → 0.501; Model A 0.67 → 0.49; B3 0.671 → 0.513), and external false-positive rates reach 54–68%. These are diagnostics, not proven causal effects, and row blocks are not verified independent sources.
8. **Development to test gaps are small** (−0.006 to −0.012 ML-F1 for the selected models), so development estimates were not badly over-optimistic *within this corpus*.
9. **Practical value of lightweight models.** The classical models are small, fast, CPU-only and free of non-commercial weights; this matters for a deployment but says nothing about general superiority of classical methods.

---

## 11. Fresh-data annotation study (executed as annotation analysis only; **no model evaluation**)

- **Candidates:** 135 comments (three collection workbooks: Banglish, native Bangla, mixed-script; owner-reported collection methods).
- **Annotation chain:** three AI systems produced draft annotations (AI products and versions are not recorded); three teammates returned **AI-assisted human-reviewed** files; structural checks found errors (one file had misused `script_check` and cleared every uncertainty flag; 4 and 3 binary/category conflicts in the others); **AI-assisted correction drafts** were generated; the **owner accepted** them as the final annotations. The final files equal the correction drafts byte-for-byte. 126 script votes were restored from AI drafts and 7 label-vote corrections were made, none confirmed by a reviewer.
- **Agreement (binary Fleiss' κ among the three annotation sets; *not* independent human reliability and *not* model performance):** AI drafts 0.79; returned files 0.39 (0.43 excluding structurally invalid votes); owner-accepted final 0.43.
- **Eligible comments by script (final labels):** Banglish **49 eligible — 12 toxic, 37 non-toxic**; native Bangla **50 — 9 toxic, 41 non-toxic**; mixed-script **25 — 9 toxic, 16 non-toxic** (8 ineligible, 2 unresolved). Only Banglish met the *reduced* contingency (≥ 24 comments, ≥ 12 per class), exactly at the floor. Only Insult-based had enough positives to evaluate.
- **These are AI-assisted, owner-accepted reference annotations, not independent verified human ground truth.**
- **Decision:** the owner chose **not** to execute a fresh-data evaluation. No model scored any fresh comment; no fresh-data performance exists. See [the closure note](../research/reports/FINALISATION_PROMPT_3B_OWNER_DECISION_CLOSURE.md) and `reports/FINALISATION_PROMPT_3B_REPORT.md`.

---

## 12. Limitations and future work (summary; full list in [LIMITATIONS_AND_FUTURE_WORK.md](LIMITATIONS_AND_FUTURE_WORK.md))

Transliterated (not native) Bangla corpus · synthetic, unvalidated perturbations · generator-matched augmentation · human linguistic validation deferred · fresh-data evaluation not executed · AI-assisted annotation limits ·
provenance and extraction fidelity not independently re-verified · shared test-set chronology · repeated validation use · neural seed uncertainty not in intervals · source-block diagnostics only · external label-definition differences and high false-positive rates ·
mixed-script and unsupported cases · rare categories · Model B windowing differs from its benchmark · Model B weights non-commercial · missing evaluator process-level CPU/memory · no production-safety guarantee.

---

## 13. Conclusion

- *Does spelling variation affect moderation?* **Yes**: on synthetic variants, 0.4–3.8 category-F1 points at moderate severity and 2–6% of binary decisions flip (human validation of the variants is pending).
- *Banglish specialist?* B4cal reaches binary macro-F1 0.952 and ML-F1 0.653 on the internal test set. *Bangla specialist?* R9c reaches 0.964 and 0.699, **significantly** better than the unified model on Bangla.
- *Unified model?* C3aug reaches 0.956/0.663 (Banglish) and 0.957/0.664 (Bangla); it is not statistically distinguishable from the Banglish specialist, is significantly worse on Bangla, degrades less in some noise conditions, and is much more consistent across scripts.
- *Can the unified model replace the specialist pair?* **Not established.** The practical trade-off is **specialist accuracy (especially Bangla) versus unified simplicity, stability, consistency and size, together with the absence of non-commercial pretrained-weight restrictions in the selected classical models.** (This does not establish unrestricted redistribution or commercial-use rights for all components.)
- *Normalisation and augmentation?* Help little or in a generator-matched way; the Bangla normaliser recovers nothing.
- *External generalisation?* Weak and over-flagging; label definitions differ.
- This is a **research prototype**. Outputs are advisory; a human moderator must decide. No claim of universal superiority, real-world validity, human validation or production readiness is made.
