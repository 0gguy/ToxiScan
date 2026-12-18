# ToxiScan — Technical Methodology

> **Repository note.** These documents were written in the research workspace. In this repository, `CF/` = `research/results/coordinated_final/`, `CR/` = `research/results/coordinated_reporting/`, `docs/final/` = `docs/`, `handover/toxiscan_inference/` = `toxiscan_inference/`. Other `artifacts/…` and `reports/…` paths refer to the **owner's local research archive** and are intentionally not included here (see `research/README.md`).

How a raw comment becomes a prediction, model by model. Every model-specific stage below was checked against the frozen export files
(`manifest.json`, `model/model_config.json`, `thresholds.json`, `calibration.json`, the fitted scikit-learn pipelines) and the runtime source
(`toxiscan.phase3.inference`, `toxiscan.model_b.phase2.export_runtime`, `toxiscan.model_c.phase2.export_runtime`).
Examples are **invented** and **illustrative**; no probability, token list or feature vector in this document is a measured output unless it says so.

## 1. Pipeline overview

```mermaid
flowchart LR
  R[Raw comment] --> V[Input validation]
  V -->|not ok| X["status + warnings, NO prediction (scored=false)"]
  V -->|ok| S[Script handling]
  S --> P[Model-specific preprocessing]
  P --> F[Features or tokens]
  F --> C[Classifier scores]
  C --> K[Calibration]
  K --> T[Thresholds]
  T --> B[Binary decision]
  T --> M[Nine category decisions]
  B & M --> O[Warnings + advisory output]
  P -.-> N["Normalised copy (informational only)"] -.-> O
```

| Stage | Model A (B4cal) | Model B (R9c) | Model C (C3aug) |
|---|---|---|---|
| Validation | not `str` → `invalid_type`; blank → `empty`; > 2,000 chars → `too_long` (never truncated) | same, plus **no Bengali letter → `unsupported_script`** | same, plus letter-script check: mostly other scripts → `unsupported_script`; no Bengali/Latin letters → `unsupported_no_letters` |
| Script handling | warns if Bengali letters present (still scores) | requires Bengali script; warns on Latin letters/emoji/line breaks | detects `banglish` / `bangla` / `mixed` / `other` / `none`; mixed is scored but flagged; English-only is scored but flagged |
| Preprocessing | none beyond TF-IDF lower-casing (`E0`) | `P2` (NFC + zero-width/space clean-up, then NFKC and quote unification), emoji kept (`E0`) | `P1` (NFC + zero-width/space clean-up), emoji → CLDR names (`E2`) |
| Representation | word 1–2-gram + `char_wb` 2–5-gram TF-IDF | BanglaBERT WordPiece tokens, ≤ 128 incl. `[CLS]`/`[SEP]` | word 1–2-gram + `char_wb` 2–5-gram TF-IDF |
| Classifier | linear SVM (binary head + one-vs-rest nine heads) | transformer encoder + joint binary + 9-way multi-label head | logistic regression (binary + one-vs-rest nine) |
| Score → probability | Platt: `p = σ(a·margin + b)` per output | temperature scaling: `p = σ(logit / T)` (T = 1.9957 binary, 1.2577 categories) | Platt: `p = σ(a·log-odds + b)` per output |
| Binary threshold | 0.5 | **0.8** | 0.5 |
| Category threshold (all nine) | 0.25 | 0.4 | 0.3 |
| Normaliser role | N2 (dictionary + fuzzy), **informational path only** | N1 (dictionary), **informational only** | N1 script-aware, **informational only** |

## 2. Mathematics used

**TF-IDF.** For term *t* in document *d* (a word 1–2-gram or a character 2–5-gram inside word boundaries, `char_wb`):
`tfidf(t,d) = (1 + ln tf(t,d)) · idf(t)` (sublinear term frequency), `idf(t) = ln((1+n)/(1+df(t))) + 1`, then each document vector is L2-normalised.
`min_df = 2`: terms seen in fewer than two training documents are dropped. Word and character blocks are concatenated (a `FeatureUnion`).
*Why characters help with spelling variation:* *faltu* and *faltoo* share character fragments (`fal`, `alt`, `lt`, …) even though their word tokens differ, so the two spellings activate overlapping features. A word-only model would treat them as unrelated.
*Why it is limited:* a variant that shares few fragments (heavy vowel dropping, spacing changes) still moves the vector; this is what the perturbation benchmark measures.

**Logistic regression (Models C).** Score `z = w·x + b`; probability `σ(z) = 1/(1+e^{-z})`; trained by minimising regularised log-loss (L2, strength 1/C; `class_weight="balanced"`; liblinear solver). The multi-label model is **one-vs-rest**: nine separately trained binary classifiers, one per non-mutually-exclusive category.

**Linear SVM (Model A).** Score (margin) `m = w·x + b`; trained by minimising squared hinge loss with L2 regularisation (C = 0.3, balanced). The margin is *not* a probability, hence the calibration step below. One-vs-rest for the nine categories.

**LR versus SVM.** Both are linear separators on the same TF-IDF space. LR optimises a probabilistic loss and outputs log-odds; the SVM maximises a margin and outputs distances. In the project's development comparisons the two were statistically close.

**Calibration.** Raw scores are mapped to probabilities fitted on held-out scores: *Platt scaling* `p = σ(a·s + b)` per output (Models A and C; fitted on out-of-fold scores) and *temperature scaling* `p = σ(logit/T)` (Model B; fitted on DEV_CAL after CPU-fp32 recalibration). Calibration changes probabilities (and therefore which side of a fixed threshold a score falls), not the ranking of a single output. Quality is measured by ECE (expected calibration error) and Brier score.

**Thresholds.** Decisions are `p ≥ threshold`. Thresholds were chosen on development data only (cross-fitted global grid 0.10–0.90) and frozen. A different threshold would trade precision against recall; none was changed after the held-out evaluation.

**Neural components (Model B).** *Tokenisation:* BanglaBERT's WordPiece vocabulary splits text into sub-word pieces; unseen spellings become different (often more) pieces. *Encoder:* a stack of transformer layers with self-attention `softmax(QKᵀ/√d)V` produces a contextual vector per token; the `[CLS]` summary feeds the heads. *Heads:* a binary logit and nine category logits trained jointly with binary cross-entropy (`w_bin = w_ml = 1`; AdamW, lr 2e-5, weight decay 0.01, warm-up 6%, batch 16, 16 epochs with early-stopping patience 4, seed 42, bf16 training; inference in CPU fp32). *Fine-tuning* starts from the pretrained BanglaBERT weights (revision `9ce791f3…`).

## 3. Binary versus multi-label decisions

- **Binary:** one probability `p_toxic` from the model's own binary output; toxic if `p_toxic ≥ t_bin`. In the **dataset's ground truth**, `is_toxic = 1` when at least one of the nine toxicity categories is positive. The exported models, however, predict the binary label and the categories through **separately learned outputs (heads)**: a binary prediction is **not** calculated from the predicted categories, so binary and category predictions can disagree.
- **Multi-label:** nine non-mutually-exclusive toxicity categories, with separate category predictions: nine separate sigmoid outputs, each with its own probability and the same global threshold. **They are not a softmax distribution**: they are not required to sum to 1 and a comment may have 0–9 categories. (No claim is made that the categories are statistically independent; they co-occur in the data.)
- The binary and category heads are separate outputs and **can disagree** (toxic with no category above threshold, or the reverse). The runtimes flag this as `binary_category_disagreement` and recommend human review; no output is overridden.

## 4. Model-specific walk-throughs (invented examples; no measured numbers)

### 4.1 Model A (B4cal) — Banglish
Input (invented): `tui ekta faltu manush`
1. *Validation:* a non-empty `str` under 2,000 characters, Latin letters only → `ok`, no script warning.
2. *Preprocessing:* none applied to the decision path beyond TF-IDF lower-casing.
3. *Features (illustration of the extraction rule, not a trained vocabulary):* word tokens `tui`, `ekta`, `faltu`, `manush` and bigrams (`tui ekta`, `ekta faltu`, `faltu manush`); `char_wb` n-grams are taken inside each space-padded word, e.g. for ` faltu `: ` f`, `fa`, `al`, `lt`, `tu`, `u `, ` fa`, `fal`, `alt`, `ltu`, `tu `, … up to length 5. Only n-grams seen ≥ 2 times in training have a column.
4. *Scoring:* the SVM margin for the binary head and each of the nine one-vs-rest heads → Platt → probabilities.
5. *Decision:* `p_toxic ≥ 0.5`; each category `p ≥ 0.25`.
6. *Informational path:* the N2 normaliser (197-entry training-only dictionary plus conservative fuzzy matching) rewrites known variants (e.g. a shortened spelling → its canonical form) and the model re-scores the normalised text. The result is reported as `normalisation_advisory` with a `decision_change_flag`; **the decision stays the raw-text one**. N2 recovered only ≈ 1 ML-F1 point of synthetic Banglish damage.
7. *Output:* probabilities, decisions, warnings, review reasons (near threshold, binary/category disagreement, normalisation changes the decision, Threat-based predicted, Bangla-script input).
(Probabilities for this example are **not shown**: they would be illustrative inventions.)

### 4.2 Model B (R9c) — Bangla
Input (invented): `আপনার লেখাটি খুব সুন্দর`
1. *Validation:* needs at least one Bengali letter (else `unsupported_script`); Latin letters → `latin_script_present` warning.
2. *Preprocessing P2:* NFC → zero-width/space clean-up → NFKC → typographic quotes to ASCII; emoji left in place.
3. *Tokenisation:* WordPiece pieces (not listed — they depend on the pinned vocabulary); `[CLS] … [SEP]`, at most 128 positions. If the text is longer than 126 pieces the runtime scores **overlapping windows (126 pieces, stride 64) and max-pools the calibrated probabilities**, adding a `chunked_input` warning. *Note:* this deployment windowing differs from the truncation used in the benchmark.
4. *Scoring:* encoder → binary logit and nine category logits → temperature scaling (T_bin = 1.9957, T_cat = 1.2577).
5. *Decision:* `p_toxic ≥ 0.8`; each category `p ≥ 0.4`.
6. *Normaliser N1:* a tiny conservative dictionary; informational only (it recovered nothing in the held-out spelling tests).

### 4.3 Model C (C3aug) — either script
Inputs (invented): `ajke ekta bhalo din` (Banglish), `আজ একটি ভালো দিন` (Bangla), `ভাই ei din ta bhalo` (mixed)
1. *Validation and script detection:* count Bengali, Latin and other letters; `bangla` if the Bengali share ≥ 0.5 else `banglish`; `mixed` if the minority share ≥ 0.2 (then `ok_with_warnings`).
2. *Preprocessing:* P1, and emoji replaced by CLDR names (E2).
3. *Features:* the same TF-IDF recipe as Model A but a Bangla-aware word token pattern (keeps vowel signs, virama and joiners inside words). One model, one vocabulary for both scripts.
4. *Training particularity:* both script instances of each pair plus ≈ 14k synthetic variants (SYN/TYP, severity 1–2, generators of Models A and B) were used for fitting; this is **augmentation**, not normalisation.
5. *Scoring:* LR log-odds (C = 16 binary, C = 4 categories) → Platt → probabilities; thresholds 0.5 / 0.3. The same sentence in the two scripts is scored independently — consistency is an *outcome*, not a constraint.
6. *Informational path:* script-aware N1 normalisation; reported separately.

## 5. How spelling variants affect each pipeline
- **Model A / C (TF-IDF):** a variant changes which word and character n-grams are present. Character n-grams soften the change; unseen word tokens contribute nothing. Augmentation (C3aug) exposes the model to variants of training words, which lowers degradation on similar variants (generator-matched).
- **Model B (WordPiece):** a variant changes the sub-word segmentation, hence the input embedding sequence; the encoder's context can compensate only partly (largest absolute drops under heavy typing noise).
- **Zero-width and canonical Unicode changes:** BanglaBERT's tokenizer is invariant to joiner insertion and canonical forms; TF-IDF models see joiners as characters (small drops); NFC in P1/P2 removes canonical-form differences.

## 6. The precise role of normalisation in the exports
No exported model uses normalisation for its **decision**. Each runtime scores the raw text (after the fixed preprocessing in §1) and, where the normaliser changed anything, re-scores the normalised text and returns the difference as an advisory with `decision_change_flag`.
Normalisation-aware *training* (B3n, Model C experiment E) was tested and not adopted. The handover adapter forwards this path as `normalisation_advisory` and never promotes it.

## 7. Output construction and warnings
Each runtime returns: status, model warnings (script mismatch, emoji, line breaks, chunking), the decision-path probabilities and decisions, the normalised path, a disagreement flag, review reasons and a policy string (`advisory_only`).
Human review is recommended when: the probability is within a band of the threshold (A/B: |p − t| < 0.10; C: 0.35 < p < 0.65), binary and category decisions disagree, normalisation changes a decision, a Threat-based category is predicted, the input is outside the training script or long (chunked), or the comment is predicted toxic with no other reason ("confirm before any action").
See the handover `API_CONTRACT.md` for the exact JSON mapping.
