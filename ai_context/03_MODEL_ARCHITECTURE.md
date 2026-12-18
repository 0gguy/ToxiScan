# 03 — Model architecture (beginner-friendly)

Grounded in the frozen runtimes under `toxiscan_inference/src/toxiscan/` and in the model cards in `docs/model_cards/`.
Do not change any of this; it is all frozen.

## Common pipeline
```mermaid
flowchart LR
  T[comment text] --> V{input checks<br/>str? empty? > 2,000 chars? script?}
  V -- refused --> U[status = empty / invalid_type / too_long / unsupported_*<br/>scored = false, no prediction]
  V -- ok --> P[model-specific preprocessing]
  P --> M[model scores]
  M --> C[calibration -> probabilities]
  C --> TH[frozen thresholds -> decisions]
  TH --> R[binary + 9 categories + warnings + human-review reasons]
  P -.-> N[informational normalised path<br/>never replaces the main decision]
```

## Key terms
* **TF-IDF:** turns text into numbers by counting words (or character fragments). It gives more weight to fragments that are rare across comments.
* **Character n-grams (`char_wb` 2–5):** overlapping 2–5-letter fragments inside word boundaries. They make the model more tolerant of
  spelling variation (`bhalo` and `valo` share `alo`).
* **Linear SVM / logistic regression:** linear classifiers over the TF-IDF features. Each output (binary, and each of the nine categories)
  has its own classifier ("one-vs-rest").
* **BanglaBERT:** a pretrained transformer language model for Bengali. Its tokenizer splits text into sub-word tokens (maximum 128 per window).
* **Calibration:** maps raw scores to probabilities that behave like frequencies. **Platt scaling** applies `p = σ(a·score + b)`;
  **temperature scaling** applies `p = σ(logit / T)`.
* **Threshold:** a probability at or above it means "yes" for that output. The thresholds are frozen.

## Model A — B4cal (Banglish)
* Input: romanised Banglish in Latin letters.
* Features: word 1–2-gram TF-IDF plus `char_wb` 2–5-gram TF-IDF.
* Classifiers: linear SVM (C = 0.3, class-balanced), one for binary and nine one-vs-rest for the categories.
* Platt calibration per output. Thresholds: binary 0.5, every category 0.25.
* Normalisation advisory: an informational N2-normalised second path.
* **Behaviour to handle:** it does *not* refuse other scripts. Bangla-script or emoji-only text is **scored with a warning**, so filter it in
  the application or treat it as unreliable.

## Model B — R9c (Bangla)
* Input: Bengali script. It refuses text with no Bengali letter (`unsupported_script`), so route Banglish to A or C.
* Model: BanglaBERT encoder plus joint heads (one binary logit and nine category logits), fine-tuned.
* Temperature scaling: T = 1.9957 (binary), 1.2577 (categories). Thresholds: binary 0.8, every category 0.4.
* Inputs longer than 128 tokens are scored in overlapping windows with max pooling, and a `chunked_input` warning is added. This
  differs from how the model was benchmarked.
* Resource needs: a weights file of 440,161,832 bytes (stored with Git LFS), PyTorch, and about 1.3 GB extra RAM (earlier one-session measurement).
* Licence: **CC BY-NC-SA 4.0 (non-commercial)**, inherited from `csebuetnlp/banglabert`.

## Model C — C3aug (Banglish and Bangla)
* Input: Banglish or Bangla, in one model. It detects the script and reports `input_script` (`banglish`, `bangla`, `mixed`, `other` or `none`).
* Features: union word 1–2-gram plus `char_wb` 2–5-gram TF-IDF, trained on both script instances plus about 14,148 synthetic spelling variants.
* Classifiers: logistic regression (binary C = 16; categories C = 4; balanced).
* Platt calibration. Thresholds: binary 0.5, every category 0.3.
* Mixed-script and English-only text is scored **with a warning** (`ok_with_warnings`). Mostly-other-script and no-letter input is refused.
* Extra output: `decision_confidence`.

## Outputs common to all three
Every result includes:
* a binary decision with its probability and threshold;
* nine category decisions with their probabilities and thresholds;
* the runtime's warnings, copied verbatim;
* a human-review recommendation with reasons. Reasons include: probability near the threshold, binary/category disagreement,
  normalisation changes the decision, Threat-based, and script warnings;
* an informational normalisation path.

## Model-specific limitations (summary)
* A: weak Troll-based and Loathe-based categories, and it scores other scripts.
* B: non-commercial licence, large resource needs, and windowed long inputs.
* C: below B on Bangla (significant), and mixed-script support rests only on constructed diagnostics.

See `07_LIMITATIONS_AND_SAFETY.md`.
