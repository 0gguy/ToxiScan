# Model card — Model B: R9c (Bangla specialist)

> **Repository note.** These documents were written in the research workspace. In this repository, `CF/` = `research/results/coordinated_final/`, `CR/` = `research/results/coordinated_reporting/`, `docs/final/` = `docs/`, `handover/toxiscan_inference/` = `toxiscan_inference/`. Other `artifacts/…` and `reports/…` paths refer to the **owner's local research archive** and are intentionally not included here (see `research/README.md`).

*Research prototype, CSE 466 academic project. Advisory only.*

> ## ⚠ LICENCE — NON-COMMERCIAL ONLY
> The weights are **fine-tuned from `csebuetnlp/banglabert` and are licensed CC BY-NC-SA 4.0**. Use is limited to **non-commercial academic use with attribution**; derivative weights must be shared under the **same licence (ShareAlike)** if redistributed.
> **Commercial deployment is not authorised.** The project owner approved public redistribution of these weights (via Git LFS in the public ToxiScan repository) for non-commercial academic purposes only, subject to CC BY-NC-SA 4.0 (attribution, non-commercial, ShareAlike). Attribution, source links and the changes made are in [`toxiscan_inference/LICENSE_NOTICES.md`](../../toxiscan_inference/LICENSE_NOTICES.md). (`LICENSE_AND_ATTRIBUTION.txt` in the bundle.)

| | |
|---|---|
| **Selected candidate** | **R9c**, model version `modelB-R9c-20261208`, export `modelB_v1` (`manifest` SHA-256 `111194dc…`) |
| **Architecture** | BanglaBERT encoder (`csebuetnlp/banglabert`, rev `9ce791f3…`) + joint heads: 1 binary logit + 9 separate category logits; fine-tuned 16-epoch schedule (lr 2e-5, AdamW, batch 16, early-stopping patience 4, seed 42, max 128 tokens); recalibrated in CPU fp32 with temperature scaling (T_binary 1.9957, T_categories 1.2577) |
| **Intended input** | one comment in **Bengali script**, ≤ 2,000 characters |
| **Supported / unsupported** | Supported: Bangla script. Refused (`unsupported_script`): text without any Bengali letter, including Banglish (route Banglish to Model A or C). Not designed for mixed or other scripts; Latin letters inside Bangla text add a warning |
| **Training data** | `text_bangla` column of the ToxiScan corpus: **a transliteration of the Banglish comments, not independently written native Bangla** (not independent observations from the Banglish column). FIT 5,653 pairs; selection DEV_SEL 722; calibration/thresholds DEV_CAL 717 |
| **Labels / order** | `is_toxic` plus the nine categories in order: Vulgar-based, Religious-Hostility, Troll-based, Insult-based, Loathe-based, Threat-based, Race-based, Sexual-based, Political-Chaos (nine non-mutually-exclusive toxicity categories, with separate category predictions; probabilities are not a softmax and need not sum to one; the binary prediction is a separately learned output) |
| **Outputs** | binary probability and decision, nine category probabilities and decisions, informational N1-normalised path, warnings, review recommendation |
| **Frozen thresholds / calibration** | binary **0.8**; every category **0.4**; temperature scaling (`p = σ(logit/T)`) |

## Performance
| Evidence | Binary macro-F1 | Multi-label macro-F1 |
|---|---|---|
| Validation (n = 1,532) | 0.9556 [0.945, 0.965] | 0.7046 [0.685, 0.723] |
| **Held-out test (n = 1,534) — first-time, scored once** | **0.9641** (FPR 0.0302, FNR 0.0415, ECE 0.0193) | **0.6991** |
Per-category test F1: Vulgar 0.775, Religious-Hostility 0.872, Troll 0.599, Insult 0.694, Loathe 0.492, Threat 0.699, Race 0.699, Sexual 0.727, Political-Chaos 0.734.
Versus Model C on Bangla: **significantly better** (ML-F1 difference −0.036 for C3aug, 95% CI [−0.055, −0.016], Holm p = 0.006). Validation-to-test change −0.006 ML-F1. (Model B's earlier exploratory development used the validation set repeatedly; seed uncertainty is not in the intervals.)

## Robustness (synthetic, linguistically unvalidated)
ML-F1 at S2: 0.699 → 0.664 (SYN, drop 0.035) and 0.661 (TYP, drop 0.038); 4.9% / 5.7% of binary decisions flip. It degrades more than C3aug (SYN-S2 difference significant) but its **absolute perturbed score is still higher** on Bangla. Largest drop: TYP-S3, 8.5 points. Canonical Unicode variants and zero-width insertions: no change (tokenizer invariant). The conservative Bangla normaliser recovers nothing. Natural Bangla spelling evidence is too small to interpret (8 pairs).

## External evaluation (binary, exploratory)
BOC (Bangla, CC BY 4.0; 43,611 rows after 390 overlap exclusions): **binary macro-F1 0.831**, FPR 0.258, ECE 0.094 (C3aug 0.786; paired difference −0.045 for C3aug). BOC "bully" labels are not ToxiScan toxicity; performance on genuinely new sources is expected to be lower.

## Known failure modes and limitations
Weakest category Loathe-based (≈ 0.49); constructed Bangla counterfactuals show benign identity/religion-term comments labelled toxic by every model; **deployment windowing** (overlapping 126-token windows, max-pooled probabilities) differs from the truncation benchmark and the max-pooled probabilities are not calibrated; training and test text are transliterations; no human linguistic validation; no fresh-data validation (not executed); source-block diagnostics show large drops on new row blocks; no production-safety guarantee.

## Dependencies and resources
PyTorch 2.14.0 (verified build `+cu130`, run on CPU fp32), transformers 5.26.0, tokenizers 0.23.3, safetensors 0.8.0, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.2, regex, emoji; offline. **Earlier export benchmark** (`reports/MODEL_B_PHASE_2_REPORT.md`, fresh CPU process, one session): bundle ≈ 421 MiB (the weights file is 440,161,832 bytes; reports label this 421 MB), load 5.9 s, median / p95 single call 20.8 / 24.6 ms, RSS increase ≈ 1.26 GB. Considerably more memory and start-up time than Models A/C. These figures are not a controlled head-to-head comparison and do not predict web-server throughput.

## Intended use and human oversight
Academic, **non-commercial** research and demonstration only. Outputs are advisory; a human moderator decides every action. Never use for automatic removal or sanction. Disclose to users that an automated tool was involved.
