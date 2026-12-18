# Model card — Model A: B4cal (Banglish specialist)

> **Repository note.** These documents were written in the research workspace. In this repository, `CF/` = `research/results/coordinated_final/`, `CR/` = `research/results/coordinated_reporting/`, `docs/final/` = `docs/`, `handover/toxiscan_inference/` = `toxiscan_inference/`. Other `artifacts/…` and `reports/…` paths refer to the **owner's local research archive** and are intentionally not included here (see `research/README.md`).

*Research prototype, CSE 466 academic project. Advisory only. Replaces the earlier `reports/MODEL_A_MODEL_CARD.md` as the final card; that file is preserved.*

| | |
|---|---|
| **Selected candidate** | **B4cal** (`classical_B4cal`), model version `modelA-classical_B4cal`, export `modelA_v1` (`manifest` SHA-256 `9a47681b…`) |
| **Architecture** | word (1–2-gram) + character (`char_wb` 2–5-gram) TF-IDF → linear SVM (C = 0.3, balanced), one head for binary + one-vs-rest nine category heads; per-output Platt calibration; global cross-fitted thresholds |
| **Intended input** | one comment in **romanised Banglish** (Latin letters), ≤ 2,000 characters |
| **Supported / unsupported** | Supported: Latin-letter Banglish. **Not designed for** Bangla script, English-only, other scripts, emoji-only, or text > 2,000 characters. *Runtime behaviour:* the runtime refuses empty, non-string and over-length input, but **scores other scripts with only a warning** (e.g. Bangla script, Japanese) — the calling application must filter or treat such results as unreliable |
| **Training data** | Banglish column of the ToxiScan corpus (Mendeley DOI 10.17632/23dp3t88vk.1, CC BY 4.0): shared split, train partition (7,092 pairs); the exported pipelines are the Phase 1 models reused (`model_source: phase1_model_reused` in `model_config.json`), with calibration and thresholds from cross-fitting inside training; labels by majority vote; provenance of the underlying comments undocumented |
| **Labels / order** | `is_toxic` plus nine categories: Vulgar-based, Religious-Hostility, Troll-based, Insult-based, Loathe-based, Threat-based, Race-based, Sexual-based, Political-Chaos (nine non-mutually-exclusive toxicity categories, with separate category predictions; probabilities are not a softmax and need not sum to one; the binary prediction is a separately learned output) |
| **Outputs** | `probability_toxic`, binary decision, nine category probabilities and decisions, informational N2-normalised path, warnings, human-review recommendation |
| **Frozen thresholds / calibration** | binary 0.5; every category 0.25; Platt scaling (`p = σ(a·margin + b)`, per output) — `model/thresholds.json`, `model/calibration.json` |

## Performance
| Evidence | Binary macro-F1 | Multi-label macro-F1 | Notes |
|---|---|---|---|
| Validation (n = 1,532) | not extracted in the coordinated tables (earlier Phase 2 validation: ≈ 0.95) | 0.6653 | development |
| **Held-out test (n = 1,534)** | **0.9518** | **0.6532** | *Reused* from Model A's earlier single test run (2026-12-04); not rescored in the coordinated evaluation. FPR 0.0512, FNR 0.0453, binary ECE 0.0124 |
Per-category test F1: Vulgar 0.741, Religious-Hostility 0.787, Troll 0.466, Insult 0.584, Loathe 0.476, Threat 0.689, Race 0.698, Sexual 0.724, Political-Chaos 0.712.
Binary macro-F1 is **not accuracy** (they happen to coincide to four decimals on this nearly balanced test set).

## Robustness (synthetic, linguistically unvalidated; held-out, reused)
Moderate severity (S2): ML-F1 0.653 → 0.636 (SYN) and 0.631 (TYP); 3.5% / 4.0% of binary decisions flip. Earlier Phase 3 analysis: noise costs 1–4 F1 points at two edited words, vowel edits and spacing hurt most, noise mainly causes false alarms; the N2 normaliser recovers ≈ 1 ML-F1 point of SYN damage and nothing for typing noise. Compared with Model C, B4cal degrades more under TYP-S2 (significant) and numerically more under SYN-S2 (not significant).

## External evaluation (binary, exploratory)
TB-OLID (Banglish, 4,995): binary macro-F1 0.609 (saved aggregate; unpaired with Model C). Mendeley 58sff5bdxd: 0.626 (shares origin with ToxiScan; not independent). Earlier analysis: false-positive rate 0.5–0.6, ECE ≈ 0.22–0.26; label definitions differ ("offensive/hate" ≠ toxic).

## Known failure modes
Troll-based and Loathe-based are weak (F1 < 0.5); over-flagging on out-of-distribution text; constructed political-name swaps flipped 17–33% of decisions in the earlier counterfactual analysis (no fairness guarantee); vowel-dropping and spacing noise; performance on genuinely new sources is likely much lower (block-held-out ML-F1 ≈ 0.49 vs 0.67); scores other scripts if not filtered.

## Limitations
Single annotation per comment and noisy category labels; synthetic perturbations only; in-distribution test set not pristine at project level; no fresh-data validation (not executed); no human linguistic validation; provenance of source comments and consent not documented; no production-safety guarantee.

## Dependencies and resources
Python 3, scikit-learn 1.9.1, NumPy 2.5.5, SciPy 1.18.1, joblib 1.6.0, pandas 3.1.2 (shared modules); CPU only, offline. Export size 4.13 MiB; **earlier export benchmark** (`artifacts/phase3/export/verification/resources.csv`, one session): median single call 6.4 ms (p95 9.1 ms), 0.35 ms/comment in batches, ≈ 11 MiB extra RAM after load. These are not a controlled comparison with Models B/C.

## Licence and use
No third-party model weights. Trained on a CC BY 4.0 dataset (attribution required; how dataset terms propagate to the model is unreviewed). **No project licence has been chosen.** Intended for **academic research and demonstration**. Commercial deployment is not cleared (dataset provenance, dependencies and safety unreviewed).

## Human oversight
Outputs are advisory. A human moderator must review every flagged comment and every comment where review is recommended (probability near threshold, binary/category disagreement, normalisation changes the decision, Threat-based, non-Latin script). Never use for automatic removal, banning or sanctions.
