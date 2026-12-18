# Limitations and future work

> **Repository note.** These documents were written in the research workspace. In this repository, `CF/` = `research/results/coordinated_final/`, `CR/` = `research/results/coordinated_reporting/`, `docs/final/` = `docs/`, `handover/toxiscan_inference/` = `toxiscan_inference/`. Other `artifacts/…` and `reports/…` paths refer to the **owner's local research archive** and are intentionally not included here (see `research/README.md`).

Every item below is supported by the project's reports (references in brackets). Nothing here is a hypothetical limitation.

## Data and annotation
1. **Transliterated Bangla.** `text_bangla` is a machine/transliterated rendering of the Banglish comments, not independent native Bangla; the two versions share one source and one label set. Model B/C Bangla scores reflect transliterator output. [PHASE_1 §6; MODEL_B_P1 §5]
2. **Label quality.** Labels come from majority voting with per-annotator votes unreleased; annotator count and transliteration method unverified; 62 near-duplicate pairs agree on toxicity but disagree on categories, capping category F1. [PHASE_1 §6]
3. **Source provenance not independently re-verified.** The platforms, consent and extraction fidelity of the source comments are undocumented. [MODEL_A_MODEL_CARD §4]
4. **Batch/source structure.** Original row number predicts toxicity (ROC-AUC 0.969); block-held-out ML-F1 falls by ≈ 0.17–0.18; row blocks are not verified independent sources. [PHASE_1 §12; MODEL_C_P2]
5. **Rare categories** (Race-based 92 and Religious-Hostility 107 test positives) have wide uncertainty.

## Spelling methodology
6. **Synthetic perturbations** are not human-validated; a 279-item human linguistic review was prepared and is **deferred**. [3A reports]
7. **Generator-matched augmentation.** Augmented training (B3aug, B2b_aug, C3aug) and test perturbations come from related generator families, so robustness gains may be optimistic; NAT recovery is optimistic by construction.
8. **Natural Bangla spelling evidence** is minimal (8 eligible pairs); not interpreted.

## Evaluation
9. **Shared test-set chronology.** Pre-split EDA used the full corpus; Model A's test result was known before the comparison protocol was frozen (frozen before B/C scoring); two incidental exposures disclosed. No evidence of test-driven selection was found. [COORDINATED §22]
10. **Validation reuse** across development; selection optimism applies to every system.
11. **Neural seed uncertainty** (≈ 0.01–0.015 ML-F1) is not in the bootstrap intervals; only one seed of R9c was used.
12. **No equivalence margin** was predeclared; non-significant comparisons (P1, P3, P6) do not demonstrate equivalence.
13. **External evidence** is binary-only with different label definitions ("offensive", "bully"); Mendeley shares origin with ToxiScan; Karim v2 excluded for overlap; TB-OLID comparison with Model A is unpaired; **false-positive rates 54–68% on Banglish sets**.
14. **Mixed-script and difficult inputs.** Mixed-script behaviour has only a 110-item constructed diagnostic; English-only and other-script handling is by runtime rules, not evaluated.
15. **Model B deployment windowing** (overlapping windows, max-pooled, uncalibrated) differs from the truncation used in its benchmark. [COORDINATED §14, §22]
16. **Missing process-level resource data** for the coordinated evaluator (deviation DEV-P2R2-1). Latency/memory figures are earlier export measurements from separate sessions; no throughput or concurrency evaluation exists.

## Fresh-data study
17. **Fresh-data evaluation was not executed (owner decision).** The annotation study yielded Banglish 49 eligible (12 toxic / 37 non-toxic), native Bangla 50 (9 / 41), mixed-script 25 (9 / 16): only Banglish met the reduced 24-comment floor, only Insult-based had enough support, and the labels are **AI-assisted, owner-accepted** (AI drafts → reported teammate review → AI-assisted corrections → owner acceptance), not independent human ground truth. No model scored any fresh comment. [3B report; 3B closure note]

## Deployment and safety
18. **No production-safety guarantee.** Outputs are advisory; constructed counterfactuals show identity/religion/political-term sensitivity (political-name swaps flipped 17–33% of Model A decisions); no fairness guarantee.
19. **Licensing.** Model B weights are CC BY-NC-SA 4.0 (non-commercial; ShareAlike); dataset terms (CC BY 4.0) and their propagation to trained models, and transitive dependency licences, have not been legally reviewed; no project licence chosen. See [LICENSING_AND_DATA_USAGE.md](LICENSING_AND_DATA_USAGE.md).

## Future work (not executed)
1. Human linguistic review of the synthetic Banglish/Bangla variants (inventory preserved).
2. A new, independently collected evaluation set with real native-Bangla and natural mixed-script comments, annotated by humans with recorded per-annotator votes, with class-support planned in advance.
3. A separately predeclared protocol to study R9 and C4 (R9 cannot be promoted from these results).
4. Better modelling of Troll-based and Loathe-based categories; label-noise audit with human relabelling (requires owner authorisation).
5. Calibration under shift and reduction of external false positives; threshold policy per deployment.
6. Multi-seed neural training and equivalence margins declared in advance.
7. Application-level script routing and a measured serving test (latency, memory, concurrency) before any deployment.
8. Larger natural-spelling resources and richer Bangla normalisation dictionaries.
