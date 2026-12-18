# Research evidence index

> **Repository note.** These documents were written in the research workspace. In this repository, `CF/` = `research/results/coordinated_final/`, `CR/` = `research/results/coordinated_reporting/`, `docs/final/` = `docs/`, `handover/toxiscan_inference/` = `toxiscan_inference/`. Other `artifacts/…` and `reports/…` paths refer to the **owner's local research archive** and are intentionally not included here (see `research/README.md`).

Maps each major claim to its supporting artifact and evidence class. Paths are relative to the project root. `CF` = `artifacts/finalisation/coordinated_final`, `CR` = `artifacts/finalisation/coordinated_reporting`.
Classes: **V** verified computational result · **R** previously known Model A result (reused) · **F** first-time Model B/C held-out result · **D** validation-stage (development) finding · **C** descriptive comparison · **E** exploratory external evidence · **N** unexecuted/deferred work.

## Data and split
| Claim | Evidence | Class |
|---|---|---|
| 10,234 original pairs; 76 excluded (51 / 22 / 2 / 1); 10,158 retained | `reports/PHASE_1_REPORT.md` §6–8; `artifacts/data/cleaning_log.csv`, `excluded_pairs.csv`, `exclusion_summary.csv` | V (re-confirmed by integrity audit counts) |
| Split 7,092 / 1,532 / 1,534; 0 groups cross partitions; fingerprint `5e6569af…` | `artifacts/splits/split_manifest.csv`, `leakage_checks.csv`; `artifacts/finalisation/pretest/audit/audit_p4_open.json` (this phase) | V |
| FIT 5,653 / DEV_SEL 722 / DEV_CAL 717 | audit `inner_split`; `reports/MODEL_B_PHASE_2_REPORT.md` §3 | V |
| Bangla column is a transliteration; r = 0.9999 word counts | `PHASE_1_REPORT.md` §6; `MODEL_B_PHASE_1_REPORT.md` §5 | V / interpretation |
| Row number predicts toxicity (AUC 0.969) | `PHASE_1_REPORT.md` §1, §13 | V |
| Dataset DOI / CC BY 4.0 | `MODEL_B_PHASE_1_REPORT.md` §5; bundle `LICENSE_AND_ATTRIBUTION.txt` | V (recorded; not re-checked online) |
| Label order (9) | `artifacts/data/label_definitions.json`; bundle manifests | V |

## Model development
| Claim | Evidence | Class |
|---|---|---|
| Model A: classical beats XLM-R/CharCNN/MuRIL on validation; B4cal chosen by frozen rule | `reports/MODEL_A_FINAL_REPORT.md` §3–4, §8; `reports/PHASE_2_REPORT.md`; `artifacts/phase2/configs/finalists_frozen.json` | D |
| Model B: BanglaBERT +0.029 ML-F1 over best classical (Holm 0.010) | `MODEL_B_PHASE_1_REPORT.md` §1 | D |
| R9c selection; R9c vs F4c not significant | `MODEL_B_PHASE_2_REPORT.md` §1 | D |
| Model C: C3aug selected; R9 fails margins | `MODEL_C_PHASE_2_REPORT.md` §1; `artifacts/model_c/phase2/configs/provisional_model_selection.json`, `frozen_candidates.json` | D |
| Combined training no in-script gain; P6 only significant | `MODEL_C_PHASE_1_REPORT.md` §1 | D |
| Source-block gap 0.676 → 0.501 (C3aug) | `MODEL_C_PHASE_2_REPORT.md` §1 item 9; `COORDINATED…` §19 | D (diagnostic) |

## Held-out results
| Claim | Evidence | Class |
|---|---|---|
| B4cal 0.9518 / 0.6532 | `CF/clean_metrics.csv`; `artifacts/phase3/final_test/test_metrics_long.csv`; ledger `artifacts/phase3/final_test/test_access_ledger.jsonl` | R |
| R9c 0.9641 / 0.6991 | `CF/clean_metrics.csv` | F |
| C3aug 0.9563 / 0.6628 (Banglish), 0.9570 / 0.6635 (Bangla), balanced ML 0.6632 | `CF/clean_metrics.csv` | F |
| A+B reference balanced ML 0.6762 | `CF/clean_metrics.csv` (`SPEC(A+B)`) | R + F (analytical) |
| P1–P6 Holm family | `CF/comparisons_primary.csv`; `CR/tables/T10` | F |
| Secondary S1–S5 | `CF/comparisons_secondary.csv` | F |
| D2 (R9 vs C3aug +0.024), C4, R9 results | `CF/comparisons_descriptive.csv`; `clean_metrics.csv` | C |
| Robustness S1–S3, SYN/TYP | `CF/robustness_metrics.csv`; `CR/tables/T05`, `T08`, `T09` | R (A) / F (B, C) |
| Unicode/ZWJ results | `CR/tables/T07` | F |
| Normalisation recovery | `CR/tables/T06` | R (A) / F |
| Cross-script consistency 97.6% vs 94.6% | `CF/consistency_metrics.csv`; `CR/tables/T13` | F |
| Dev-to-test gaps | `CR/tables/T16` | D vs R/F |
| Ledger: 14 events, one start, one success; 21+29 checksums | `CF/coordinated_test_ledger.jsonl`, `internal_output_checksums.json`, `output_checksums.json`; `artifacts/finalisation/prompt4/integrity_open.json` (this phase) | V |
| Model A not rescored | ledger event `model_a_reused`; `CF/predictions/MODEL_A_saved.npz` | V |

## External
| Claim | Evidence | Class |
|---|---|---|
| BOC: R9c 0.831, C3aug 0.786, paired −0.045; 390 overlaps removed | `CF/external_results.csv`; `CF/external_boc_heldout_overlap.csv`; `CR/tables/T15`, `T15b`, `T15c` | E |
| TB-OLID C3aug 0.606; B4cal 0.609 (unpaired) | `CF/external_results.csv` | E |
| Mendeley 58sff5bdxd C3aug 0.633 (not independent) | `CF/external_results.csv` | E |
| Karim v2 excluded | `CF/external_summary.json` | V |

## Resources and licensing
| Claim | Evidence | Class |
|---|---|---|
| A 6.4 ms, +11 MiB, 4.13 MiB | `artifacts/phase3/export/verification/resources.csv`; `MODEL_A_MODEL_CARD.md` | earlier export benchmark |
| B 421 MB, 5.9 s load, 20.8 ms median, +1.26 GB | `MODEL_B_PHASE_2_REPORT.md` §export | earlier export benchmark |
| C 19.2 MiB, 3.1 ms median, peak 724 MiB | `MODEL_C_PHASE_2_REPORT.md` export table | earlier export benchmark |
| Model B weights CC BY-NC-SA 4.0 | `artifacts/model_b/phase2/export/modelB_v1/LICENSE_AND_ATTRIBUTION.txt` | V |
| No evaluator process-level CPU/memory | `COORDINATED…` §24 (DEV-P2R2-1) | V (gap) |

## Fresh-data annotation study
| Claim | Evidence | Class |
|---|---|---|
| 135 candidates; stage agreement; adequacy counts | `reports/FINALISATION_PROMPT_3B_REPORT.md`; `artifacts/finalisation/human_validation/analysis/annotation_agreement_summary.csv`, `script_eligibility_summary.csv`, `fresh_sample_adequacy.csv` | V (annotation analysis; not model performance) |
| Banglish 49 (12/37), Bangla 50 (9/41), mixed 25 (9/16) | `analysis/script_eligibility_summary.csv` (re-read in Prompt 4) | V |
| Fresh evaluation not executed — owner decision | `reports/FINALISATION_PROMPT_3B_OWNER_DECISION_CLOSURE.md` | N |
| Human linguistic review (279 items) | `artifacts/finalisation/human_validation/preparation/` | N (deferred) |

## Handover
| Claim | Evidence |
|---|---|
| Three models load from the package; 85/85 smoke checks | `toxiscan_inference/tests/smoke_test_results.json`; `MODEL_INVENTORY.md` |
| Integrity (opening / closing) | `artifacts/finalisation/prompt4/integrity_open.json`, `integrity_close.json`; `artifacts/finalisation/pretest/audit/audit_p4_open.json`, `audit_p4_close.json` |

## Discrepancies recorded (not guessed)
1. Model A reports state the dataset's licence is undocumented; the later Model B Prompt 1 provenance audit recorded Mendeley DOI and CC BY 4.0. **Resolution:** the later audit supersedes; the *collection provenance* of the comments remains undocumented.
2. Sizes are reported as MB and MiB in different reports (Model B 421 MB vs weights file 440,161,832 bytes ≈ 420 MiB); ratios are approximate.
3. Model C single-call latency appears as 3.0 and 3.1 ms in different tables.
4. Count of protected files differs by audit stage (1,785 at the Prompt 2 opening; 1,807 at Prompt 3B opening; 1,810 at this phase's opening) because later finalisation files were added; no changed or missing file was found.
