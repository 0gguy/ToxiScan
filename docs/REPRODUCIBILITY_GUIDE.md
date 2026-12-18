# Reproducibility guide

> **Repository note.** These documents were written in the research workspace. In this repository, `CF/` = `research/results/coordinated_final/`, `CR/` = `research/results/coordinated_reporting/`, `docs/final/` = `docs/`, `handover/toxiscan_inference/` = `toxiscan_inference/`. Other `artifacts/…` and `reports/…` paths refer to the **owner's local research archive** and are intentionally not included here (see `research/README.md`).

What is reproducible, from what, and what must **not** be re-run. Everything below is based on the project's actual files; where full reproduction is impossible or unsafe it says so.

## 1. Directory structure of the original research workspace (owner's local archive)
| Path | Content |
|---|---|
| `Banglish.xlsx`, `Bangla.xlsx`, `Banglish.ipynb` | original dataset files and original EDA notebook — **read-only, never modified** (SHA-256 recorded in `reports/PHASE_1_REPORT.md` §2) |
| `src/toxiscan/` | research code: `config.py`, `data_prep.py`, `splitting.py`, `baselines.py`, `evaluation.py`, … (shared), `phase2/`, `phase3/` (Model A), `model_b/` (+`phase2/`), `model_c/` (+`phase2/`), `finalisation/` (evaluator, ledger, audit) |
| `scripts/` | phase drivers (`run_phase1.py`, `run_phase2.py`, `p3_*.py`, `model_b_*.py`, `model_c_*.py`), `finalisation_pretest.py`, `coordinated_final_evaluate.py`, `finalisation_prep/`, `finalisation_reporting/` |
| `Banglish*.ipynb`, `Bangla*.ipynb`, `Combined*.ipynb` | phase notebooks built from the scripts (`scripts/build_*_notebook.py`) |
| `artifacts/` | data, splits, models, metrics, predictions, figures, logs, exports, ledgers, finalisation evidence |
| `reports/` | phase reports, the coordinated evaluation report, A/B/C comparison, Prompt 3A/3B reports |
| `tests/` | unit tests per phase |
| `docs/final/`, `handover/toxiscan_inference/` | this documentation set and the portable inference package (in this repository: `docs/` and `toxiscan_inference/`) |
| `requirements*.txt` | direct and locked dependency lists (`requirements-lock.txt`, `requirements-model-b-phase2-lock.txt`, `requirements-model-c-lock.txt`) |

## 2. Data requirements and licensing
The two original Excel files (10,234 rows each). Source: Mendeley Data DOI 10.17632/23dp3t88vk.1 (CC BY 4.0 as recorded; local files matched the published SHA-256). External datasets for the optional external evaluation: BOC (DOI 10.17632/9xjx8twk8p.1), TB-OLID, Mendeley 58sff5bdxd, Karim v2 — each with its own licence ([LICENSING_AND_DATA_USAGE.md](LICENSING_AND_DATA_USAGE.md)). The raw comments must not be redistributed without an owner/licence decision.

## 3. Environment
Windows 10, Python 3.13.1 in `.venv`; CPU i5-12400F (12 logical), 16 GB RAM; neural training used an NVIDIA RTX 3060 (bf16). Key pinned versions: numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.2, torch 2.14.0+cu130, transformers 5.26.0, tokenizers 0.23.3, safetensors 0.8.0. The environment equals the lock file (verified by the integrity audits, 149 packages). Pretrained checkpoints are pinned by revision (BanglaBERT `9ce791f3…`, XLM-R `e73636d4…`) and were loaded offline from a local Hugging Face cache (`.hf_cache`, not part of the handover). An isolated `.venv_normalizer` was used only for the official-normaliser parity check.

## 4. Shared split and leakage controls
`artifacts/splits/split_manifest.csv` (SHA-256 `d274ed7c…0e20`, fingerprint `5e6569af…a78c`) is the single split for all models. Regeneration is deterministic (`src/toxiscan/splitting.py`, seed 42; unit-tested), but **do not regenerate or replace** it. Verified at every phase boundary: 7,092 / 1,532 / 1,534; 0 of 9,959 groups cross partitions; FIT/DEV_SEL/DEV_CAL identical across models.

## 5. Random seeds
Split 42 · classical models 42 · BanglaBERT R9c 42 · bootstrap 2,000 resamples seed 42 · Model C augmentation salt `mc2-aug` · Prompt 3B sampling seed 4662026 (proposed selection only). Neural runs are seed-sensitive (seed 17 vs 42 differed by +0.012 ML-F1 in Model C Prompt 1); exact bitwise reproduction of GPU training is **not** claimed.

## 6. Development stages and scripts (historical)
| Stage | Driver | Report |
|---|---|---|
| Phase 1: audit, cleaning, split, baselines (Model A) | `scripts/run_phase1.py`, `Banglish_Phase1.ipynb` | `reports/PHASE_1_REPORT.md` |
| Phase 2: optimisation, neural experiments (A) | `scripts/run_phase2.py`, `p2_*.py` | `reports/PHASE_2_REPORT.md` |
| Phase 3: spelling methodology, normalisation, final test, export (A) | `scripts/p3_*.py` | `reports/PHASE_3_REPORT.md`, `MODEL_A_FINAL_REPORT.md` |
| Model B Prompts 1–2 | `scripts/model_b_*.py` | `MODEL_B_PHASE_1/2_REPORT.md` |
| Model C Prompts 1–2 | `scripts/model_c_*.py` | `MODEL_C_PHASE_1/2_REPORT.md` |
| Finalisation: pretest, coordinated evaluation | `scripts/finalisation_pretest.py`, `scripts/coordinated_final_evaluate.py` | `FINAL_EVALUATION_READINESS_*`, `COORDINATED_FINAL_EVALUATION_REPORT.md` |
| Reporting assets | `scripts/finalisation_reporting/` | `ABC_FINAL_COMPARATIVE_ANALYSIS.md` |
| Fresh-data annotation analysis | `scripts/finalisation_prep/` | `FINALISATION_PROMPT_3A/3B_*.md` |
Notebooks are generated from, and equivalent to, the scripts; the scripts are the primary record. Phase 1 takes ≈ 3.4 min on CPU. Neural stages need a CUDA GPU (training times per run are in the reports, e.g. XLM-R ≈ 20 min per run on the RTX 3060).

## 7. How to inspect saved results (safe, read-only)
- Tables: `artifacts/finalisation/coordinated_final/*.csv` and `coordinated_reporting/tables/*.md`; figures in `coordinated_reporting/figures/`.
- Per-phase metrics: `artifacts/{metrics,phase2,phase3,model_b/phase2,model_c/phase2}/metrics/`.
- Integrity: `artifacts/finalisation/pretest/audit/` (protected-file hash snapshots), `artifacts/finalisation/prompt4/` (this phase).
- Load a model: use the inference package (`toxiscan_inference/` in this repository), or the research runtimes directly with `PYTHONPATH=src`.

## 8. How the coordinated evaluation was executed (HISTORICAL EVIDENCE — do not run)
Run `COORD-20261213-03`, 2026-12-13 23:03:10–23:32:06 (+06:00), exit code 0:
```
.venv\Scripts\python.exe scripts\coordinated_final_evaluate.py --operator "<owner name>"
```
Safeguards (all verified before the run): an owner-written `AUTHORISATION.json` (SHA-256 `fd10db1c…`) matching the rev2 guide; frozen evaluator manifest rev2 (174 files) and pinned hashes; readiness and failure-policy checkpoints; Model A's original test ledger intact; no Model B/C `final_test` outputs; empty output directory; a hash-chained append-only ledger whose `evaluation_started` record is written and fsynced **before** any held-out content is read; an exclusive lock retained after the run; no automatic restart. The ledger holds 14 events (one start, one terminal success); 21 internal + 29 final output checksums.
> **This must not be re-run in this project.** The evaluator refuses a second launch (ledger state `completed`, lock retained). Superseded scripts (`p3_final_evaluate.py`, `model_b_final_evaluate.py`, `model_c_final_evaluate.py`) must never be run. A new held-out evaluation would need a new isolated workspace, a new split/test set and a new owner authorisation.

## 9. What can and cannot be reproduced
| Item | Status |
|---|---|
| Data cleaning, grouping, split | reproducible from the two Excel files (deterministic) |
| Classical models (A, C, B2b) | reproducible from scripts and the split (deterministic seeds; sklearn version pinned) |
| BanglaBERT/XLM-R fine-tuning | re-runnable with the pinned checkpoints and a GPU; **exact numbers may differ** (GPU nondeterminism, seed variance) |
| Held-out numbers in the reports | readable from the saved, checksummed outputs; **not** re-derivable by rerunning the evaluator |
| Model A test numbers | fixed by its earlier single test run and ledger |
| External datasets | need separate downloads; local copies are used by saved loaders; versions are not controlled here |
| Fresh-data evaluation | **not executed**; no artefacts to reproduce |
Exact reproducibility beyond this verified evidence is not claimed.
