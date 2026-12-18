# research/ — selected research materials

This folder documents **how** the frozen models were built and evaluated. It is reference material: nothing in it is needed to run the models
(that is `toxiscan_inference/`), and nothing in it should be re-run.

| Folder | Contents |
|---|---|
| `src/toxiscan/` | research Python package (all phases), source only |
| `scripts/` | phase scripts and notebook builders. ⚠ **Do not run** the training, `*_final_evaluate.py`, `*_fresh_evaluate.py` or `coordinated_final_evaluate.py` scripts. The held-out evaluation was executed once and is closed. They also need the datasets and artifacts, which are not included |
| `notebooks/` | seven phase notebooks (Banglish 1–3, Bangla 1–2, Combined 1–2) with **all outputs stripped** |
| `requirements/` | pinned environment files used in the research (for reference) |
| `results/coordinated_final/` | saved **aggregate** results of run `COORD-20261213-03` (metrics, comparisons, robustness, consistency, external summaries, checksums) |
| `results/coordinated_reporting/` | derived tables and figures F01–F10 |
| `results/label_definitions.json` | binary and nine-category label definitions |
| `reports/` | coordinated evaluation report, A/B/C comparative analysis, fresh-data closure note |

## Not included (kept in the owner's local research archive)
* Datasets and annotation workbooks (`*.xlsx`), splits, per-comment predictions, provenance and overlap tables.
* Training checkpoints, unselected model bundles, logs, and the evaluation ledger, lock and authorisation files.
* Earlier phase reports. Paths such as `artifacts/…` or `reports/…` in the documentation refer to that archive.

## Data availability
The ToxiScan corpus is published on Mendeley Data (DOI 10.17632/23dp3t88vk.1, CC BY 4.0); obtain it from there. The external datasets
(TB-OLID, Mendeley 58sff5bdxd, BOC) must be obtained from their own sources under their own terms. The fresh-data comments and
annotations are **not** published.

## Note on short example strings
A few source files and notebooks contain short, generic, benign constructed example phrases (for example in tokenizer or normaliser demos).
Some coincide with common sentences in the corpus. They are not private data, and the frozen runtime copies are kept unedited.
