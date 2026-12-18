# Licensing, data usage and redistribution inventory

> **Repository note.** These documents were written in the research workspace. In this repository, `CF/` = `research/results/coordinated_final/`, `CR/` = `research/results/coordinated_reporting/`, `docs/final/` = `docs/`, `handover/toxiscan_inference/` = `toxiscan_inference/`. Other `artifacts/…` and `reports/…` paths refer to the **owner's local research archive** and are intentionally not included here (see `research/README.md`).

*Compiled from local files only (bundle `LICENSE_AND_ATTRIBUTION.txt` files, installed-package metadata, the project's reports). **No network access was used and nothing was checked against upstream sources today.** This is an engineering inventory, not legal advice. Items marked **VERIFY** have no authoritative local licence file or an unresolved question.*

## 1. Summary
| Question | Answer |
|---|---|
| Academic, non-commercial use of all three models | Allowed under the terms below (Model B only because the owner authorised BanglaBERT for non-commercial academic use) |
| **Commercial deployment** | **Not cleared.** Model B is explicitly forbidden (CC BY-NC-SA 4.0). For A and C: dataset-term propagation, provenance/consent of the underlying comments, dependency licences and safety validation are unreviewed — **VERIFY** |
| Model-weight redistribution | A and C: no third-party weights, but derived from CC BY 4.0 data — owner decision. **B: ShareAlike (CC BY-NC-SA 4.0) with attribution if redistributed.** The owner approved publication of all three models in the public repository (2026-12-18); Model B for non-commercial academic purposes only |
| Dataset redistribution | Primary corpus CC BY 4.0 per project records (attribution; DOI below). Raw comments, labels, predictions on them and any text-derived artifact need an owner decision (provenance undocumented — **VERIFY**). External datasets have their own licences (AGPL-3.0 for TB-OLID) |
| Source-code redistribution | **No project licence has been selected.** Do not assume one. Copied runtime modules carry no licence header |

## 2. Component inventory
| Component | Licence / terms (source) | Use | Redistribution | Notes |
|---|---|---|---|---|
| **ToxiScan corpus** (Banglish.xlsx, Bangla.xlsx) — Mendeley Data DOI 10.17632/23dp3t88vk.1 | CC BY 4.0 (recorded in `MODEL_B_PHASE_1_REPORT.md` §5, Model B licence addendum; local files matched the published SHA-256) | training/evaluation | with attribution under CC BY 4.0, **subject to VERIFY of provenance** | Collection platforms, consent and annotator details undocumented; Bangla column is a transliteration |
| **BanglaBERT** `csebuetnlp/banglabert` rev `9ce791f3…` and the fine-tuned **R9c weights** | **CC BY-NC-SA 4.0** (`modelB_v1/LICENSE_AND_ATTRIBUTION.txt`; Bhattacharjee et al., Findings of NAACL 2022) | **non-commercial academic only**, authorised by the owner for this project | derivative weights **ShareAlike** under the same licence, with attribution | Prominent in model card and package; Publication approved by the owner (2026-12-18); attribution, source links and the changes made are in `toxiscan_inference/LICENSE_NOTICES.md` (440 MB, stored with Git LFS) |
| `csebuetnlp/normalizer` (official BanglaBERT normaliser) | CC BY-NC-SA 4.0 (its README; correction recorded in `MODEL_B_PHASE_1_REVIEW_ADDENDUM.md`) | parity check and experiment R10 only, in an isolated venv; **not** in any export | n/a | not shipped |
| XLM-R base `FacebookAI/xlm-roberta-base` | MIT | development models (Model A reference, F5c, R2/R9) and alternative exports | permitted by MIT, subject to the dataset terms | alternatives only; not in the handover |
| MuRIL `google/muril-base-cased` | Apache-2.0 | tokenizer audit (Model C); trained only in Model A experiments (category head failed) | — | not exported |
| `l3cube-pune/bengali-bert` | CC BY 4.0 | audited, not trained | — | |
| Classical bundles A and C | no third-party weights; sklearn BSD-3-Clause; bundle text: "Research prototype (CSE 466 academic project)" | handover | owner decision (derived from CC BY 4.0 data) | |
| Normaliser dictionaries | built from the training text only (derived from the corpus) | shipped inside bundles | follows the dataset decision | |
| **BOC** (external) DOI 10.17632/9xjx8twk8p.1 | CC BY 4.0 (Model B licence addendum; COORDINATED report notes it as "documented in the loader") | evaluation only | not shipped | **VERIFY** (not restated in evaluation outputs) |
| **TB-OLID** (external) | AGPL-3.0 (COORDINATED §18/§20) | evaluation only | not shipped; AGPL copyleft needs care if any derived code/data is published | |
| **Mendeley 58sff5bdxd** (external) | CC BY 4.0 | exploratory evaluation (shares origin with ToxiScan) | not shipped | |
| **Karim v2** (external) | MIT (Model B licence addendum) | excluded (overlap 2.2% > 1%) | not shipped | |
| Python dependencies (installed metadata) | numpy BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0; scipy BSD; scikit-learn / joblib / pandas BSD-3-Clause; regex Apache-2.0 AND CNRI-Python; emoji BSD; torch Apache-2.0 AND BSD-style (several); transformers Apache 2.0; tokenizers / safetensors / huggingface_hub Apache | inference and training | normal package terms | transitive dependencies not individually audited — **VERIFY** for a release |
| **ToxiScan source code** | **none selected** | — | **owner approval required** | do not apply an open-source licence without the owner |
| Human-annotation workbooks (fresh-data study) | private; contain comments and reviewer outputs | not to be shared | **never publish** | |
| Reviewer/teammate contributions, AI-drafts | AI products/versions not recorded | — | — | provenance of AI-assisted labels is not licence-cleared — **VERIFY** |

## 3. Release flags (reviewed during GitHub release preparation) — do not publish before decisions
1. **Do not upload** `Banglish.xlsx`, `Bangla.xlsx`, `fresh_*_cleaned.xlsx`, any annotation workbook (`artifacts/finalisation/human_validation/`), prediction arrays, `.venv` (3.9 GB), `.hf_cache` (3.7 GB), `artifacts/` as a whole (29 GB), checkpoints (e.g. `*/last.pt` 3.3 GB, `*.safetensors` 1.1 GB).
2. **Model B weights** (`modelB_v1/model/model.safetensors`, 440 MB): CC BY-NC-SA 4.0 — decide whether to release at all, and if so under the same licence with attribution; GitHub's normal file limit also forbids a plain commit.
3. Choose a project licence **or** decide to publish documentation/code only without models; keep dataset attribution (DOI 10.17632/23dp3t88vk.1) and BanglaBERT attribution.
4. Confirm the dataset's collection provenance and consent before releasing any text-derived artifact (dictionaries contain words from the training comments).
5. Confirm BOC/TB-OLID/Karim licences and AGPL-3.0 implications before including any external-data-derived material.
6. Add `.gitignore` coverage for `.venv`, `.hf_cache`, `artifacts/**/checkpoints`, `*.pt`, `*.npz` predictions, workbooks. (Implemented in the repository's `.gitignore`; see `DECISIONS.md` for the release decisions.)
7. Remove personal information (e.g. owner contact details) from any published file; no secrets or credentials were found in the handover package.

## 4. Attribution texts to carry forward
- Dataset: ToxiScan corpus, Mendeley Data, DOI 10.17632/23dp3t88vk.1, CC BY 4.0.
- BanglaBERT: Bhattacharjee et al., "BanglaBERT: Language Model Pretraining and Benchmarks for Low-Resource Language Understanding Evaluation in Bangla", Findings of NAACL 2022; CC BY-NC-SA 4.0.
- Group-aware iterative stratification adapted from Sechidis, Tsoumakas & Vlahavas (2011) (as cited in the project's Phase 1 report).
