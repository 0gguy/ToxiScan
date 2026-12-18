# Licence notices for this package

Sources: each bundle's `LICENSE_AND_ATTRIBUTION.txt`, installed package metadata in the project's locked environment, and the
project's own reports. **No network access was used.** Anything marked *requires verification* has no authoritative local licence file.

> **Not legal advice. The project owner has not chosen a licence for the ToxiScan source code or models, and none is granted by this package.**

## Model B — NON-COMMERCIAL

| | |
|---|---|
| Component | `modelB_v1/model/model.safetensors` (R9c): weights **fine-tuned from `csebuetnlp/banglabert`** (revision `9ce791f3…`) |
| Licence | **CC BY-NC-SA 4.0** (Bhattacharjee et al., *BanglaBERT*, Findings of NAACL 2022) |
| Allowed | non-commercial **academic** use, with attribution |
| **Not allowed** | **commercial deployment.** The owner authorised BanglaBERT only for this non-commercial academic project |
| Redistribution | derivative weights must be shared under the **same licence (ShareAlike)** with attribution. The project owner approved publishing these weights in the public repository for non-commercial academic purposes (2026-12-18); see the attribution notice below |
| Source | `artifacts/model_b/phase2/export/modelB_v1/LICENSE_AND_ATTRIBUTION.txt` (staged copy: `artifacts/model_b/phase2/export/modelB_v1/LICENSE_AND_ATTRIBUTION.txt`) |

A Django site that loads Model B inherits this restriction. If the site might ever be used commercially, use Models A and/or C only.

### Model B attribution and licence notice (CC BY-NC-SA 4.0)

* **Original work:** BanglaBERT, by Abhik Bhattacharjee, Tahmid Hasan, Wasi Ahmad, Kazi Samin Mubasshir, Md Saiful Islam, Anindya Iqbal,
  M. Sohel Rahman and Rifat Shahriyar. Source: https://huggingface.co/csebuetnlp/banglabert (revision `9ce791f330578f50da6bc52b54205166fb5d1c8c`);
  code: https://github.com/csebuetnlp/banglabert. Paper: "BanglaBERT: Language Model Pretraining and Benchmarks for Low-Resource Language
  Understanding Evaluation in Bangla", Findings of the Association for Computational Linguistics: NAACL 2022,
  https://aclanthology.org/2022.findings-naacl.98
* **Licence:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0):
  https://creativecommons.org/licenses/by-nc-sa/4.0/ (legal code: https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode)
* **Changes made.** The ToxiScan project took the BanglaBERT encoder and fine-tuned it on the `text_bangla` column of the ToxiScan corpus
  (training partition only), adding two new linear output layers on the encoder's first-token representation: a binary layer
  (768 inputs, 1 output) and a nine-label layer (768 inputs, 9 outputs, one output per toxicity category). It then applied temperature-scaling
  calibration and fixed decision thresholds. The resulting `model.safetensors` is an adapted work, and it is shared under the same licence
  (CC BY-NC-SA 4.0).
* **Intended use:** ToxiScan's intended use of these weights is non-commercial academic research and demonstration. This statement does not add any
  restriction beyond the terms of the licence above.
* **No endorsement by the original authors is implied.**
* Provided as is, without warranties, as stated in the licence.
* The original `LICENSE_AND_ATTRIBUTION.txt` in the Model B bundle is unchanged.

## Models A and C — no third-party neural weights

Classical scikit-learn pipelines (TF-IDF + SVM / logistic regression) and spelling dictionaries built from the project's training text.
scikit-learn is BSD-3-Clause. The trained parameters are derived from the ToxiScan dataset (below); how the dataset licence propagates
to trained models has **not** been reviewed (*requires verification*). Model C's bundle states: "Research prototype (CSE 466 academic project)".

## Training data (not included in this package)

| Dataset | Licence (as recorded in project reports) | Status |
|---|---|---|
| ToxiScan corpus — Mendeley Data DOI 10.17632/23dp3t88vk.1 | CC BY 4.0 (attribution) | recorded in Model B Prompt 1 report; the local Excel files matched the published hashes. The platforms the comments came from, consent and collection provenance are **not documented** in the data record — *requires verification* before any release of the data or of text-derived artifacts |
| BOC (external, evaluation only) DOI 10.17632/9xjx8twk8p.1 | CC BY 4.0 | evaluation only; not in this package |
| TB-OLID (external, evaluation only) | AGPL-3.0 (as recorded in the coordinated report) | evaluation only; not in this package |
| Mendeley 58sff5bdxd (external, exploratory) | CC BY 4.0 | evaluation only; not in this package |

No dataset or raw comment is included in this package.

## Runtime dependencies (installed-package metadata, verified locally)

| Package | Version | Licence field |
|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| scipy | 1.18.1 | BSD |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| joblib | 1.6.0 | BSD-3-Clause |
| pandas | 3.1.2 | BSD-3-Clause |
| regex | 2026.12.2 | Apache-2.0 AND CNRI-Python |
| emoji | 2.16.0 | BSD (classifier) |
| torch | 2.14.0+cu130 | Apache-2.0 AND BSD-style (several) |
| transformers | 5.26.0 | Apache 2.0 |
| tokenizers / safetensors / huggingface_hub | 0.23.3 / 0.8.0 / 2.5.0 | Apache Software License |

Transitive dependencies were not individually audited (*requires verification* for a formal release).

## Project source code
No licence has been selected by the owner. The `src/toxiscan/` files are copied unmodified from the research project and carry no
licence header. **Do not assume an open-source licence.**
