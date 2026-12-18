# ToxiScan Model A export (v1)

* Decision model: `classical_B4cal` (word 1-2 + char_wb 2-5 TF-IDF, linear SVM, Platt calibration,
  tuned thresholds), frozen in Phase 2 and selected by the pre-declared Phase 3 rule on development data.
* Informational path: spelling normaliser N2 (training-only dictionary) + the same model.
* Interface: `toxiscan.phase3.inference.ToxiScanA` -> `predict(text)`, `predict_batch(texts)`; JSON output
  described by `output_schema.json`. CPU only, no network.
* Advisory only. Never use the output to remove content, ban or sanction anyone automatically.
* Trusted loading: files are verified against `manifest.json`; the manifest hash is pinned in code.
  Do not point the loader at files from users or the internet.
* See reports/MODEL_A_MODEL_CARD.md for intended use, limitations and evaluation.
