# Model inventory and verification record

## Selected models (frozen; not changed by this handover)
| | Model A | Model B | Model C |
|---|---|---|---|
| Candidate | **B4cal** | **R9c** | **C3aug** |
| Bundle (relative to package root) | `artifacts/phase3/export/modelA_v1` | `artifacts/model_b/phase2/export/modelB_v1` | `artifacts/model_c/phase2/export/modelC_v1` |
| Model version string | `modelA-classical_B4cal` | `modelB-R9c-20261208` | `modelC-modelC_union_lr_aug` |
| Runtime class | `toxiscan.phase3.inference.ToxiScanA` | `toxiscan.model_b.phase2.export_runtime.ToxiScanB` | `toxiscan.model_c.phase2.export_runtime.ToxiScanC` |
| Constructor | `ToxiScanA()` (default bundle) | `ToxiScanB()` | `ToxiScanC()` |
| Predict | `predict(str)->dict`, `predict(list)->list` | same | same (`predict_batch` is an alias) |
| Manifest SHA-256 (pinned inside the runtime) | `9a47681b258e40c2…` | `111194dc4e954c4c…` | `5e76a97a02e223c8…` |
| Files in bundle | 10 | 11 | 11 |
| Size | 4.2 MB | ≈ 421 MiB (weights file 440 MB) | 20 MB |
| Input | Latin-letter Banglish | Bengali script | either script (mixed accepted, flagged) |
| Decision thresholds | binary 0.5; categories 0.25 | binary 0.8; categories 0.4 | binary 0.5; categories 0.3 |
| Licence of weights | no third-party weights | **CC BY-NC-SA 4.0 (non-commercial)** | no third-party weights |

The runtimes verify, on every load, that `manifest.json` matches a hash pinned in the runtime source and that every bundle file
matches the manifest. A modified or moved bundle is refused (`UntrustedArtifactError`).

Not included (not needed): `modelB_v1_fallback_classical`, `modelB_v1_fallback_xlmr`, `modelC_v1_alt_C4`, `modelC_v1_alt_R9`
(alternatives, not selected). `toxiscan.model_b…ToxiScanB` can load the classical fallback, but that code path is not in this
package's verified scope.

## Why the research code is inside the package
The three runtimes resolve their model folder from **their own file location** and import shared research modules (feature
extraction, calibration, normalisers). They cannot be installed as a single file. They were copied **byte-for-byte** (49 files,
including label definitions) and are **not edited**; the adapter in `src/toxiscan_handover/` is the only new code. Some copied modules
are training-time code pulled in by import (e.g. `toxiscan/phase2/train.py`); they are not executed at inference and cannot be removed
without editing the frozen files, so they were kept.

## Verification performed (software integration only, not research evaluation)
Run: `python -I tests/smoke_test.py --forbid-root <research root> --allow-root <research root>/.venv` with the working directory
outside the project and the research `src` **not** on `sys.path`. Recorded in `tests/smoke_test_results.json`.

* every bundle file present and matching its manifest checksum (all three bundles);
* `toxiscan` is imported from this package; all three models load from the package;
* category names/order equal the manifest labels (nine, authoritative order);
* invented inputs per model: Banglish, Bangla, mixed-script, empty, whitespace, unsupported script, emoji-only, non-string, 2,500-char;
* every result serialises with `json.dumps`; adapter probabilities and decisions are exactly equal to the native ones;
* model warnings preserved verbatim; unscored inputs return `scored=false` with null predictions;
* repeat calls identical; batch results equal single-call results;
* an exception inside the runtime becomes an `error` result with no message or path leaked;
* **no network use** (audit hook on socket connect/resolve) and **no file opened under the research tree** outside the package and the
  virtual environment (audit hook on `open`).

**Finding during verification:** the isolated run revealed a hidden dependency — Model B's config module reads
`artifacts/data/label_definitions.json` at import time. It is now included (nine names + binary definition only, no data).

Result: **85 / 85 checks passed** (see `tests/smoke_test_results.json`; statuses and booleans only, no scores recorded).

## Not verified
* Other Python versions, operating systems, CPU-only PyTorch wheel, other package versions.
* Concurrent / multi-worker behaviour, throughput, latency inside a web server (no load or latency test was run).
* Thread-safety beyond the adapter's per-model lock.
* Model B memory and load time in this package (earlier export measurements: ~1.26 GB extra RAM, ~6 s load, 20.8 ms median single call).
* Behaviour on real comments (these are research models; see the project reports for their evaluation and limits).

## Integration readiness
**Models A, B and C load from this package and pass the smoke test.** Integration can begin. Django integration itself has **not**
been done or tested. Model B is usable only under its non-commercial licence.
