# 04 — Model integration (how application code calls the models)

**Authoritative sources:** [`toxiscan_inference/API_CONTRACT.md`](../toxiscan_inference/API_CONTRACT.md) (exact JSON fields) and
[`toxiscan_inference/INTEGRATION_GUIDE.md`](../toxiscan_inference/INTEGRATION_GUIDE.md) (step by step). If this summary ever
disagrees with them, they win.

## Package structure (do not restructure)
```
toxiscan_inference/
  src/toxiscan_handover/   <- the ONLY interface application code should import (ToxiScanService)
  src/toxiscan/            <- frozen research runtimes (byte-for-byte copies; do not edit)
  artifacts/               <- checksum-pinned model bundles A, B (Git LFS weights), C + label_definitions.json
  requirements-inference.txt, tests/, examples/, PACKAGE_MANIFEST.json
```
The runtimes locate their bundles relative to their own file location. Keep `src/` and `artifacts/` side by side, exactly as shipped.

## Environment
Verified only on **Python 3.13.1, Windows 10, CPU**, with the pinned versions in `requirements-inference.txt`. Other versions and operating systems are untested.
```
python -m venv .venv
.venv\Scripts\activate                      # Windows
pip install -r toxiscan_inference/requirements-inference.txt
```
If you load only A and C, you may skip the "Model B only" block (torch, transformers, …).

## Load once per process
```python
import sys
sys.path.insert(0, "<absolute path to>/toxiscan_inference/src")   # once, at start-up (e.g. Django settings / AppConfig.ready)
from toxiscan_handover import ToxiScanService, ModelLoadError, CATEGORY_ORDER
svc = ToxiScanService(models=("A", "B", "C"), lazy=False)        # or ("A", "C") without Model B
```
* Create the service **once** (module-level singleton or `AppConfig.ready()`), not per request. Loading Model B takes seconds.
* `ModelLoadError` is raised if a bundle is missing, is an un-downloaded LFS pointer, or fails its checksum.

## Calls
| Call | Returns |
|---|---|
| `svc.predict(text, model_id, include_native=False)` | one result dict |
| `svc.predict_batch(texts, model_id, include_native=False)` | list of dicts in the same order |
| `svc.model_info(model_id)` | candidate, version, manifest hash, labels |
| `svc.loaded_models()` | e.g. `["A", "C"]` |

* `model_id` is **mandatory**: `"A"`, `"B"` or `"C"`. There is **no automatic router**; the user or the application chooses explicitly.
  An invalid id raises `ValueError` (a programming error).
* An inference-time failure does **not** raise. It returns `status: "error"`, `scored: false`. Log the details server-side only.

## Result fields you will use
* `status`: one of `ok`, `ok_with_warnings`, `empty`, `invalid_type`, `too_long`, `unsupported_script`, `unsupported_no_letters` or `error`.
* `scored`: **if false, `binary` and `categories` are null. Never display an unscored result as "non-toxic".**
* `binary`: `{is_toxic, probability, threshold}`.
* `categories`: nine entries in `category_order`, each `{probability, decision, threshold}`.
* `warnings.model`: verbatim runtime warnings. Show them. `warnings.application_advisory` is adapter policy text.
* `human_review`: `{recommended, reasons, origin}`. Show it prominently.
* `normalisation_advisory`: informational only. Never present it as the decision.
* `extras.binary_category_disagreement` and `extras.decision_confidence` (Model C only).
* `input_script`: Model C only; `available: false` for A and B.
* `versions` and `error`.

## Input rules
* Maximum **2,000 characters**. Over-length text returns `too_long` and is not scored. **Reject oversized comments in the form, or send
  them to human review; never silently truncate.**
* The runtime holds a per-model lock, so calls into one model are serialised. Concurrent throughput was not benchmarked.

## Verify before integrating
```
python -I toxiscan_inference/tests/verify_package.py            # checksums (add --models A C if Model B's LFS weights are not downloaded)
python -I toxiscan_inference/tests/smoke_test.py                # loads models, invented strings only (add --models A C)
```
