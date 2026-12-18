# ToxiScan inference package (portable ML handover)

*Banglish Toxicity and Hate Speech Detector — CSE 466, East Delta University. Owner: Masnoon Mohammad Tahseen Islam.*

This folder is **everything the Django teammate needs to call the three selected ToxiScan models**. It is self-contained: it does
not need the research project, the datasets, the notebooks or the training checkpoints.

| Model | Candidate | Input script | Entry class (frozen runtime) | Size on disk |
|---|---|---|---|---|
| **A** | B4cal (calibrated linear SVM, word + char TF-IDF) | Banglish (Latin letters) | `toxiscan.phase3.inference.ToxiScanA` | 4.2 MB |
| **B** | R9c (fine-tuned BanglaBERT, recalibrated) | Bangla (Bengali script) | `toxiscan.model_b.phase2.export_runtime.ToxiScanB` | **≈ 421 MiB (weights file 440 MB), non-commercial licence** |
| **C** | C3aug (TF-IDF logistic regression + spelling augmentation) | Banglish **and** Bangla, one model | `toxiscan.model_c.phase2.export_runtime.ToxiScanC` | 20 MB |

**Use this one interface:** `toxiscan_handover.ToxiScanService` (a thin adapter that gives all three models the same JSON shape).
The caller chooses the model (`model_id` = `"A"`, `"B"` or `"C"`). There is **no automatic script router**.

```python
import sys; sys.path.insert(0, "<path-to>/toxiscan_inference/src")      # once, at start-up
from toxiscan_handover import ToxiScanService
svc = ToxiScanService(models=("A", "C"))          # load ONCE per process
result = svc.predict("tumi ekta ...", model_id="C")
```

Start with **[INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md)** (step by step), then **[API_CONTRACT.md](API_CONTRACT.md)** (exact JSON).

## Files in this package

| Path | Needed? | What it is |
|---|---|---|
| `src/toxiscan_handover/` | **yes** | the adapter (`ToxiScanService`) — new, separate from the frozen research code |
| `src/toxiscan/` (49 files) | **yes** | the frozen research runtimes + their import closure, copied byte-for-byte, unedited |
| `artifacts/phase3/export/modelA_v1/` | yes for A | Model A bundle (manifest-checksummed) |
| `artifacts/model_c/phase2/export/modelC_v1/` | yes for C | Model C bundle |
| `artifacts/model_b/phase2/export/modelB_v1/` | yes for B | Model B bundle (≈ 421 MiB; see [LICENSE_NOTICES.md](LICENSE_NOTICES.md)) |
| `artifacts/data/label_definitions.json` | yes | nine category names + binary definition; read at import by Model B's config module |
| `requirements-inference.txt` | yes | pinned dependencies |
| `examples/minimal_example.py` | optional | minimal call example |
| `tests/smoke_test.py` | recommended | integration smoke test (invented strings only; not an evaluation) |
| `scripts/stage_from_research.py` | owner only | re-assembles this package from the research folder (read-only on the research folder) |
| `PACKAGE_MANIFEST.json` | recommended | SHA-256 of every file in this package |

**Do NOT copy or request:** the Excel datasets, `artifacts/splits`, any `*.csv` of predictions, training checkpoints, `.venv`,
notebooks, logs, human-annotation workbooks, the other export bundles (`modelB_v1_fallback_*`, `modelC_v1_alt_*`) — none is needed.

## Verify the package

```
python -I tests/smoke_test.py            # all three models;  add  --models A C  to skip Model B
```
See [MODEL_INVENTORY.md](MODEL_INVENTORY.md) for what was verified and the known runtime behaviours you must handle in the application.

## Important

* Outputs are **advisory**. A human moderator must make every moderation decision.
* Model B weights are **CC BY-NC-SA 4.0 (non-commercial academic use only)**.
* This package is **not** a Django app. No web framework, database or API server is included.
* Status: *model inference handover prepared and verified* (see MODEL_INVENTORY.md). Django integration is **not** complete.
