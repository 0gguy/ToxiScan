# Integration guide for the Django teammate

You do **not** need to understand the machine learning. You need to (1) install the package, (2) load the models once, (3) call
`predict`, (4) show the result as *advice for a human moderator*. This guide builds no Django code; it only shows what to call.

## 1. Which files to obtain
The folder `toxiscan_inference/` comes with the repository (about 466 MB including Model B's 440 MB weights, which are stored with Git LFS). **Do not delete files from it:** `PACKAGE_MANIFEST.json` describes all three models. If you do not need Model B yet, you may skip *downloading* its LFS weights (see the repository `ONBOARDING.md`), load only `("A", "C")`, and verify with `python -I tests/verify_package.py --models A C` and `python -I tests/smoke_test.py --models A C`. Models A and C need neither PyTorch nor the Model B files.

## 2. Where to put it
Anywhere **outside** your Django app packages, for example next to `manage.py`:
```
my_site/
  manage.py
  my_site/ ...
  toxiscan_inference/        <- this folder, unmodified
```
Do not rename or move folders inside it: the frozen runtimes find their model files from their own location
(`artifacts/...` beside `src/`) and refuse a model folder anywhere else.

## 3. Create a virtual environment and install
Verified with **Python 3.13.1 on Windows 10**. Other Python versions or operating systems were **not** tested.
```
python -m venv .venv
.venv\Scripts\activate
pip install -r toxiscan_inference\requirements-inference.txt
```
Installing PyTorch (needed only for Model B) is large; it needs a PyTorch wheel for your platform (the verified build was
`torch 2.14.0+cu130`, run on CPU). Without Model B you only need the first block of the requirements file.
Django itself is **not** listed (it is your project's own dependency). Nothing needs internet at run time.

## 4. Verify before you integrate
```
python -I toxiscan_inference\tests\smoke_test.py            # add  --models A C  if Model B is absent
```
Expect `… checks passed` with exit code 0. It uses invented strings only.

## 5. Load the models once per process
Loading reads the model files and checks every file's SHA-256 (Model B takes seconds and about 1.3 GB of extra memory according to
earlier export measurements; the classical models are quick and small). **Never load per request.**

`my_site/toxiscan_service.py` (example):
```python
import sys
from pathlib import Path
from functools import lru_cache

PKG = Path(__file__).resolve().parent.parent / "toxiscan_inference"
sys.path.insert(0, str(PKG / "src"))                  # must come first

from toxiscan_handover import ToxiScanService          # noqa: E402


@lru_cache(maxsize=1)
def get_service() -> ToxiScanService:
    return ToxiScanService(models=("A", "C"))          # add "B" only if you accept the memory and the licence terms
```
Call `get_service()` from a view; the first call loads, later calls reuse. With several worker processes (e.g. gunicorn/uwsgi
workers) **each worker loads its own copy** — plan memory accordingly. Do not call `get_service()` from `settings.py`/import time
of every management command; call it at app start-up (`AppConfig.ready()`) or lazily from the first request.

## 6. Predict
```python
svc = get_service()
result = svc.predict(comment_text, model_id="C")           # one dict
results = svc.predict_batch([c1, c2, c3], model_id="C")    # list of dicts, same order
```
You choose the model:
* **A** — comments written in Latin letters (Banglish).
* **B** — comments written in Bengali script. Banglish is refused by B (`unsupported_script`).
* **C** — either script, one model. A good default if you do not want to route.
There is no automatic router in the package. If you want one, write it in your application (for Model C the result already tells you the
detected script in `input_script.detected`).

## 7. Read the binary result
```python
if result["scored"]:
    toxic = result["binary"]["is_toxic"]           # bool
    p = result["binary"]["probability"]            # calibrated probability that the comment is toxic
```
## 8. Read the nine categories
```python
if result["scored"]:
    for name in result["category_order"]:          # fixed order, nine names
        c = result["categories"][name]             # {"probability":…, "decision": bool, "threshold":…}
        if c["decision"]:
            ...                                    # e.g. show "Insult-based"
```
The nine category probabilities are separate per-category outputs (not a softmax; they are not required to add up to 1). The binary result is a separately learned output, not a summary of the categories. A comment can have zero, one or several categories.
A toxic binary result with no category (or the reverse) is possible; the result then carries `extras.binary_category_disagreement`.

## 9. Warnings
`result["warnings"]["model"]` is copied from the model code (script mismatch, emoji, chunked long input, …). Show or log them.
`result["warnings"]["application_advisory"]` is policy text added by the adapter. `result["human_review"]` says whether the model code
recommends human review and why. Treat `recommended: true` as "queue for a moderator".

## 10. Unsupported input
Always test `result["scored"]` first. If `scored` is `false` (`empty`, `invalid_type`, `too_long`, `unsupported_script`,
`unsupported_no_letters`, `error`), `binary` and `categories` are `null` — **this does not mean the comment is safe**. Decide in your
application what to do (usually: send to a human or show "could not be analysed"). Never treat `null` as non-toxic.

**Known gap:** Model A scores almost any non-empty text (even Bangla-script or Japanese) and only adds a warning. If you use A,
filter the script yourself or check `warnings.model`.

## 11. Serialise to JSON
The result is already JSON-serialisable (`json.dumps(result)` / Django's `JsonResponse(result)`). Avoid returning the whole object to
end users; return only what your UI needs. Do not store raw comments in logs.

## 12. Handle exceptions safely
`predict` returns `status: "error"` instead of raising when inference fails (the reason is only in the server log). Start-up
problems raise `ModelLoadError`. Wrap start-up, and show end users a generic message:
```python
from toxiscan_handover import ModelLoadError
try:
    svc = get_service()
except ModelLoadError:
    logger.exception("ToxiScan unavailable")
    # degrade gracefully: queue comments for human review
```
Never put the exception text or file paths in an HTTP response.

## 13. Do not block or exhaust the server with long inputs
* The runtimes refuse text over **2,000 characters** (`too_long`, no truncation). Reject oversized comments before calling, or send them to **human review**. **Never silently truncate** a comment: truncation can change its meaning and toxicity assessment. Also cap the
  request body size in Django (`DATA_UPLOAD_MAX_MEMORY_SIZE`).
* Limit batch size (for example 32 texts per call) and rate-limit callers.
* Model B can be slow; run inference **outside the request thread** (a task queue such as Celery or a separate worker process) for anything
  beyond a demo. Calls into one model object are serialised by an internal lock.
* The latency numbers in the project reports come from single-process export benchmarks measured at different times. They do **not**
  tell you how many requests per second a web server will sustain; no concurrency or load test was done.

## 14. Memory and start-up (earlier export measurements, separate sessions, not a controlled comparison)
Model A ≈ 11 MiB extra RAM after load; Model C peak ≈ 724 MiB; Model B ≈ 1.26 GB extra RAM and about 6 s load in the export
benchmark. Plan for the largest.

## 15. Probabilities and labels are advisory
Output is a research prototype's estimate. Internal test scores come from one corpus; on other data the same models over-flag
heavily (external false-positive rates of 54–68% on the Banglish sets). Show results to a **human moderator**, never as an automatic
removal, ban or accusation, and tell users that an automated tool was involved.

## Licence reminder
Model B (BanglaBERT-derived weights) is **non-commercial, academic use only (CC BY-NC-SA 4.0)**. See `LICENSE_NOTICES.md`.

## If something fails
| Symptom | Cause / fix |
|---|---|
| `ModelLoadError … toxiscan package … not the one shipped` | another `toxiscan` is on `sys.path`; put `toxiscan_inference/src` **first** |
| `ModelLoadError` mentioning a checksum | a model file was changed or incompletely copied; recopy the folder |
| `ModuleNotFoundError: torch` while loading B | install the Model B block of `requirements-inference.txt`, or load only A and C |
| `UntrustedArtifactError` in the log | the bundle folder was moved; keep the `artifacts/...` layout |
