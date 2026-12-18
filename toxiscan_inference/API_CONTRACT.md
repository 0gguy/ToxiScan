# API contract — `toxiscan_handover.ToxiScanService`

Adapter version: `toxiscan-handover-adapter-1.0`. The adapter only **reshapes** the frozen runtimes' output. It never recomputes a
decision, never changes a threshold, never calibrates again, never fills a field the runtime does not provide (those are `null`),
never hides a runtime warning, never promotes the spelling-normalised path, and never turns an unscored input into "non-toxic".

## Methods

| Call | Returns |
|---|---|
| `ToxiScanService(models=("A","B","C"), lazy=False)` | loads the chosen models once (raises `ModelLoadError` if a bundle is missing/untrusted) |
| `svc.predict(text, model_id, include_native=False)` | one result `dict` |
| `svc.predict_batch(texts, model_id, include_native=False)` | list of result dicts, same order as `texts` |
| `svc.model_info(model_id)` | candidate, model version, manifest hash, labels |
| `svc.loaded_models()` | e.g. `["A","C"]` |

* `model_id` is mandatory and must be `"A"`, `"B"` or `"C"` (anything else raises `ValueError` — a programming error).
* An inference-time failure never raises: it returns `status: "error"`, `scored: false`, details only in the server log.
* A per-model lock serialises calls into the same model object (concurrent behaviour was **not** benchmarked).

## Result object

```jsonc
{
  "adapter_version": "toxiscan-handover-adapter-1.0",
  "model_id": "C",                       // as requested
  "selected_candidate": "C3aug",         // B4cal | R9c | C3aug
  "category_order": ["Vulgar-based","Religious-Hostility","Troll-based","Insult-based","Loathe-based",
                     "Threat-based","Race-based","Sexual-based","Political-Chaos"],
  "status": "ok",                        // runtime status, see table below; "error" = adapter-level failure
  "scored": true,                        // false => binary and categories are null; NEVER read that as "non-toxic"
  "input_script": {"detected": "banglish", "bengali_letter_share": 0.0, "available": true},   // Model C only; detected = banglish | bangla | mixed | other | none; else {"detected": null, "available": false}
  "binary":     {"is_toxic": true, "probability": 0.0, "threshold": 0.5},                      // numbers shown are placeholders
  "categories": {"Vulgar-based": {"probability": 0.0, "decision": false, "threshold": 0.3}, ...nine entries in category_order...},
  "warnings": {
    "model": ["..."],                    // copied verbatim from the runtime (may be empty)
    "application_advisory": ["advisory_only: ..."]     // adapter-level policy text, NOT produced by the model
  },
  "human_review": {"recommended": true, "reasons": ["..."], "origin": "model_runtime"},  // "adapter" only for status "error"
  "normalisation_advisory": {            // INFORMATIONAL second path; null if the runtime supplied none
    "informational_only": true, "normalised_text": "...", "n_changes": 0, "decision_change_flag": false,
    "binary": {"is_toxic": false, "probability": 0.0},
    "category_decisions": {"Vulgar-based": false, "...": false}
  },
  "extras": {"binary_category_disagreement": false, "decision_confidence": null},   // decision_confidence: Model C only
  "versions": { ...runtime version block, including manifest_sha256... },
  "error": null                          // {"type": "InferenceError", "message": "..."} when status == "error"
}
```

**Decisions are booleans** (the runtimes use `0/1` for A and B and booleans for C; the adapter normalises the type only).
**Probabilities are the runtimes' calibrated values, unchanged.** Category probabilities are nine separate per-category probabilities
(one sigmoid output per non-mutually-exclusive category) — they are not a softmax and are not required to sum to 1. The binary prediction comes from its own learned output; it is **not** calculated from the predicted categories. `binary.is_toxic` and the category decisions can disagree
(`extras.binary_category_disagreement`); the runtime then recommends human review.

## `status` values (from the runtimes, unchanged)

| status | Meaning | `scored` | Models |
|---|---|---|---|
| `ok` | scored | true | A, B, C |
| `ok_with_warnings` | scored, see `warnings.model` (e.g. mixed script) | true | C |
| `empty` | empty / whitespace | false | A, B, C |
| `invalid_type` | not a `str` | false | A, B, C |
| `too_long` | > 2,000 characters; **not truncated, not scored** | false | A, B, C |
| `unsupported_script` | B: no Bengali letters (Banglish → use A or C). C: mostly letters outside Bengali/Latin | false | B, C |
| `unsupported_no_letters` | no Bengali or Latin letters (e.g. emoji only) | false | C |
| `error` | adapter caught an exception | false | adapter |

**Known runtime behaviour to handle in the application (not changed):**
* **Model A** has *no* refusal for other scripts: Bangla-script, Japanese or emoji-only text is **scored** with a warning
  (e.g. "contains Bangla script … Model A was trained on romanised Banglish"). Pre-filter in the application, or read
  `warnings.model` and treat such results as unreliable.
* **Model B** scores inputs longer than 128 tokens in overlapping windows (max-pooled) and adds a `chunked_input` warning;
  the windowed scoring differs from how it was benchmarked.
* **Model C** scores English-only and mixed-script text but flags it; mixed-script behaviour has only a constructed diagnostic behind it.

## Mapping: native runtime output → adapter field

| Adapter field | Model A (`ToxiScanA.predict`) | Model B (`ToxiScanB.predict`) | Model C (`ToxiScanC.predict`) |
|---|---|---|---|
| `status` | `input_status` | `input_status` (== `status`) | `input_status` |
| `scored` | `raw is not None` | `raw is not None` | `binary is not None` |
| `binary.is_toxic` | `bool(raw.is_toxic)` | `bool(raw.is_toxic)` | `bool(binary.decision)` |
| `binary.probability` | `raw.probability_toxic` | `raw.probability_toxic` | `binary.probability` |
| `binary.threshold` | `thresholds.binary` (service attribute) | `thresholds.binary` (service attribute) | `binary.threshold` |
| `categories[l].probability` | `raw.category_probabilities[l]` | `raw.category_probabilities[l]` | `categories[l].probability` |
| `categories[l].decision` | `bool(raw.category_decisions[l])` | `bool(raw.category_decisions[l])` | `bool(categories[l].decision)` |
| `categories[l].threshold` | `thresholds.categories[l]` | `thresholds.categories[l]` | `categories[l].threshold` |
| `input_script` | unavailable (`null`) | unavailable (`null`) | `detected_script` |
| `warnings.model` | `warnings` | `warnings` | `input_warnings` |
| `human_review.recommended / reasons` | `human_review.recommended / reasons` | same | `human_review_recommended` / `human_review_reasons` |
| `normalisation_advisory.binary` | `normalised_path.is_toxic / probability_toxic` | same | `normalised_path.binary_decision / binary_probability` |
| `normalisation_advisory.category_decisions` | `normalised_path.category_decisions` | same | `normalised_path.category_decisions` |
| `normalisation_advisory.decision_change_flag` | `decision_change_flag` | `decision_change_flag` | `decision_change_flag` |
| `extras.binary_category_disagreement` | `disagreement_flag` | `disagreement_flag` | `binary_category_disagreement` |
| `extras.decision_confidence` | — (null) | — (null) | `decision_confidence` |
| `versions` | `versions` | `versions` | `versions` |

Native fields **not** forwarded unless `include_native=True` (then under `"native"`): `original_text` (A and B echo the input; C does
not), `applied_changes` detail, `delta_due_to_normalisation`, `policy`, `thresholds`, `raw` duplicates. The smoke test asserts that
the adapter's probabilities and decisions are **exactly equal** to the native ones.

## Thresholds in force (frozen; informational)

| Model | Binary | Category (all nine, global policy) | Calibration |
|---|---|---|---|
| A (B4cal) | 0.5 | 0.25 | Platt scaling per output |
| B (R9c) | 0.8 | 0.4 | temperature scaling (T = 1.9957 binary, 1.2577 category) |
| C (C3aug) | 0.5 | 0.3 | Platt scaling per output |

(From each bundle's `model/thresholds.json` and `model/calibration.json`. Do not edit them: the runtime refuses a bundle whose
files differ from the checksums in `manifest.json`.)
