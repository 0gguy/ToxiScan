# 07 — Limitations and safety

**ToxiScan is an academic research prototype.** It is **not production-ready** and has no safety guarantee. Every output is advisory,
and a human moderator decides every action.

## Data and evidence
* **Transliterated Bangla corpus.** The Bangla column is a transliteration of the Banglish comments. It is not independently written native Bangla.
* **Limited natural mixed-script evidence.** Only constructed diagnostics exist; there is no mixed-script benchmark.
* **Synthetic spelling perturbations.** These are rule-based generators. They were not validated by a linguist and may not match real user spelling.
* **Human linguistic validation was deferred.** The 279-item review inventory exists but was not reviewed.
* **Fresh-data evaluation was not executed** (owner decision). Real-world generalisation is **unvalidated**.
* **AI-assisted annotation.** The fresh-data labels were AI-drafted and reviewed by a teammate. They are not independent ground truth.
* **Single annotation per comment** and noisy category labels in the source corpus. Provenance and consent for the source comments are undocumented.

## Performance limits
* **External false-positive rates are high.**
  * C3aug FPR is 0.60 on TB-OLID and 0.54 on Mendeley (Banglish), and 0.32 on BOC.
  * R9c FPR is 0.26 on BOC.
  * Expect over-flagging on new sources (**distribution shift**). Source-block diagnostics show large drops.
* **Rare and hard categories:** Troll-based and Loathe-based are weak (F1 below 0.6) for every model.
* **Binary/category disagreement is possible.** Binary and categories are separately learned outputs, so the binary can say toxic with no
  category above threshold, or the reverse. The runtime then recommends review.
* **Probability interpretation.** These are calibrated estimates on in-distribution data. They are not certainties and are not "accuracy".

## Model-specific behaviour
* **Model A** scores Bangla-script and other-script text with only a warning. The application must filter such input or flag the result as unreliable.
* **Model B** only accepts Bengali script; Banglish is refused (`unsupported_script`). Inputs over 128 tokens are windowed (`chunked_input`
  warning), which differs from the benchmark.
* **Model C** scores mixed-script and English-only text with a warning. Mixed-script behaviour rests on constructed items only.

## Runtime
* **Input length limit: 2,000 characters.** Over-length input returns `too_long` and is not scored. Reject or route to human review; never truncate.
* **Concurrency.** Calls into one model are serialised by a lock, and throughput under load was not benchmarked.
  * Model B needs about 1.3 GB extra RAM and several seconds to load.
  * Load the models once per process. Avoid many worker processes that each load Model B.

## Licensing and privacy
* **Model B** weights are **CC BY-NC-SA 4.0**: non-commercial, with attribution and ShareAlike. Commercial use is not authorised.
* No project licence has been chosen. Commercial deployment of any model is not cleared.
* **Privacy.** Do not log, store or display raw user comments without an approved decision. No research dataset is included in this repository.
