# 02 — Research history (concise, chronological)

Legend: **[done]** completed and used · **[rejected]** tried, not selected · **[exploratory]** informative only, no claim rests on it ·
**[deferred]** postponed · **[skipped]** deliberately not done.
Most historical candidates are **not released**. Only A = B4cal, B = R9c and C = C3aug are in `toxiscan_inference/`.

1. **Dataset and EDA [done].** ToxiScan corpus (Mendeley Data, DOI 10.17632/23dp3t88vk.1, CC BY 4.0): two workbooks
   (Banglish and Bangla), 10,234 rows each, with identical labels row by row. The Bangla column is a **transliteration** of the Banglish
   comment, so it is not independently written native Bangla.
2. **Cleaning and leakage controls [done].** A stable `pair_id` was assigned before any removal. Duplicates were detected using derived keys.
   10,234 → **10,158 retained** (76 excluded). Retained class balance: 5,075 toxic and 5,083 non-toxic.
3. **One shared split for all models [done].** Train 7,092 · validation 1,532 · test **1,534 pairs**, frozen and used by every model.
4. **Model A, Banglish [done].**
   * Phase 1 baselines: TF-IDF with linear models.
   * Phase 2 neural comparisons **[rejected for A]**.
   * Phase 3 spelling-robustness study.
   * Selection of **B4cal** (word + char TF-IDF, linear SVM, Platt calibration), followed by export and a single test run.
5. **Model B, Bangla [done].**
   * Classical and transformer candidates.
   * Selection of **R9c** (BanglaBERT fine-tune, recalibrated with temperature scaling).
   * Fallback bundles exist in the archive **[rejected / not released]**.
6. **Model C, unified [done].**
   * Union TF-IDF models trained on both scripts, plus synthetic spelling variants.
   * Selection of **C3aug**.
   * Alternatives C4 (SVM) and R9 (XLM-R) **[rejected]**. R9 failed the frozen development eligibility rule even though some of its test numbers were higher.
7. **Calibration and thresholds [done].**
   * Calibration and thresholds were fixed on development data only, then frozen: A 0.5/0.25, B 0.8/0.4, C 0.5/0.3 (binary/category).
   * Test data was never used for selection.
8. **Spelling robustness [done, synthetic].**
   * Synthetic perturbations (SYN) and typing noise (TYP) at severities S1–S3.
   * Conservative normalisers were tested; they gave little or no recovery.
   * None of this was validated by a linguist.
9. **Export [done].** Each model was exported as a checksum-pinned bundle with a frozen runtime (refuses modified bundles).
10. **Coordinated final evaluation [done, once].**
    * Run `COORD-20261213-03`: one held-out evaluation of all systems under a sealed protocol.
    * Exactly one start and one completion are recorded in a hash-chained ledger. It must **never be re-run**.
11. **External evaluation [exploratory].**
    * Datasets: TB-OLID and Mendeley 58sff5bdxd (Banglish), and BOC (Bangla).
    * Label definitions differ from ToxiScan's, and over-flagging is heavy.
    * One further dataset was **[skipped]** because of development overlap.
12. **Fresh-data annotation study [done as annotation analysis].**
    * New comments were collected and labelled with AI assistance and teammate review.
    * Class support was insufficient for a valid evaluation.
13. **Fresh-data model evaluation [skipped: owner decision].** No model scored any fresh comment. No such results exist.
14. **Human linguistic spelling review [deferred].**
15. **Documentation and portable inference handover [done]:** `docs/`, `toxiscan_inference/`.
16. **GitHub release preparation [prepared and committed locally; publication and remote verification were pending when written; see `PROGRESS.md`].**

For full detail, see `docs/RESEARCH_REPORT.md` and `docs/RESEARCH_EVIDENCE_INDEX.md`.
