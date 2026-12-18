"""Frozen Model C Prompt 2 development protocol (written + hashed BEFORE any new experiment)."""
from __future__ import annotations

from . import cfg as C
from . import declog as L
from .io import save_json, sha

PROTOCOL = {
    "version": "mc2-protocol-1.0",
    "scope": "Model C Prompt 2 only; no held-out test access; no Model B/C test predictions; Django not started",
    "research_questions": {
        "RQ1": "How does Banglish spelling variation affect a unified classifier?",
        "RQ2": "How does Bangla spelling variation affect it?",
        "RQ3": "Which variation families and severities are most damaging?",
        "RQ4": "Does combined training improve robustness relative to specialists (where cohorts/rules match)?",
        "RQ5": "Does spelling noise increase cross-script disagreement?",
        "RQ6": "Can script-aware normalisation recover lost performance?",
        "RQ7": "Does augmentation improve robustness without material clean-text cost?",
        "RQ8": "Does extended XLM-R training improve the unified classifier?",
        "RQ9": "How reliably does Model C handle constructed mixed-script inputs (out-of-fitting-sample)?",
        "RQ10": "How well does it transfer to independent external datasets?",
        "RQ11": "Does source-region shift remain a major limitation?",
        "RQ12": "What are the trade-offs between unified and specialist systems?"},
    "hypotheses": {
        "H8": "R9 (16-epoch cap, patience 4) beats R2 on DEV_SEL balanced ML F1 by >= 0.005 (R2 was still improving at its cap)",
        "H1_H2": "SYN/TYP S2 noise lowers ML macro-F1 of every candidate on both scripts; Banglish degradation > Bangla",
        "H5": "noise lowers cross-script binary agreement relative to the same pairs' clean baseline",
        "H6": "Banglish N1 recovers part of the SYN/NAT loss; Bangla N1 recovers ~nothing (Model B dictionary has 2 mappings)",
        "H7": "dual-script SYN/TYP augmentation of C3 reduces generator-matched degradation at <= 0.005 clean cost"},
    "data_roles": {
        "FIT": "folds 0-3 (5,653 pairs / 11,306 instances): neural fitting; FIT-only classical DIAGNOSTIC references; FIT dictionaries",
        "DEV_SEL": "fold-4 part (722 pairs / 1,444 instances): configuration selection, triggers, augmentation/normalisation decisions",
        "DEV_CAL": "fold-4 part (717 pairs / 1,434 instances): calibration and thresholds (CPU fp32 for neural)",
        "OOF": "5 pair/group-aware folds over all training pairs: calibration of full-training classical candidates; "
               "fold-specific dictionaries and augmentation inside each fold",
        "VALIDATION": "official validation (1,532 pairs / 3,064 instances): ONE new frozen comparison batch under a new "
                      "append-only ledger (logs/validation_ledger_prompt2.jsonl); reused development data, never independent",
        "TEST": "never read; manifest-derived counts only"},
    "candidates": {
        "C3": "modelC_union_lr (Prompt 1 frozen bundle, unchanged)",
        "C4": "modelC_union_svm (Prompt 1 frozen bundle, unchanged)",
        "R2": "mc_xlmr_T3_s42 (Prompt 1 frozen bundle, unchanged)",
        "R9": "extended unified XLM-R (new, conditional candidate: replaces R2 as the neural candidate only under rule R9_adopt)",
        "C3aug": "C3 recipe + dual-script augmentation (new, only if experiment F is triggered AND adopted)",
        "C3norm": "C3 recipe trained/inferred on N1-normalised text (new, only if experiment E is triggered AND adopted)",
        "references": "R1, R4-R8 and classical specialist controls preserved; R8 and R10 are NON-selectable stability references; "
                      "no BanglaBERT weights in Model C; no architecture search"},
    "neural": {
        "max_additional_full_runs": 2,
        "R9": {"recipe": "R2 recipe (XLM-R base pinned revision, T3, P1E0, max_len 128, lr 2e-5, wd 0.01, warmup 6%, batch 16, "
                         "bf16 autocast, BCE joint loss, no pos_weight, seed 42) with max_epochs 16 and patience 4",
               "init": "original pretrained checkpoint (NOT resumed from R2); linear schedule spans 16 epochs, so the LR at any "
                       "given epoch differs from R2's 10-epoch schedule - schedule-length comparison, disclosed",
               "selection": "DEV_SEL balanced-script ML macro-F1 at best single global threshold (Prompt 1 criterion); ties -> lower loss",
               "record": ["per-script learning curves", "balanced + worst-script", "selected epoch", "updates", "tokens",
                          "training loss", "peak GPU memory", "runtime"]},
        "R10_trigger": "run R10 (= R9 recipe, seed 17) ONLY IF R9 DEV_SEL balanced >= R2 DEV_SEL balanced (0.6875) + 0.005 AND "
                       "R9 worst-script DEV_SEL (per-script best-global value) >= R2 worst-script - 0.005. R10 is a stability "
                       "experiment, never a candidate; the better seed is never chosen retrospectively.",
        "R9_adopt": "R9 replaces R2 as the neural candidate iff the R10 trigger condition holds (decided on DEV_SEL before validation)",
        "forbidden": ["consistency-loss search", "architecture search", "BanglaBERT", "MuRIL", "CharCNN", "specialist transformer retraining"],
        "devices": "CUDA training with per-epoch parameter/tensor device assertions; no CPU fallback"},
    "calibration": {
        "reference": "CPU float32 DEV_CAL logits; temperature scaling + thresholds cross-fitted over 4 group-disjoint DEV_CAL quarters "
                     "(both representations of a pair in the same quarter); K0 shared policy; K1 diagnostic only under the Prompt 1 "
                     "rule (balanced gain >= 0.010 and no script drop > 0.005)",
        "precision": "CPU fp32 vs GPU fp32 vs GPU bf16 compared on DEV_CAL; GPU fp32 may accelerate validation/external scoring only "
                     "if max |dp| <= 1e-3 and binary decision changes <= 0.5% on DEV_CAL",
        "existing": "C3/C4/R2 calibrations preserved unchanged",
        "report": ["binary + category ECE", "Brier", "log loss", "raw vs calibrated", "script-specific reliability", "precision flips"]},
    "perturbations": {
        "banglish": {"generator": "Model A phase3.perturb (p3-perturb-1.0), reused read-only",
                     "validation_set": "artifacts/phase3/perturbations/validation_perturbations.csv (Model A frozen file, reused verbatim "
                                       "so variant IDs/rules/seeds match Model A)",
                     "dev_sel_set": "generated with the same generator and seeds; NAT clusters from Model A's FIT-only dictionary "
                                    "dict_fold4.json (5,653 FIT pairs)",
                     "groups": {"NAT": "natural (training-derived)", "SYN": "rule-based romanisation", "TYP": "typing noise"}},
        "bangla": {"generator": "Model B phase2.pert_bn (mb2-perturb-1.0), reused read-only",
                   "validation_set": "artifacts/model_b/phase2/perturbations/validation_perturbations.csv (Model B frozen file, verbatim)",
                   "dev_sel_set": "artifacts/model_b/phase2/perturbations/dev_sel_perturbations.csv (+ U/FMT variants), FIT dictionary",
                   "groups": {"U": "canonical Unicode equivalence (NOT misspelling)", "FMT": "non-equivalent formatting/joiner diagnostic",
                              "NAT": "natural (only 2 accepted dictionary clusters -> sparse; reported, not forced)",
                              "SYN": "Bangla spelling alternatives", "TYP": "Bangla typing noise"}},
        "severity": {"S1": "1 edited eligible token", "S2": "2 edited tokens", "S3": "max(3, ceil(0.35*eligible)) capped at 8"},
        "cohort_rule": "a (condition, script) cohort = pairs whose variant status != 'unchanged'; degradation always vs the SAME pairs' "
                       "original text; partial edits kept and counted; unchanged never counted as perturbed",
        "cross_script": "paired noise consistency on the INTERSECTION of pairs eligible in both scripts for the same condition",
        "balanced_robustness_metric": "R_bal = mean over {banglish, bangla} x {SYN-S2, TYP-S2} of perturbed ML macro-F1 on each "
                                      "eligible cohort; D_bal = mean of (clean - perturbed) on the same cohorts",
        "semantic_status": "all generated variants are unverified linguistic assumptions pending human review"},
    "mixed_script_repair": {
        "source": "official VALIDATION pairs (never in any evaluated classifier's fitting data: C3/C4 refit on train only; XLM-R on FIT)",
        "n_target": 110,
        "sampling": "deterministic: pairs not alignment-suspect, equal whitespace-token counts in both scripts, 3-30 tokens; ranked by "
                    "sha256('mc2-mixed|'+pair_id); for each rule M1-M5: 11 toxic + 11 non-toxic, drawn round-robin across "
                    "length terciles (computed on eligible validation pairs); M4 requires emoji; a pair is used once; no model "
                    "prediction or error is consulted",
        "rules": {"M1": "Bangla base, ~30% of positions replaced by aligned Banglish word",
                  "M2": "Banglish base, ~30% positions replaced by aligned Bangla word",
                  "M3": "first half Bangla, second half Banglish (mixed-script loanword/code-switch proxy)",
                  "M4": "emoji-rich: M1 on pairs containing emoji",
                  "M5": "Bangla base + one neutral embedded English word (bro/please/really/actually)"},
        "checks": ["source pair and leakage group absent from training partition", "no exact or NFC/lower/space-normalised duplicate "
                   "of a constructed item in training text (either script)", "identical items across candidates",
                   "pure-script comparison inputs from the same pairs"],
        "secondary": "FIT-only C3 reference re-scored on Prompt 1's DEV-derived items (out-of-fitting-sample for that refit only)",
        "status": "constructed, reused-validation development diagnostic; NOT independent real-world mixed-script evaluation"},
    "normalisation": {
        "N0": "identity", "N1": "script-aware exact high-confidence mappings: Latin tokens via Model A Normaliser N1, Bengali tokens via "
        "Model B SpellDict N1; each touches only its own script's tokens", "N2": "N1 + bounded fuzzy (A: unique skeleton within "
        "Levenshtein 2; B: unique inverse SYN edit) - exploratory, classical candidates only",
        "dictionaries": {"development": "Model A dict_fold4 (FIT) + Model B fit_dictionary (FIT)",
                         "validation_export": "Model A dict_full_train + Model B full_dictionary (training partition only)",
                         "oof": "Model A dict_fold{k}; Model B spelldict.build on training pairs outside fold k"},
        "protected": "negation, identity/religious/political terms, names (via protected lists), English stop/guard words, digits, URLs, "
                     "emoji, punctuation; no label or validation/test text used for mappings",
        "routing": "none - normalisation is preprocessing for the SAME unified classifier; never Model A/B predictions",
        "advisory_rule": "if N1 is not adopted for the primary path, the export reports an advisory N1 second opinion only"},
    "experiments_EF": {
        "reference_model": "FIT-only C3 recipe (C3 vectoriser/classifier/hyper-parameters), Platt+thresholds fitted on DEV_CAL, "
                           "evaluated on DEV_SEL clean and perturbed",
        "E_trigger": "N1 (FIT dictionaries) changes >= 1 token in >= 5% of DEV_SEL clean texts of a script OR inference-time N1 "
                     "recovery >= 0.005 ML F1 on that script's SYN-S2 or NAT-S2 DEV_SEL cohort",
        "E": "fit vectoriser+classifier on consistently N1-normalised FIT text; matching inference normalisation",
        "F_trigger": "reference degradation >= 0.010 ML F1 on DEV_SEL SYN-S2 or TYP-S2 in either script",
        "F": "add at most ONE seeded SYN-or-TYP S1/S2 variant per eligible FIT instance (both scripts; group by hash; seeds salted "
             "'mc2-aug' so they never equal benchmark seeds); variants keep the source pair's fold/labels",
        "F_dup": "matched-exposure control: the same instances duplicated verbatim instead of perturbed (imperfect TF-IDF control: changes "
                 "document frequencies and effective regularisation)",
        "adopt": "a new classical candidate is built iff on DEV_SEL: R_bal gain >= 0.010 vs reference AND clean balanced ML F1 cost <= "
                 "0.005 AND worst-script clean drop <= 0.010; built candidates are refit on all training pairs and Platt-calibrated "
                 "on 5-fold OOF scores with fold-internal dictionaries/augmentation",
        "no_neural": "no neural augmentation or normalisation-aware neural training"},
    "metrics": {"primary_clean": "balanced_ml_f1 = (ML_F1_banglish + ML_F1_bangla)/2",
                "also": ["separate-script", "pooled", "worst-script", "script gap", "binary metrics", "ECE/Brier/log loss",
                         "FPR/FNR", "per-category", "Hamming", "subset accuracy", "cardinality", "toxic-only"],
                "robustness": {"absolute_degradation": "F1_orig - F1_pert", "relative": "abs/F1_orig",
                               "recovery": "F1_norm_pert - F1_pert", "clean_cost": "F1_orig - F1_norm_orig",
                               "recovery_fraction": "recovery/degradation only if degradation > 0; never clipped"},
                "jaccard_empty_policy": "Jaccard of two empty category sets = 1 (agreement); one empty -> 0"},
    "statistics": {"bootstrap": "2,000 resamples of source PAIRS (clusters = leakage groups where available); all variants and both "
                                "representations of a pair move together; seed 42", "sensitivity": "source-block CI",
                   "primary_family_holm": {
                       "Q1": "R9 - R2 validation clean balanced ML F1",
                       "Q2": "C3 vs R2 Banglish SYN-S2 ML degradation (matched cohort)",
                       "Q3": "C3 vs R2 Bangla SYN-S2 ML degradation (matched cohort)",
                       "Q4": "Banglish N1 recovery on SYN-S2 for C3 (N1 perturbed - perturbed)",
                       "Q5": "Bangla N1 recovery on SYN-S2 for C3",
                       "Q6": "C3aug - C3 on R_bal (only if C3aug is built; otherwise the family has 5 members)"},
                   "note": "other comparisons exploratory; non-significance is not equivalence; validation CIs exclude seed variance"},
    "selection": {
        "frozen_before_validation": True,
        "eligibility": {"binary_f1_each_script": "binary macro-F1 within 0.010 of the best eligible candidate on that script",
                        "binary_ece_each_script": "<= 0.03", "cpu_single_median_ms": "<= 50 (complete inference incl. preprocessing)",
                        "licence": "permissive (MIT / Apache / project code)",
                        "worst_script_ml_f1": "within 0.020 of the best candidate's worst-script ML F1"},
        "order": ["eligible set", "leader = max validation clean balanced ML F1",
                  "robustness override: a candidate with R_bal >= leader + 0.010, clean balanced >= leader - 0.010 and worst-script >= "
                  "leader - 0.010 becomes leader", "simplicity: among candidates within 0.005 clean balanced AND 0.005 R_bal of the "
                  "leader choose the simplest (C3 < C4 < C3aug < C3norm < R2/R9)"],
        "fallback": "if nobody is eligible: drop the ECE rule to <= 0.05 (disclosed); if still nobody: highest clean balanced ML F1 with "
                    "every failed constraint listed",
        "roles": ["best clean", "best robustness", "best calibrated", "most efficient", "recommended", "classical alternative",
                  "neural alternative"],
        "non_selectable": ["R8", "R10"], "status": "provisional pending human review and fresh data"},
    "external": {"plan": "after selection is frozen: TB-OLID (Banglish, AGPL-3.0 data, binary offensive) and BOC (Bangla, Mendeley "
                         "9xjx8twk8p; Model B's 344 overlaps removed and re-verified) scored once (external ledger); binary only; "
                         "Mendeley 58sff5bdxd Banglish DEFERRED (shared origin: 277 exact + overlap with internal data); Karim v2 "
                         "DEFERRED (2.2% overlap); no retuning/switching; no synthetic balanced external score"},
    "export": {"runtime": "ToxiScanC().predict(text_or_list); one unified classifier; no Model A/B, routing or translation",
               "long_input": "classical: whole text up to 2,000 chars; XLM-R: > 126 body tokens -> scored with deterministic overlapping "
                             "windows but returned as status 'ok_long_input_unvalidated' with human review REQUIRED and the probability "
                             "marked uncalibrated (only 3 permitted long DEV inputs exist)",
               "input_policy": "invalid type / empty / > 2,000 chars / no letters / other script -> no decision; possible English-only "
                               "-> scored with warning; mixed -> scored with warning"},
    "practical_margins": {"small": 0.005, "meaningful": 0.010, "note": "decision margins, not equivalence margins"},
}


def stage_protocol():
    C.ensure_dirs()
    md, js = C.CONFIGS / "DEV_PROTOCOL.md", C.CONFIGS / "dev_protocol.json"
    if L.read("protocol_freeze.jsonl"):
        raise SystemExit("REFUSED: Prompt 2 protocol already frozen (changes go to deviations.jsonl)")
    assert md.exists(), "DEV_PROTOCOL.md must be written first"
    save_json(PROTOCOL, js)
    n_new_models = len([p for p in C.MODELS.glob("*") if p.is_dir()]) + len([p for p in C.CHECKPOINTS.glob("*") if p.is_dir()])
    return L._append("protocol_freeze.jsonl", {"event": "protocol_frozen", "DEV_PROTOCOL.md": sha(md), "dev_protocol.json": sha(js),
                                               "new_models_or_checkpoints_before_freeze": n_new_models})
