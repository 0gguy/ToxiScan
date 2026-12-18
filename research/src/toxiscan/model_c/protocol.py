"""Frozen Model C development protocol (machine-readable). ``stage_protocol`` writes dev_protocol.json, checks that
DEV_PROTOCOL.md exists, and appends both SHA-256 hashes to logs/protocol_freeze.jsonl BEFORE any model is fitted.
"""
from __future__ import annotations

PROTOCOL = {
    "version": "mc1-protocol-1.0",
    "research_questions": {f"RQ{i}": q for i, q in enumerate([
        "Does combined training improve Banglish classification compared with Banglish-only training?",
        "Does combined training improve Bangla classification compared with Bangla-only training?",
        "Does positive or negative cross-script transfer occur?",
        "Which classical or neural architecture is most suitable for a unified classifier?",
        "Does combined training improve prediction consistency between paired representations?",
        "Is improvement attributable to cross-script exposure, increased example exposure, or both?",
        "Do calibration and thresholds behave similarly across scripts?",
        "How well does the unified classifier handle constructed mixed-script inputs?",
        "Do source-block sensitivity and category-label ambiguity remain significant challenges?",
        "What are the trade-offs between unified and specialist models?"], start=1)},
    "roles": {
        "classical": "5-fold group-aware CV over all 7,092 training pairs (Model A folds; both instances of a pair and all "
                     "leakage-group members in one fold). Vectorisers fitted inside fitting folds only. OOF scores -> "
                     "Platt calibration + thresholds (cross-fitted over the 5 folds). Final models refit on all training instances.",
        "neural": "FIT (5,653 pairs / 11,306 instances) gradient updates; DEV_SEL (722 / 1,444) epoch selection; "
                  "DEV_CAL (717 / 1,434) temperature scaling + thresholds on CPU-fp32 logits (4 group-disjoint quarters).",
        "validation": "official validation (1,532 pairs / 3,064 instances): ONE controlled comparison of frozen finalists, "
                      "new append-only ledger; development evidence, not a fresh benchmark (already used by Models A/B).",
        "test": "never read; no Model C test text, predictions, perturbations or metrics.",
    },
    "preprocessing": {
        "P0": "whitespace collapse + strip only",
        "P1": "Unicode NFC; remove only invisible format characters (ZWSP, BOM, soft hyphen, bidi marks, word joiner); "
              "controls/space separators -> space; ZWJ/ZWNJ, vowel signs, hasanta, nukta, digits, punctuation, emoji "
              "and Latin case preserved (Model B P1 function, read-only reuse)",
        "P2": "P1 + NFKC + quote unification - ONLY for BanglaBERT (model-specific, Model B convention)",
        "emoji": {"E0": "keep", "E2": "whole-sequence English CLDR names (classical only)"},
        "latin_case": "classical vectorisers lowercase internally; neural tokenisers receive cased text (XLM-R is cased)",
        "screen": "classical C2b and C3 at fixed (C=4, class_weight=balanced) under P0E0, P1E0, P1E2; select by mean OOF "
                  "balanced-script ML macro-F1 over the two families; within 0.005 -> simpler (P0E0 < P1E0 < P1E2)",
        "neural_prep": "XLM-R and CharCNN: P1E0; BanglaBERT: P2E0",
    },
    "classical": {
        "families": {"C0": "dummy (most_frequent, stratified)", "C1": "modelC_word_lr (word 1-2, Bangla+Latin token pattern)",
                     "C2a": "modelC_charwb_lr (char_wb 2-5)", "C2b": "modelC_char_lr (char 2-5)",
                     "C3": "modelC_union_lr (word 1-2 + char_wb 2-5)", "C4": "modelC_union_svm (word 1-2 + char_wb 2-5, LinearSVC)"},
        "grid": {"lr": "C in {1,4,16} x class_weight in {None, balanced}", "svm": "C in {0.1,0.3,1} x class_weight in {None, balanced}"},
        "selection": "per family and task: max OOF balanced-script macro-F1 at the default decision (p=0.5 / margin 0); ties -> smaller C",
        "strongest_recipe": "family with the highest OOF balanced-script ML macro-F1 (after its own grid selection)",
        "finalists": "best LR family and modelC_union_svm (Platt + thresholds), plus Banglish-only and Bangla-only controls of the strongest recipe",
    },
    "transfer_classical": {
        "conditions": {"T1": "Banglish instances of the fitting pairs", "T2": "Bangla instances of the fitting pairs",
                       "T3": "both instances of every fitting pair (combined)",
                       "T4": "one instance per fitting pair, script-balanced: within each CV fold, pairs ordered by "
                             "sha256(pair_id) and assigned alternately Banglish/Bangla (instance and pair count = T1/T2)",
                       "T1dup/T2dup": "exposure control: every specialist row duplicated (same instance count as T3). "
                                      "Limitation: duplication changes TF-IDF min_df/idf and is equivalent to weaker L2 "
                                      "regularisation for LR, so it is not a pure exposure control"},
        "hyperparameters": "primary: the strongest recipe's selected (C, class_weight) for every condition (matched); "
                           "sensitivity: each condition re-tuned over the same family grid",
        "evaluation": "OOF on BOTH scripts of the held-out fold; per-script macro-F1 (default decision) and threshold-free macro AP",
        "calibration": "each model is calibrated on the instances of the script(s) it was trained on (specialist: own script)",
    },
    "neural": {
        "max_runs": 8,
        "common": "two heads (1 binary + 9 independent category logits); loss = BCEWithLogits(binary) + mean BCEWithLogits(categories) "
                  "on LOGITS; AdamW, linear warm-up/decay, grad clip 1.0, dynamic padding, CUDA mandatory with device asserts; "
                  "FIT curve on a fixed 2,000-instance FIT subsample; DEV_SEL every epoch",
        "epoch_selection": "max DEV_SEL balanced-script ML macro-F1 at the best single global threshold (grid 0.10-0.90); "
                           "ties -> lower DEV_SEL loss; early stopping with patience; best weights restored",
        "step_matching": "an epoch is ALWAYS 11,306 sampled instances (707 updates at batch 16): combined runs = 1 pass over FIT; "
                         "specialist and instance-matched runs = 2 passes over their 5,653 instances (repeated sampling). "
                         "All XLM-R runs therefore share the same LR schedule, update count per epoch and evaluation points.",
        "max_len_rule": "smallest L in {128,160,192} with <=1% truncation in BOTH scripts on FIT (tokenizer + model prep); else 192",
        "charcnn_len_rule": "p99 of FIT code-point length over both scripts rounded up to a multiple of 50, clipped to [300, 600]",
        "runs": {
            "R1": "CharCNN combined, P1E0, pos_weight sqrt, lr 2e-3, batch 64, <=40 epochs, patience 6, seed 42",
            "R2": "XLM-R base combined, P1E0, pos_weight none, lr 2e-5, batch 16, warm-up 6%, <=10 epochs, patience 3, bf16 autocast, seed 42",
            "R3": "BanglaBERT combined (P2E0, R2 recipe) ONLY IF Banglish UNK-token rate <= 0.5% AND Banglish tokens/word <= 1.25 x XLM-R's; else skipped",
            "R4": "XLM-R Banglish-only control (R2 recipe; 2 passes per epoch)",
            "R5": "XLM-R Bangla-only control (R2 recipe; 2 passes per epoch)",
            "R6": "XLM-R instance-matched combined T4 (one instance per FIT pair, script-balanced as T4; 2 passes per epoch)",
            "R7": "IF R2 DEV_SEL pair-level binary disagreement (raw p>=0.5) > 5% of pairs OR mean |dp_binary| > 0.05: "
                  "paired-consistency objective (pair batches of 8 pairs = 16 instances; loss + 0.5 * mean squared difference of "
                  "sigmoid probabilities of the 10 outputs between counterparts; FIT pairs only; alignment-suspect pairs excluded from "
                  "the consistency term only); ELSE XLM-R combined with pos_weight sqrt (class-weighting comparison)",
            "R8": "seed 17 repeat of the principal unified transformer (R2 unless R3 or R7 beats it on DEV_SEL by >= 0.010); stability only, "
                  "never selected retrospectively",
        },
        "skip_rule": "a run that is not scientifically useful is skipped, not replaced by an unplanned run",
    },
    "precision_calibration": {
        "deployment_precision": "CPU float32",
        "comparison": "CPU fp32 vs GPU fp32 vs GPU bf16 on DEV_CAL (probability differences and decision disagreement)",
        "neural": "temperature scaling (one T binary, one shared T categories) on CPU-fp32 DEV_CAL logits",
        "classical": "Platt per output on OOF scores (LR log-odds / SVM margins)",
        "thresholds": "binary: macro-F1-optimal on grid 0.10-0.90 (ties -> closest to 0.5); categories: default/global/per-label "
                      "(shrunk, K=50) chosen by group-disjoint cross-fitting, ties within 0.003 -> simpler (Model A procedure)",
        "K0": "one shared policy for both scripts (default)",
        "K1": "script-specific calibration + thresholds (diagnostic). Adopted only if cross-fitted balanced-script ML macro-F1 "
              "improves by >= 0.010 AND neither script drops by > 0.005; otherwise K0",
        "script_detection": "Bengali-letter share among Bengali+Latin letters >= 0.5 -> bangla, else banglish; no letters -> unsupported",
    },
    "metrics": {
        "primary": "balanced_script_ml_f1 = (ML macro-F1 Banglish + ML macro-F1 Bangla) / 2 (calibrated, frozen thresholds)",
        "secondary": ["per-script scores", "pooled combined macro-F1 (computed on all instances; NOT equal to the mean)",
                      "worst-script ML macro-F1", "absolute script gap", "binary metrics", "calibration (Brier, log loss, ECE)",
                      "cross-script consistency"],
        "practical_margins": {"small": 0.005, "meaningful": 0.010},
        "units": "statistics resample source PAIRS by leakage group (both instances together); instance counts are never treated as independent comments",
    },
    "statistics": {
        "bootstrap": "2,000 paired cluster resamples of leakage groups (both scripts kept together); 95% percentile CIs; "
                     "source-row-block (source_row // 500) sensitivity CIs",
        "primary_family_holm": {
            "P1": "classical unified (strongest recipe, T3) vs its Banglish-only control - Banglish ML macro-F1",
            "P2": "classical unified vs its Bangla-only control - Bangla ML macro-F1",
            "P3": "XLM-R unified R2 vs R4 Banglish-only - Banglish ML macro-F1",
            "P4": "XLM-R unified R2 vs R5 Bangla-only - Bangla ML macro-F1",
            "P5": "principal unified transformer vs best unified classical finalist - balanced-script ML macro-F1",
            "P6": "R2 (both representations) vs R6 (instance-matched one representation) - balanced-script ML macro-F1",
        },
        "interpretation": "non-significant differences do not establish equivalence; transfer claims need the matched comparison",
    },
    "selection": {
        "simplicity_order": ["classical LR", "classical SVM", "CharCNN", "XLM-R", "BanglaBERT (non-commercial licence)"],
        "rule": "Prompt 2 shortlist = models within 0.010 of the best validation balanced-script ML macro-F1 AND within 0.010 of the best "
                "worst-script ML macro-F1, plus the best permissively licensed neural model and the best classical model; among "
                "practically comparable models (<= 0.005) the simpler is preferred. Final selection is Prompt 2's task.",
    },
    "mixed_script": {
        "n_items": "about 100 (80-120), DEV_SEL + DEV_CAL pairs only, stratified toxic / non-toxic",
        "rules": {"M1": "Bangla base, about 30% of word positions replaced by the aligned Banglish word (pairs with equal word counts)",
                  "M2": "Banglish base, about 30% of word positions replaced by the aligned Bangla word",
                  "M3": "first half of the words Bangla, second half Banglish",
                  "M4": "M1 + the comment's own emojis (or none) - emoji-rich condition uses the pair's emojis only",
                  "M5": "Bangla base with one neutral English filler word inserted (bro / please / really / actually)"},
        "labels": "source labels assumed preserved; human review pending; NOT a benchmark; never used for training",
    },
    "source_shift": "strongest classical recipe: block-held-out (Model A row regions R1-R4, groups purged, both instances together) vs group-random CV",
    "input_policy": {"empty": "status empty, no decision", "non_string": "status invalid_type", "too_long": "> 2,000 characters refused",
                     "no_letters": "emoji/digit/punctuation-only: probabilities withheld, human review",
                     "other_script": "majority of letters outside Bengali/Latin: unsupported_script, no decision",
                     "possible_english_only": "decision returned with warning + human review recommended",
                     "long_neural_input": "no silent truncation: overlapping windows (stride max_len/2), max logit per output, flagged warning"},
    "seeds": {"primary": 42, "stability": 17},
}
