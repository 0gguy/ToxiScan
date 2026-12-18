# Builder for Combined_Phase1.ipynb (Model C, Prompt 1). Usage:
#   .venv\Scripts\python.exe scripts\build_combined_phase1_notebook.py Combined_Phase1.ipynb
#   .venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=toxiscan-venv Combined_Phase1.ipynb
"""Builds Combined_Phase1.ipynb: artifact-backed (no training, no validation re-scoring, no network, no test content)."""
import sys

import nbformat as nbf

out = sys.argv[1] if len(sys.argv) > 1 else "Combined_Phase1.ipynb"
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# ToxiScan — Model C, Prompt 1: one unified classifier for Banglish **and** Bangla

Readable companion to `reports/MODEL_C_PHASE_1_REPORT.md`.

**How this notebook works**
- It only **reads saved results** from `artifacts/model_c/phase1/`.
- Nothing is retrained, and the official validation set is not scored again (its ledger refuses a second run).
- Hugging Face runs in offline mode.
- The held-out **test** partition is never loaded.
- Every prediction is **advisory**: it supports human moderators and never triggers an automatic sanction.
""")
code("""
import json, os, sys
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display
ROOT = Path.cwd()
while not (ROOT / "src" / "toxiscan").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from toxiscan.model_c import cfg as C
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 80)
def csv(p): return pd.read_csv(p, encoding="utf-8-sig")
def js(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def jl(p): return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
def show(n, w=880): display(Image(filename=str(C.FIGURES / n), width=w))
print("artifacts:", C.P1.relative_to(ROOT))
""")

md("""
## 1. Project objectives
ToxiScan studies how spelling variation affects toxic-comment moderation for Bangla-language comments. It uses three models:

| Model | Input | Status |
|---|---|---|
| **A** | Banglish (Bangla in Latin letters) | provisional model `classical_B4cal`; one guarded test run done |
| **B** | Bangla script | provisional model R9c (BanglaBERT); held-out test not used |
| **C** | **either script, one model** | this notebook (Prompt 1 of 2) |

Model C asks whether **one classifier trained on both scripts** can match the two specialists, and whether seeing a comment in both scripts helps.
""")
md("""
## 2. Background from Models A and B
Both earlier models reached validation binary macro-F1 of about 0.95. Their multi-label (nine-category) macro-F1 was about 0.67–0.70.

Both showed a large drop on source-row blocks: training on some row regions and testing on another region cost about 0.18 multi-label F1. That suggests the comments were collected in batches that differ from each other.
""")
md("""
## 3. What Model C is (and is not)
- **One** set of shared parameters, receiving **one text** at a time in any script.
- Outputs one binary toxicity probability and decision, plus **nine independent** category probabilities and decisions. The category probabilities do not sum to 1.
- It does **not** need the paired counterpart, concatenate scripts, translate, or call Model A or B.
- The "specialist system" (Model A on Banglish + Model B on Bangla) appears below only as an **analytical reference**.
""")
code("""
p = js(C.CONFIGS / "dev_protocol.json"); print(p["version"])
print(jl(C.LOGS / "protocol_freeze.jsonl")[0])   # frozen before any model was fitted
""")
md("""
## 4. Dataset provenance
- **Source**: *Code-mixed Chaos* (Mendeley Data, DOI 10.17632/23dp3t88vk.1, CC BY 4.0).
- **Pairing**: the Bangla text is a **transliteration** of the Banglish text, so each pair shares one majority-vote label vector.
- **Integrity**: the local Excel files match the published hashes. The audit below re-checks them.
""")
code("""
a = js(C.AUDIT / "audit_start.json")
print({k: v["matches_project_audit_hash"] for k, v in a["originals"].items()})
print("protected files hashed:", a["n_protected_files"], "| Model B Prompt 2 ok:", a["model_b_prompt2"]["ok"])
""")
md("## 5. Shared split and leakage checks\nThe split is verified, never regenerated. Test records are counted and dropped unread by the streaming loader.")
code("""
print({k: a["split"][k] for k in ("manifest_ok", "fingerprint_ok", "partition_sizes", "n_retained")})
v = js(C.AUDIT / "combined_dataset_verification.json"); pd.Series(v["checks"])
""")
md("""
## 6. Combined-data preparation
Each pair becomes **two text instances**, Banglish and Bangla. They share labels, partition, inner role, CV fold and leakage group.

**Important:** 14,184 training instances are still only **7,092 labelled comments**. Statistics therefore always resample pairs, never instances.
""")
code("""
display(csv(C.EDA / "structure_pairs_vs_instances.csv")); show("f01_pairs_vs_instances.png")
""")
md("## 7. Combined EDA (training partition only)")
code("""
show("f02_label_distribution.png"); show("f03_length_by_script.png"); show("f05_preservation.png")
e = js(C.EDA / "eda_summary.json")
display(csv(C.EDA / "vocabulary_by_script.csv"))
print("duplicates:", e["duplicates"]); print("transliteration:", e["transliteration"])
""")
md("""
**Reading the EDA**
- **Label rates** are identical for pairs and instances, so doubling the data does not change class balance.
- **Vocabularies barely overlap**: only a handful of word types appear in both scripts. A word-level classical model therefore cannot "share" knowledge across scripts. Any transfer has to come from a model that maps both scripts to similar internal representations.
""")
md("## 8. Script-aware preprocessing")
code("""
from toxiscan.model_c import textprep as TP
for t in ["বড় ভাই", "বড\\u09bc ভাই", "র\\u200d্যাব", "Tumi ONEK bhalo 😂", "tumi অনেক ভালো"]:
    print(repr(t), "->", repr(TP.preprocess(t)), TP.script_info(TP.preprocess(t))["script"])
display(csv(C.METRICS / "classical_prep_screen.csv")[["prep", "emoji", "family", "task", "f1_balanced"]])
""")
md("""
- **Unicode handling**: P1 makes canonically equivalent Bangla spellings identical (NFC). It keeps the zero-width joiner, vowel signs, emoji and Latin case.
- **Emoji choice**: the screen picked P1E2 (emoji → English names) for classical models. Neural models keep emojis as they are (E0).
""")
md("## 9. Tokenisation")
code("""
display(csv(C.TOKENIZATION / "tokenizer_summary_by_script.csv")[["tokenizer", "script", "mean_tokens", "p99", "unk_token_rate", "tokens_per_word", "emoji_unk_rate", "truncated_at_128"]].round(4))
print(js(C.TOKENIZATION / "tokenizer_decisions.json")["R3_rule"]); show("f04_tokenizer_fragmentation.png")
""")
md("""
**Reading the tokenizer analysis** *[Verified: artifacts/model_c/phase1/tokenization/]*
- XLM-R covers both scripts with almost no unknown tokens, so it is the principal transformer.
- BanglaBERT maps 0.92% of Banglish tokens to UNK. That is above the frozen 0.5% rule, so R3 was **skipped by rule, not by result**.
- XLM-R maps 16.8% of emoji to UNK, so emoji signal is partly lost for the transformer. Classical models keep it (P1E2 emoji names).
""")
md("## 10. Classical models (5-fold, pair-grouped CV)")
code("""
s = csv(C.METRICS / "classical_cv_summary.csv"); display(s[s.selected][["family", "model_id", "task", "C", "class_weight", "f1_banglish", "f1_bangla", "f1_balanced", "f1_pooled", "n_features"]].round(4))
show("f06_classical_comparison.png")
""")
md("""
**Reading the classical results** *[Verified: configs/classical_selection.json]*
- The word+char union LR (C3) and union SVM (C4) are effectively tied (OOF balanced ML F1 ≈ 0.673). The char-only and word-only families are slightly lower.
- C3 is both the strongest recipe and the best LR, so the protocol uses it for the matched controls.
- The stratified dummy scores 0.114, so every family is far above chance.
""")
md("## 11. Neural models (CUDA training; at most 8 full runs)")
code("""
runs = [e for e in jl(C.LOGS / "neural_runs.jsonl") if e["event"] in ("completed", "failed")]
display(pd.DataFrame(runs)[["run", "name", "event", "best_epoch", "epochs_run", "train_seconds", "peak_gpu_mib", "dev_sel_balanced"]])
show("f07_learning_curves.png")
""")
md("""
**Reading the neural runs** *[Verified: logs/neural_runs.jsonl]*
- Seven of the eight budgeted runs completed; R3 was skipped by rule. All ran on cuda:0 with bf16 autocast.
- R2 (principal XLM-R) and several others selected their **last** epoch (10, the protocol cap) while still improving. This is logged as deviation MC-DEV-2: these results may understate what longer training would reach.
- R7 resolved to the consistency objective because R2's DEV_SEL pair disagreement was above 0.05. R7 was not ≥ 0.010 better than R2, so R8 repeats R2 with seed 17.
""")
md("## 12. Matched cross-script transfer experiments")
code("""
display(csv(C.METRICS / "transfer_classical_matched.csv")[["cond", "task", "f1_banglish", "f1_bangla", "ap_banglish", "ap_bangla", "n_fit_instances_fold_mean"]].round(4))
ex = pd.DataFrame({r: js(C.METRICS / f"run__{n}.json")["exposure"] for r, n in [("R2", "mc_xlmr_T3_s42"), ("R4", "mc_xlmr_T1_s42"), ("R5", "mc_xlmr_T2_s42"), ("R6", "mc_xlmr_T4_s42")] if (C.METRICS / f"run__{n}.json").exists()})
display(ex); show("f08_matched_transfer.png")
""")
md("""
**Reading the transfer experiments** *[Verified: metrics/transfer_classical_matched.csv; validation_metrics_by_script.csv]*
- **Classical models do not transfer across scripts.** A Banglish-only C3 scores about 0.24 ML F1 on Bangla, and a Bangla-only C3 about 0.23 on Banglish. This is expected, because the two vocabularies share almost no words.
- **XLM-R transfers partially.** On validation, R4 (Banglish-only) reaches 0.40 on Bangla and R5 (Bangla-only) 0.42 on Banglish. That is well above the classical cross-script floor, but far below in-script performance.
- **Combining scripts neither helps nor clearly hurts in-script performance at matched cost.**
  - Classical T3 vs T1/T2 on validation: −0.003 / −0.004 (negligible).
  - XLM-R T3 vs T1 on Banglish: +0.010, CI includes 0.
  - XLM-R T3 vs T2 on Bangla: −0.003.
  - None survive Holm correction.
- **Seeing both scripts of each pair (T3) beats one representation per pair (T4)** by 0.024 balanced ML F1 at matched updates (P6, Holm p = 0.006). This is the only primary comparison that holds after correction.
""")
md("## 13. Optimisation decisions (logged before the affected experiments)")
code("""
display(pd.DataFrame(jl(C.LOGS / "decisions.jsonl"))[["timestamp", "id", "decision"]])
""")
md("## 14. Calibration, thresholds and precision")
code("""
nps = js(C.METRICS / "neural_postproc_summary.json")
display(pd.DataFrame({k: {"policy": v["policy"], "K1 gain": (v["K1_rule"] or {}).get("balanced_gain"), "GPU fp32 max|dp|": v["precision"].get("gpu_fp32", {}).get("max_abs_dp"),
                          "GPU bf16 binary changes": v["precision"].get("gpu_bf16", {}).get("binary_decision_changes_at_0.5")} for k, v in nps.items()}).T)
show("f15_calibration_by_script.png")
""")
md("""
**Reading calibration** *[Verified: metrics/neural_postproc_summary.json]*
- Every finalist kept **K0** (one shared calibrator and threshold set): per-script K1 never met the frozen +0.010 rule. One calibration policy serves both scripts.
- CPU fp32 matches GPU fp32 to within 1e-4 in probability. bf16 changes at most 2 of 1,434 DEV_CAL binary decisions, which supports using CPU fp32 for all reported scores.
- R2's reliability curve is noisy in the sparse middle bins; the classical LR curve is closer to the diagonal.
""")
md("## 15. Frozen finalists and the one official-validation comparison")
code("""
fr = js(C.CONFIGS / "finalists_frozen.json"); print("frozen at", fr["frozen_at"], "|", len(fr["finalists"]), "finalists")
print([e["event"] for e in jl(C.LOGS / "validation_ledger.jsonl")])
val = csv(C.METRICS / "validation_metrics_by_script.csv")
display(val[["model", "arch", "condition", "balanced__ml_macro_f1", "banglish__ml_macro_f1", "bangla__ml_macro_f1", "pooled__ml_macro_f1", "worst__ml_macro_f1", "gap__ml_macro_f1", "balanced__binary_macro_f1"]].sort_values("balanced__ml_macro_f1", ascending=False).round(4))
show("f09_banglish_validation.png"); show("f10_bangla_validation.png"); show("f11_balanced_vs_worst.png"); show("f12_category_heatmap.png", 1000)
display(csv(C.METRICS / "validation_primary_comparisons.csv")[["id", "scope", "model_a", "model_b", "diff", "ci_low", "ci_high", "p_holm", "practical"]].round(4))
""")
md("""
**Reading the official-validation comparison** *[Verified: metrics/validation_metrics_by_script.csv, validation_primary_comparisons.csv]*
- **The best selectable unified systems are tied:**

| System | Balanced ML F1 | Banglish | Bangla |
|---|---|---|---|
| C4 union SVM | 0.667 | | |
| C3 union LR | 0.665 | 0.664 | 0.665 |
| R2 XLM-R | 0.665 | 0.650 | 0.680 |

- P5 (R2 vs C3) differs by +0.0002, CI −0.017 to +0.016.
- The classical model is more even across scripts; XLM-R is stronger on Bangla and weaker on Banglish.
- **The seed matters as much as the architecture.** The seed-17 repeat (R8) scores 0.677, which is 0.012 above R2 (paired CI excludes 0). R8 is a stability check and is never selectable, but this spread is larger than most of the differences being compared.
- Specialists collapse on the other script (balanced 0.43–0.55). A single unified model avoids that failure without routing.
""")
md("## 16. Cross-script consistency")
code("""
cs = csv(C.DIAGNOSTICS / "cross_script_consistency_validation.csv")
display(cs[["model", "kind", "binary_agreement", "mean_abs_dp", "p95_abs_dp", "jaccard_mean_empty_is_1", "binary_both_correct", "binary_both_wrong"]].round(4))
display(csv(C.DIAGNOSTICS / "consistency_paired_comparisons.csv").round(4)); show("f13_cross_script_agreement.png"); show("f14_probability_disagreement.png")
""")
md("""
**Remember:** agreement is not accuracy. Two wrong answers agree perfectly. The table therefore also shows both-correct and both-wrong shares.
""")
md("""
**Reading cross-script consistency** *[Verified: diagnostics/cross_script_consistency_validation.csv, consistency_paired_comparisons.csv]*
- **Most consistent: unified classical models.** They give the same binary decision to both scripts of a pair 97.9% of the time.
- **Unified XLM-R (R2): 93.7%.** That is more consistent than the XLM-R specialist pair R4+R5 (+0.014, CI excludes 0) and than T4 (+0.016). It is not distinguishable from the Model A + Model B specialist system (−0.005, CI includes 0).
- **The consistency objective (R7) did not raise binary agreement** over R2 (both 0.937), although it lowered mean |Δp| slightly.
- Higher agreement in the classical model comes with a **higher both-wrong share** (4.0% vs 2.8% for R2). Some of that agreement is shared errors.
""")
md("## 17. Constructed mixed-script diagnostic (100 items, development pairs only, human review pending)")
code("""
mx = csv(C.DIAGNOSTICS / "mixed_script_summary.csv"); display(mx[mx.rule == "ALL"].round(3)); show("f17_mixed_script.png")
""")
md("""
**Reading the mixed-script diagnostic** *[Verified: diagnostics/mixed_script_summary.csv; Interpretation]*
- **Classical rows are not valid evidence** (deviation MC-DEV-5). The items come from DEV pairs, which the classical bundles were refit on, so their 100% accuracy is memorisation.
- **Neural rows are valid** (neural models trained on FIT only):
  - R2 is 93% accurate on mixed text, the same as on the pure versions of the same items.
  - R7 is 95%, with the smallest probability shift between mixed and pure text.
  - The specialists R4/R5 drop to 84–85%.
- These are 100 automatically constructed items with no human review yet, so treat them as a smoke test, not a robustness claim.
""")
md("## 18. Category and subgroup errors")
code("""
sg = csv(C.DIAGNOSTICS / "validation_subgroups.csv"); display(sg[sg.model == "mc_xlmr_T3_s42"].round(3))
ce = csv(C.DIAGNOSTICS / "validation_category_errors.csv"); display(ce[ce.model == "mc_xlmr_T3_s42"])
display(csv(C.DIAGNOSTICS / "counterfactual_summary_modelC.csv").round(3))
""")
md("""
**Reading subgroup errors** *[Verified: diagnostics/validation_subgroups.csv]*
- **The largest weakness is out-of-vocabulary text.** For R2 on validation instances where ≥30% of words are unseen in that script's training data, the false-positive rate is 0.18 (Banglish) and 0.27 (Bangla), against about 0.05 overall. The classical LR shows the same pattern, more mildly (0.12 / 0.14).
- **Short comments are harder for both scripts.** R2's Bangla FPR on short texts is 0.12.
- The religious- and political-term subgroups are small (n ≈ 39–99), so their per-category F1 estimates are noisy.
""")
md("## 19. Source-block evaluation and shortcut indicators")
code("""
b = csv(C.DIAGNOSTICS / "block_vs_random_combined.csv"); display(b[b.region == "ALL (pooled)"][["scheme", "ml_banglish", "ml_bangla", "ml_balanced", "binary_balanced"]].round(4))
print(js(C.DIAGNOSTICS / "block_prior_models_reference.json")); show("f16_source_blocks.png")
sc = csv(C.DIAGNOSTICS / "shortcut_associations_train.csv"); display(sc.sort_values("rate_ratio", ascending=False).head(10).round(3))
""")
md("""
**Reading source-block evaluation** *[Verified: diagnostics/block_vs_random_combined.csv, block_prior_models_reference.json]*
- **Holding out contiguous source-row blocks cuts C3's balanced ML F1 from 0.673 to 0.507.** Binary F1 falls from 0.941 to 0.866. Models A and B showed the same drop.
- Group-random CV and official-validation figures therefore **overstate** performance on comments from unseen source regions. Region R2 (rows 2,500–4,999) is the hardest.
- **Category-indicative terms are strongly linked to labels in training.** Religious terms raise the Religious-Hostility rate about 14.7×, and political terms the Political-Chaos rate about 11.6×. The models are likely to lean on these terms (shortcut risk).
""")
md("## 20. Preliminary Model A / B / C comparison (validation artifacts only)")
code("""
display(csv(C.DIAGNOSTICS / "model_abc_preliminary_validation.csv").round(4)); print(js(C.DIAGNOSTICS / "model_ab_reference_values_check.json")); show("f18_abc_comparison.png")
""")
md("""
**Reading the preliminary A/B/C comparison** *[Verified values; Interpretation]*
- **Specialist system (Model A on Banglish + Model B R9c on Bangla):** ML F1 0.665 Banglish / 0.705 Bangla, balanced ≈ 0.685.
- **Best selectable unified Model C:** ≈ 0.665–0.667 balanced.
- The specialist system is ahead mainly on Bangla. **But both specialists were selected using rules applied on this same validation partition** (Model A: reports/MODEL_A_FINAL_REPORT.md; Model B R9c: reports/MODEL_B_PHASE_2_REPORT.md §23, provisional). Their validation scores are therefore optimistically biased relative to Model C's frozen-then-scored finalists.
- This comparison is **preliminary and not a final ranking.** Only the coordinated held-out test (not run here) can settle it.
""")
md("## 21. CPU resource measurements (fresh subprocess per bundle)")
code("""
ef = csv(C.METRICS / "cpu_efficiency.csv")
display(ef[[c for c in ef.columns if c in ("model", "bundle_mib_incl_weights", "load_seconds", "additional_rss_on_load_mib", "peak_working_set_mib", "banglish_pipeline_median_ms", "bangla_pipeline_median_ms", "banglish_bare_median_ms", "batch_throughput_per_s", "threads", "reload_max_abs_dp")]].round(2))
show("f19_tradeoffs.png")
""")
md("""
**Reading resource use** *[Verified: metrics/cpu_efficiency.csv]*
- **Classical bundles:** about 8 MiB, ~3 ms per comment on CPU, ~4,000 comments/s in batches.
- **XLM-R bundles:** about 1.07 GB, ~22 ms per comment on a single comment, ~78/s in batches, and about 4.6 GB peak working set.
- Every bundle reloads to identical outputs, and batch scoring matches one-at-a-time scoring exactly.
""")
md("## 22. Local inference demonstration (development predictor, CPU, author-written examples)")
code("""
from toxiscan.model_c.predictor import ToxiScanCDevelopmentPredictor
p = ToxiScanCDevelopmentPredictor(C.MODELS / "modelC_union_lr", device="cpu")
for t in ["Tumi onek bhalo manush", "তুমি অনেক ভালো মানুষ", "tumi অনেক ভালো", "😂😂", "", "This is really good"]:
    r = p.predict(t)
    print(f"{t!r:32} status={r['input_status']:24} p_toxic={None if r['binary'] is None else round(r['binary']['probability'], 3)} review={r['human_review_recommended']}")
""")
md("## 23. Research limitations\nSee report §39. The main limitations are listed in the report and in the deviations log below.")
code("""
display(pd.DataFrame(jl(C.LOGS / "deviations.jsonl")) if (C.LOGS / "deviations.jsonl").exists() else "no deviations logged")
""")
md("## 24. Prompt 2 shortlist (preparation only; no Prompt 2 experiment was run)")
code("""
pl = js(C.CONFIGS / "prompt2_shortlist_and_plan.json"); print(pl["status"]); display(pd.DataFrame(pl["shortlist"]).T)
print("simplest practically comparable leader:", pl["simplest_practically_comparable_leader"])
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "toxiscan-venv", "display_name": "ToxiScan (.venv)", "language": "python"}
nbf.write(nb, out)
print("wrote", out, "with", sum(c.cell_type == "code" for c in C), "code cells")
