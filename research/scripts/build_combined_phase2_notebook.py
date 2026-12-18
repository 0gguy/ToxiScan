# Builder for Combined_Phase2.ipynb (Model C, Prompt 2). Usage:
#   .venv\Scripts\python.exe scripts\build_combined_phase2_notebook.py Combined_Phase2.ipynb
#   set JUPYTER_PATH=<research-workspace>\.venv\share\jupyter
#   .venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=toxiscan-venv Combined_Phase2.ipynb
"""Builds Combined_Phase2.ipynb: artifact-backed (no training, no validation re-scoring, no network, no held-out content)."""
import sys

import nbformat as nbf

out = sys.argv[1] if len(sys.argv) > 1 else "Combined_Phase2.ipynb"
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# ToxiScan — Model C, Prompt 2: dual-script robustness, final optimisation, selection and offline export

This notebook is the readable companion to `reports/MODEL_C_PHASE_2_REPORT.md`.
Model C is **one classifier** that reads a comment in **either** script: romanised Banglish or Bangla script.

**How this notebook works**
- It only **reads saved results** from `artifacts/model_c/phase2/`.
- Nothing is retrained. The official validation set is not scored again: its ledger allows a single access.
- Hugging Face runs offline, and the held-out **test** partition is never loaded.
- All numbers are **development results** on reused validation data. They are not final test results.
- Every prediction is **advisory**. A human moderator decides, and no sanction is ever automatic.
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
from toxiscan.model_c.phase2 import cfg as C
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 90)
def csv(p): return pd.read_csv(p, encoding="utf-8-sig")
def js(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def jl(p): return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
def show(n, w=900): display(Image(filename=str(C.FIGURES / f"{n}.png"), width=w))
print("artifacts:", C.P2.relative_to(ROOT))
""")

md("""
## 1. Integrity first
Before any new work, a read-only audit hashed every protected file: Models A and B, Model C Prompt 1, the original Excel files and notebook, and the shared split.
Below are the start audit and the frozen-protocol record. The protocol was frozen **before** any Prompt 2 model existed.
""")
code("""
for f in ("audit_start.json", "audit_end.json"):
    if (C.AUDIT / f).exists():
        a = js(C.AUDIT / f)
        print(f, {k: a[k] for k in ("timestamp", "n_protected_files", "protected_by_area", "authorisation_files_present")})
        print("  Model C Prompt 1 ok:", a["model_c_prompt1"].get("ok"), "| split:", a["split"])
print(jl(C.LOGS / "protocol_freeze.jsonl")[0])
""")

md("""
## 2. Prompt 1 review corrections (A–J)
Full text: `reports/MODEL_C_PHASE_1_REVIEW_ADDENDUM.md`. The Prompt 1 report itself is unchanged.

The table below shows what each selected XLM-R checkpoint **actually** saw. The runs did **not** all have identical exposure: R5 stopped early, at epoch 6.
""")
code("""
display(csv(C.DIAGNOSTICS / "p1_review_exposure_audit.csv")[["run", "condition", "selected_epoch", "stopped_early", "updates_to_selected", "tokens_to_selected", "hit_epoch_cap_while_best"]])
x = csv(C.DIAGNOSTICS / "p1_review_in_script_selection.csv"); display(x[x.would_differ & x.criterion.str.contains("bestglobal")][["run", "criterion", "argmax_epoch", "value_at_argmax", "selected_epoch", "value_at_selected_epoch"]])
""")
md("""
**Reading this** *[Verified]*
- Four XLM-R runs selected epoch 10, the cap, so they were possibly still improving.
- Under in-script selection, the specialist controls R4 (Banglish) and R5 (Bangla) would have picked different epochs. Those checkpoints were not saved, so the specialist controls may be slightly understated.
""")

md("""
## 3. Additional neural training (budget: two runs)
- **R9** repeats R2's recipe but allows **16 epochs** (patience 4, seed 42).
- **R10** (seed 17) runs only if R9 passes a frozen trigger. R10 is a **stability check and can never be selected**.
""")
code("""
print(js(C.METRICS / "run__mc2_xlmr_T3_ep16_s42.json")["exposure"])
print(js(C.METRICS / "neural_postproc_prompt2.json")["R9"]["policy"], "calibration policy")
for r in jl(C.LOGS / "neural_runs.jsonl"):
    if r["event"] == "completed": print(r["run"], r["name"], "best epoch", r["best_epoch"], "DEV_SEL", round(r["dev_sel_balanced"], 4))
show("g01_learning_curves_seed")
""")
md("""
**Reading this** *[Verified; Interpretation]*
- R9 kept improving past epoch 10 and selected epoch 15. DEV_SEL rose from 0.6875 (R2) to 0.6994.
- **R9 is not a matched transfer comparison**: it simply trained for longer.
- R10 (seed 17, same recipe) peaked at 0.6881: only +0.0006 above R2, and 0.011 below R9.
- Longer training helped both seeds over their own epoch 10, by +0.015 and +0.005. About half or more of R9's edge is seed noise.
""")

md("## 4. CPU vs GPU precision\nThe deployment reference is **CPU fp32**. GPU fp32 was used only where it reproduced CPU probabilities within 1e-3 with no decision flips.")
code("""
show("g02_precision", 640)
display(pd.DataFrame(js(C.METRICS / "validation_precision_check.json")["precision_on_validation"]))
""")

md("""
## 5. Corrected mixed-script diagnostic
Prompt 1 built its mixed items from DEV pairs that the classical models had been trained on, so their 1.00 accuracy is **invalid**.

The corrected set has **110 items**, built from **validation** pairs that no model was fitted on: 22 per rule M1–M5, half toxic.
These items are still **constructed**: they are not natural mixed-script comments, and humans have not reviewed them.
""")
code("""
show("g03_mixed_script_repair")
m = csv(C.DIAGNOSTICS / "mixed_script_v2_summary.csv")
display(m[m.scope == "ALL"][["model", "n", "bin_acc_mixed", "bin_acc_mixed_ci", "bin_acc_banglish", "bin_acc_bangla", "decision_differs_from_both", "mean_abs_dp_vs_bangla"]].round(3))
""")

md("""
## 6. Spelling robustness by script
- **Banglish variants** use Model A's frozen generator, and **Bangla variants** use Model B's. Each run is seeded and paired, so the clean and perturbed versions of a comment can be compared directly.
- Severity runs from S1 (light) to S3 (heavy).
- *SYN* = rule-based spelling variants; *TYP* = keyboard typos; *NAT* = swaps inside spelling clusters actually observed in the training data.
""")
code("""
show("g04_banglish_severity"); show("g05_bangla_severity"); show("g08_coverage")
rb = csv(C.METRICS / "validation_R_bal.csv"); display(rb.round(4))
""")
md("""
**Reading this** *[Verified; Interpretation]*
- Every model loses roughly 0.02–0.06 ML F1 as severity rises, on both scripts.
- **Bangla NAT has almost no evidence**: only 6 validation pairs. That is why it is missing from the plots.
- R_bal (mean perturbed F1 at S2) is highest for R9 (0.649) and C3aug (0.6485), against 0.639 for C3.
""")
code("""
show("g06_family_degradation", 1000); show("g07_unicode_formatting")
""")

md("## 7. Cross-script consistency under noise\nDo the two renderings of the same comment still get the same decision when one or both are misspelled?")
code("""
show("g09_agreement_under_noise"); show("g10_both_correct_wrong")
c = csv(C.METRICS / "validation_consistency_under_noise.csv")
display(c[(c.noise == "SYN-S2")][["system", "condition", "binary_agreement", "jaccard_empty_is_1", "both_correct", "both_wrong"]].round(4))
""")
md("""
**Reading this** *[Verified; Interpretation]*
- The classical unified models agree with themselves across scripts more often (about 0.97 on clean pairs) than XLM-R does (about 0.93) or the A+B specialist pair does (0.94).
- Agreement falls by 2–4 points when both renderings are perturbed.
- Agreement is **not** accuracy. A model can be consistently wrong, so read it together with the "both wrong" column.
""")

md("## 8. Normalisation: recovery and clean-text cost")
code("""
display(csv(C.DICTIONARIES / "normaliser_quality_dev_sel.csv")[["dictionary", "script", "mode", "share_texts_modified", "idempotent_share", "SYN-S2_exact_restore_share", "TYP-S2_exact_restore_share"]].round(3))
show("g11_normalisation_recovery", 1000); show("g12_clean_text_cost", 640)
display(csv(C.METRICS / "validation_primary_family.csv")[["id", "comparison", "estimate", "group_ci_low", "group_ci_high", "p_holm"]].round(4))
""")
md("""
**Reading this** *[Verified]*
- N1, the conservative exact-dictionary normaliser, recovers almost nothing (Q4/Q5).
- The Bangla dictionary has only 2 safe mappings, so N1 leaves Bangla SYN-S2 text unchanged: Q5 is exactly 0.
- N2, the fuzzy normaliser, recovers some SYN loss on classical models (+0.007–0.019 at S2, up to +0.04 at Bangla S3). That result is exploratory, because it partly matches the generator's own rules.
- Normalisation therefore stays an **advisory second path**, not the decision path.
""")

md("## 9. Augmentation and exposure control")
code("""
show("g13_augmentation_exposure", 700)
print(js(C.METRICS / "dev_sel_EF_summary.json")["adoption"])
print(js(C.METRICS / "build__modelC_union_lr_aug.json")["oof_audit"])
""")
md("""
**Reading this** *[Verified; Interpretation]*
- On DEV_SEL, augmentation (F) raised R_bal by +0.013 over the reference.
- The duplicate-exposure control (F_dup) reached nearly the same R_bal. Much of the gain may therefore come from extra exposure rather than from the variants themselves.
- Even so, augmentation halved the degradation (D_bal).
- On validation, C3aug beats C3 on R_bal by +0.0097. The bootstrap 95% CI is 0.0036–0.0157 and p_holm = 0.018 (Q6), the only Holm-significant result in the family.
""")

md("## 10. Per-category robustness, calibration under noise, subgroups and source shift")
code("""
show("g14_per_category_robustness", 1000); show("g15_calibration_under_noise", 950); show("g16_subgroups_source_shift", 1000)
print(js(C.DIAGNOSTICS / "block_vs_random_C3aug.json")["random_minus_block_ml_balanced"])
""")
md("""
**Reading this** *[Verified; Interpretation]*
- Moving from group-random CV to block-held-out CV still costs about **0.17 ML F1**.
- Augmentation does **not** close that source-shift gap (0.175 vs 0.166).
- Source-row blocks are an imperfect proxy for collection batches. Deployment performance on new sources may be lower.
""")

md("## 11. External evaluation (binary only, label-mapped, overlap-excluded, no tuning)")
code("""
p = C.EXTERNAL / "external_binary_results.csv"
display(csv(p).round(4) if p.exists() else "external results not available")
print(js(C.EXTERNAL / "overlap_audit.json") if (C.EXTERNAL / "overlap_audit.json").exists() else "")
if (C.FIGURES / "g17_external.png").exists(): show("g17_external", 700)
""")

md("## 12. Preliminary A/B/C comparison (development only — final ranking deferred)")
code("""
display(csv(C.METRICS / "abc_clean_comparison.csv").round(4)); show("g18_specialist_vs_unified")
display(csv(C.METRICS / "abc_resources.csv"))
""")
md("""
**Reading this** *[Verified; Interpretation]*
- The A+B specialist system is ahead on **Bangla** ML F1 (0.705, Model B R9c). Model C's best on Bangla is 0.686 (R9).
- On **Banglish**, C3aug, C4 and R9 match or exceed Model A (about 0.665).
- Every system was selected with help from this same validation partition, so a final ranking needs the coordinated held-out test, which is **not run**.
""")

md("## 13. Provisional selection (rule frozen before the validation batch)")
code("""
s = js(C.CONFIGS / "provisional_model_selection.json")
print(s["status"]); print("eligible:", s["eligible"]); print(*s["trace"], sep="\\n"); print(s["roles"])
display(csv(C.METRICS / "selection_table.csv")[["candidate", "clean_balanced_ml_f1", "worst_script_ml_f1", "bin_f1_banglish", "bin_f1_bangla", "ece_banglish", "ece_bangla", "R_bal", "cpu_single_median_ms", "eligible"]].round(4))
show("g19_performance_vs_cost", 900)
""")

md("## 14. Offline export and a local demo (author-written examples, CPU)")
code("""
from toxiscan.model_c.phase2.export_runtime import ToxiScanC
m = ToxiScanC()
for t in ["Tumi onek bhalo manush", "তুমি অনেক ভালো মানুষ", "ভাই তুমি ki bolcho re", "😂😂", "", "This is really good"]:
    r = m.predict(t)
    print(f"{t!r:28} status={r['input_status']:18} p_toxic={None if r['binary'] is None else round(r['binary']['probability'], 3)} review={r['human_review_recommended']}")
v = C.EXPORT / "offline_verification.json"
display(pd.DataFrame(js(v)["results"]).T if v.exists() else "offline verification not yet run")
""")

md("## 15. Frozen for the coordinated B/C evaluation (not started)")
code("""
f = js(C.CONFIGS / "frozen_candidates.json"); print(f["status"]); print({k: v["role"] for k, v in f["candidates"].items()})
print(js(C.CONFIGS / "pretest_protocol.json")["requirements_before_any_test_access"])
print("authorisation file present:", (C.P2 / "final_test" / "AUTHORISATION.json").exists())
""")

md("## 16. Human review and fresh data (pending)")
code("""
print(js(C.REVIEW / "review_package_summary.json"))
print(js(C.FRESH / "package_summary.json"))
""")
md("""
**Status** *[Not executed]*
- No human review has been done, and no fresh comments have been collected. The packages and guarded evaluators are ready for the owner.
- Model C's mixed-script ability remains **unvalidated on natural data**.
""")
code("""
display(pd.DataFrame(jl(C.LOGS / "deviations.jsonl")) if (C.LOGS / "deviations.jsonl").exists() else "no deviations logged")
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "toxiscan-venv", "display_name": "ToxiScan (.venv)", "language": "python"}
nbf.write(nb, out)
print("wrote", out, "with", sum(c.cell_type == "code" for c in C), "code cells")
