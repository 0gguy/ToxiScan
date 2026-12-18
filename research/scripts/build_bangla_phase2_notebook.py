# Builder for Bangla_Phase2.ipynb (Model B, Prompt 2). Usage:
#   .venv\Scripts\python.exe scripts\build_bangla_phase2_notebook.py Bangla_Phase2.ipynb
#   .venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=toxiscan-venv Bangla_Phase2.ipynb
"""Builds Bangla_Phase2.ipynb (artifact-backed: no training, no validation or external re-scoring, no internet)."""
import sys

import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# ToxiScan — Model B, Prompt 2: Bangla Robustness, Final Optimisation, Model Selection and Offline Export

Readable companion to `reports/MODEL_B_PHASE_2_REPORT.md`. **Input: `text_bangla` only.**

* Artifact-backed: loads saved Prompt 2 artifacts. Nothing is retrained; the Prompt 2 validation batch and the
  external scoring are **not** repeated (their ledgers refuse a second run); Hugging Face offline mode is forced.
* The held-out **test partition is never loaded**. The guarded final evaluator is shown but not executed.
* All outputs are advisory decision support for human moderators; no automatic sanctions.
""")
code("""
import json, os, sys
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
import pandas as pd
from IPython.display import Image, display
ROOT = Path.cwd()
while not (ROOT / "src" / "toxiscan").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from toxiscan.model_b.phase2 import cfg as C
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 70)
def csv(p): return pd.read_csv(p, encoding="utf-8-sig")
def js(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def jl(p): return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
def show(n, w=860): display(Image(filename=str(C.FIGURES / n), width=w))
print("Prompt 2 artifacts:", C.P2 if hasattr(C, "P2") else C.METRICS.parent)
""")
md("## 1. Integrity audit (start) and frozen development protocol")
code("""
a = js(C.AUDIT / "audit_start.json"); print({k: a[k] for k in ("stage", "timestamp", "n_protected_files")})
fr = jl(C.LOGS / "protocol_freeze.jsonl")[0]; print(fr)
""")
md("## 2. Prompt 1 review evidence (addendum items)")
code("""
display(csv(C.AUDIT / "review" / "npz_verification.csv"))
print(json.dumps(js(C.AUDIT / "review" / "binary_error_breakdown_B4cal_A_vs_B.json"), indent=1)[:1200])
print(json.dumps(js(C.AUDIT / "review" / "nfc_rate.json"), indent=1)[:800])
""")
md("## 3. Official BanglaBERT normaliser: exact adapter parity")
code("""
p = js(C.PREPROCESSING / "official_parity.json")
print({k: p[k] for k in ("official_commit", "n_train_texts", "n_edge_cases", "train_mismatches", "edge_mismatches", "exact_parity", "official_vs_P2_differs_train_share")})
""")
md("## 4. Neural runs R9 / R10 / R11a (3-run budget) and decisions")
code("""
display(pd.DataFrame(jl(C.LOGS / "neural_runs.jsonl"))[["tag", "run", "best_epoch", "epochs_run", "dev_sel_ml_macro_f1_bestglobal", "dev_sel_binary_macro_f1", "train_seconds"]])
show("f01_learning_curves.png")
for d in jl(C.LOGS / "decisions.jsonl"): print(d["id"], "->", d["decision"])
""")
md("## 5. CPU-fp32 recalibration and precision comparison")
code("""
display(pd.DataFrame([js(C.METRICS / f"recalibration_{b}.json") for b in ("R9c", "F4c", "F5c")]))
show("f06_precision.png", 640)
""")
md("## 6. Spelling dictionary, normaliser and perturbations (DEV_SEL)")
code("""
print(json.dumps(js(C.DICTIONARIES / "dictionary_summary.json"), indent=1, ensure_ascii=False))
display(csv(C.DICTIONARIES / "normaliser_quality_dev_sel.csv"))
display(csv(C.PERTURBATIONS / "dev_sel_status_counts.csv"))
""")
md("## 7. Development robustness (DEV_SEL) and classical experiments E / F")
code("""
r = csv(C.METRICS / "dev_robustness__R9c.csv")
display(r[r.condition.isin(["SYN-S2", "TYP-S2", "U-NFD", "FMT-insert_zwj"])][["condition", "normaliser", "n_eligible", "A_ml_macro_f1", "B_ml_macro_f1", "ml_absolute_degradation", "ml_normalisation_recovery"]])
display(csv(C.METRICS / "classical_EF_oof.csv")); display(csv(C.METRICS / "classical_EF_dev_sel.csv").round(4))
""")
md("## 8. The single Prompt 2 validation batch")
code("""
print(jl(C.LOGS / "validation_ledger_prompt2.jsonl"))
display(csv(C.METRICS / "validation_clean_metrics.csv")[["model", "role", "binary_macro_f1", "ml_macro_f1", "binary_ece", "ml_macro_ece", "ml_macro_ap"]])
display(csv(C.METRICS / "validation_bootstrap_cis.csv"))
display(csv(C.METRICS / "validation_primary_comparisons.csv"))
show("f03_primary_comparisons.png"); show("f02_severity_curves.png", 960); show("f04_degradation_heatmap.png", 1000)
""")
md("## 9. Provisional selection")
code("""
s = js(C.CONFIGS / "provisional_model_selection.json")
print({k: s[k] for k in ("status", "recommended_academic_model", "recommended_reasons", "lightweight_classical_fallback", "permissive_neural_fallback", "permissive_neural_fallback_note")})
display(csv(C.METRICS / "selection_table.csv"))
""")
md("## 10. External native-Bangla evaluation (BOC scored once; Karim deferred)")
code("""
print(json.dumps(js(C.EXTERNAL / "overlap_audit.json"), indent=1))
display(csv(C.METRICS / "external_boc_binary.csv")); display(csv(C.METRICS / "external_boc_category_recall.csv"))
show("f05_external_boc.png", 960)
""")
md("## 11. Diagnostics: subgroups, counterfactuals, block-held-out, preliminary Model A/B")
code("""
sg = csv(C.DIAGNOSTICS / "validation_subgroups.csv")
display(sg[sg.model == "R9c"][["subset", "n", "binary_macro_f1", "false_positive_rate", "false_negative_rate", "syn_s2_flip_rate", "unstable_small_n"]])
cs = csv(C.DIAGNOSTICS / "counterfactual_summary.csv"); display(cs[cs.family == "ALL"])
show("f08_block_vs_random.png", 700)
display(csv(C.DIAGNOSTICS / "model_a_vs_b_preliminary.csv")); show("f07_model_a_vs_b.png", 960)
""")
md("## 12. Offline export (CPU fp32) and verification")
code("""
print(json.dumps(js(C.METRICS / "export_verification.json"), indent=1)[:2500])
from toxiscan.model_b.phase2.export_runtime import ToxiScanB
m = ToxiScanB()
for o in m.predict(["তোমার ভিডিও অনেক সুন্দর", "tui ekta faltu", ""]):
    print({k: o[k] for k in ("input_status", "warnings", "binary", "human_review", "policy")})
""")
md("## 13. Freeze for the coordinated B/C evaluation (final evaluator NOT executed)")
code("""
for f in ("frozen_candidates.json", "pretest_protocol.json", "final_evaluation_plan.json"):
    print(f, "->", list(js(C.CONFIGS / f).keys()))
print("test ledger exists:", (C.FINAL_TEST / "test_ledger.jsonl").exists())
""")
md("## 14. Pending human work and interactive figures")
code("""
for f in ("perturbation_review_sheet.csv", "troll_loathe_insult_sheet.csv", "counterfactual_review_sheet.csv"):
    d = csv(C.REVIEW / f); print(f, len(d), d.status.unique())
print(sorted(p.name for p in C.FIGURES.glob("*.html")))
""")
md("""
## 15. Status
Selection is **provisional** pending human linguistic review and fresh native-Bangla data. No Model B test predictions
exist. Model C, Django and deployment are not started. BanglaBERT is CC BY-NC-SA 4.0: non-commercial academic use only.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "toxiscan-venv", "display_name": "ToxiScan (.venv)", "language": "python"}
nbf.write(nb, out)
print("wrote", out, len(C), "cells")
