# ORIGIN: preserved in Phase 3 (review correction F). This is the exact builder used on 2026-12-04 to create
# Banglish_Phase2.ipynb; it previously lived in a session scratch directory. Usage:
#   .venv\Scripts\python.exe scripts\build_phase2_notebook.py <output.ipynb>
# Do NOT point it at Banglish_Phase2.ipynb unless you intend to regenerate that notebook.
"""Builds Banglish_Phase2.ipynb (artifact-backed by default)."""
import sys
import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# ToxiScan — Phase 2: Deep Learning, Optimisation and Development Evaluation (Model A, Banglish)

CSE 466 · East Delta University. This notebook is the readable companion to `reports/PHASE_2_REPORT.md`.

**Two modes**

* `TRAIN = False` (default, *artifact-backed*): loads the saved Phase 2 artifacts (metrics, predictions,
  figures, model bundles) and re-displays them. Runs in about a minute on CPU. It does **not** retrain,
  and it does **not** score the official validation partition again.
* `TRAIN = True`: re-runs the headless pipeline (`scripts/run_phase2.py`, then `scripts/p2_finalise.py`).
  Needs the CUDA GPU and roughly 2–3 hours. Completed runs are skipped.

The **test partition is never loaded** in Phase 2. Only the training and validation partitions are used.
""")
code("""
TRAIN = False   # set True only to re-run the full GPU pipeline

import json, sys, subprocess, os
from pathlib import Path
import pandas as pd, numpy as np
from IPython.display import Image, display, Markdown

ROOT = Path.cwd()
while not (ROOT / "src" / "toxiscan").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from toxiscan.phase2 import data, p2config as C
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
def show(name, w=900): display(Image(filename=str(C.FIGURES / name), width=w))
def csv(p): return pd.read_csv(p, encoding="utf-8-sig")
print("Phase 2 artifacts:", C.P2)
""")
md("## 1. Split integrity check\nThe shared split is reused unchanged. Its manifest hash and fingerprint must match Phase 1.")
code("""
v = data.verify_split(); print(json.dumps(v, indent=1))
assert v["manifest_ok"] and v["fingerprint_ok"]
""")
code("""
if TRAIN:
    subprocess.run([sys.executable, str(ROOT/"scripts"/"run_phase2.py")], check=True)
    subprocess.run([sys.executable, str(ROOT/"scripts"/"p2_finalise.py")], check=True)
else:
    print("Artifact-backed mode: nothing retrained, validation not re-scored.")
""")
md("""
## 2. Development protocol
The official training partition (7,092 comments) is divided by leakage group, using Phase 1's
group-aware folds (seed 42):

| Role | Use |
|---|---|
| FIT (folds 0–3) | gradient updates / classical fitting |
| DEV_SEL (half of fold 4, by group) | epoch and configuration selection |
| DEV_CAL (other half of fold 4) | calibration and thresholds (4-part cross-fit to estimate them honestly) |
| Official validation (1,532) | scored **once**, for finalists frozen beforehand (see ledger) |
""")
code("""
d = data.load_all()
print({k: len(d[k]) for k in ("train","fit","dev_sel","dev_cal","val")})
print("Model input column:", C.TEXT, "| labels:", C.LABELS)
""")
md("## 3. Tokenisation analysis (training comments only)")
code("""
display(csv(C.METRICS/"tokenizer_summary.csv"))
show("tokenizer_length_distribution.png")
""")
md("## 4. Classical optimisation (out-of-fold, training partition)")
code("""
print(json.dumps(json.loads((C.METRICS/"classical_optimisation.json").read_text()), indent=1)[:3000])
""")
md("## 5. Neural runs and the pre-declared selection decisions\nEvery decision below was made mechanically from DEV_SEL scores (simplest candidate within 0.005 of the best).")
code("""
runs = [json.loads(l) for l in open(C.LOGS/"neural_runs.jsonl", encoding="utf-8") if '"status"' in l]
display(pd.DataFrame(runs)[["run","status","best_epoch","epochs_run","train_seconds","peak_gpu_mib",
                            "dev_sel_ml_macro_f1_bestglobal","dev_sel_binary_macro_f1"]])
print(json.dumps(json.loads((C.CONFIGS/"selection_decisions.json").read_text()), indent=1))
""")
code("""
display(csv(C.METRICS/"neural_development_comparison.csv"))
show("learning_curves.png")
""")
md("### MuRIL multi-label collapse (negative result)\nMuRIL's binary head trained normally, but its nine category logits stayed close to the label priors at both learning rates tried.")
code("""
m = csv(C.DIAGNOSTICS/"muril_multilabel_collapse_dev_sel.csv")
display(m.pivot_table(index="label", columns="run", values="logit_std").round(3))
""")
md("## 6. Emoji ablation (E0 keep / E1 remove / E2 text names)")
code("""
display(csv(C.METRICS/"emoji_ablation_long.csv"))
show("emoji_ablation.png")
""")
md("## 7. P1 — block-held-out diagnostic (training partition only)\nWhole original row-ranges are held out and their leakage groups purged from fitting. Compared with group-random CV on the same rows.")
code("""
for p in sorted(C.DIAGNOSTICS.glob("p1_block_vs_random*.csv")):
    t = csv(p); print(p.name); display(t[t.region=="ALL (pooled)"])
show("p1_block_vs_random.png")
""")
md("## 8. P2 — counterfactual sensitivity (author-built set)")
code("""
display(csv(C.DIAGNOSTICS/"p2_counterfactual_summary.csv"))
show("p2_counterfactual_sensitivity.png")
""")
md("## 9. Frozen finalists and the validation ledger\nThe finalists and their file hashes were frozen **before** the validation partition was scored.")
code("""
print(json.dumps(json.loads((C.CONFIGS/"finalists_frozen.json").read_text()), indent=1)[:2500])
for l in open(C.LOGS/"validation_ledger.jsonl", encoding="utf-8"): print(l.strip()[:300])
""")
md("## 10. Official validation results (development evaluation, not a final test)\nDefault-threshold (0.5) and tuned-threshold results are reported separately. Tuned thresholds came from DEV_CAL / OOF, never from validation.")
code("""
display(csv(C.METRICS/"validation_finalists_summary.csv"))
display(csv(C.METRICS/"validation_finalists_bootstrap_ci.csv"))
show("validation_model_comparison.png")
""")
code("""
display(csv(C.METRICS/"validation_finalists_paired_bootstrap.csv"))
""")
md("### Per-label results")
code("""
per = csv(C.METRICS/"validation_finalists_per_label.csv")
display(per[per.kind=="tuned_threshold"].pivot_table(index="label", columns="model", values="f1").round(3))
show("validation_per_label_f1_heatmap.png"); show("validation_per_label_precision_recall.png")
show("validation_per_label_confusion_transformer.png")
""")
md("### Binary confusion matrices, ROC and PR curves")
code("""
show("validation_binary_confusion.png"); show("validation_roc_pr.png")
""")
md("## 11. Calibration")
code("""
show("validation_reliability.png")
""")
md("## 12. Error analysis and binary / category consistency")
code("""
display(csv(C.DIAGNOSTICS/"validation_label_error_summary.csv"))
display(csv(C.DIAGNOSTICS/"validation_subgroup_errors.csv").head(30))
show("validation_label_cardinality.png")
display(csv(C.DIAGNOSTICS/"consistency_policies.csv"))
""")
md("## 13. Saved inference bundles: reload, CPU latency, and a live demo\nThe predictor runs locally on CPU. The demo sentences are invented, not taken from the dataset.")
code("""
display(csv(C.METRICS/"reload_and_cpu_inference.csv"))
from toxiscan.phase2.inference import ToxiScanPredictor
dec = json.loads((C.CONFIGS/"selection_decisions.json").read_text())
pred = ToxiScanPredictor(C.MODELS/dec["transformer_final"], device="cpu")
for s in ["Tumi amar best friend", "tor mukh bondho kor", "   "]:
    r = pred.predict(s)
    print(repr(s), "->", {"status": r["status"], "p_toxic": r["binary_probability"], "toxic": r["binary_decision"], "categories": [l for l, v in (r["category_decisions"] or {}).items() if v], "disagreement": r["disagreement"]})
""")
md("""
## 14. Summary
See `reports/PHASE_2_REPORT.md` for the full discussion, evidence labels and the Phase 3 shortlist.
No test-set predictions were generated in Phase 2, and no final production model was chosen.
""")
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "toxiscan-venv", "display_name": "ToxiScan (.venv)", "language": "python"}
nbf.write(nb, out)
print("wrote", out)
