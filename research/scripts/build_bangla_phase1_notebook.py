# Builder for Bangla_Phase1.ipynb (Model B, Prompt 1). Usage:
#   .venv\Scripts\python.exe scripts\build_bangla_phase1_notebook.py Bangla_Phase1.ipynb
#   .venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=toxiscan-venv Bangla_Phase1.ipynb
"""Builds Bangla_Phase1.ipynb (artifact-backed by default: no training, no validation re-scoring, no internet)."""
import sys

import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# ToxiScan — Model B, Prompt 1: Bangla EDA, Classical and Deep Learning Models, Development Evaluation

Readable companion to `reports/MODEL_B_PHASE_1_REPORT.md`. **Input: `text_bangla` only.**

* `RERUN = False` (default, *artifact-backed*): loads saved Model B artifacts and re-displays them. CPU only,
  about a minute. Nothing is retrained, the official validation partition is **not** scored again, and no
  network access is needed (Hugging Face offline mode is forced).
* `RERUN = True`: re-runs the headless scripts (classical stage, neural runs, finalise steps). Needs the CUDA
  GPU. The validation step refuses to run twice (ledger), so a rerun stops at that point by design.

The held-out **test partition is never loaded** by Model B (the loader streams and discards test records unread).
""")
code("""
RERUN = False

import json, os, sys, subprocess
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display, HTML

ROOT = Path.cwd()
while not (ROOT / "src" / "toxiscan").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from toxiscan.model_b import data as D, mb_config as C, unicode_prep as U
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 80)
def csv(p): return pd.read_csv(p, encoding="utf-8-sig")
def show(name, w=820):
    p = C.FIGURES / name
    display(Image(filename=str(p), width=w)) if p.exists() else print("missing figure", name)
def jl(p): return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
print("Model B artifacts:", C.P1)
""")
md("## 1. Integrity: split, inner split, test-free loading")
code("""
v = D.verify_split(); print({k: v[k] for k in ("manifest_ok", "fingerprint_ok", "sizes_ok", "all_ok")})
d = D.load_all()
print(d["info"])
print({k: len(d[k]) for k in ("train", "val", "fit", "dev_sel", "dev_cal")})
iv = D.verify_inner_against_model_a(d); print("inner split identical to Model A:", iv["all_ok"])
assert v["all_ok"] and iv["all_ok"]
""")
code("""
if RERUN:
    py = sys.executable
    subprocess.run([py, str(ROOT/"scripts"/"model_b_phase1.py"), "stage_classical"], check=True)
    print("Neural runs and finalise steps: see scripts/model_b_train.py and scripts/model_b_finalise_development.py")
else:
    print("Artifact-backed mode: nothing retrained, validation not re-scored.")
""")
md("## 2. Chronology audit and provenance\nThe Model A shared-test chronology audit and the verified Mendeley provenance.")
code("""
txt = (C.AUDIT / "shared_test_chronology_audit.md").read_text(encoding="utf-8")
i = txt.find("Verdict"); print(txt[i:i+1500] if i >= 0 else txt[:1500])
meta = json.loads((C.AUDIT / "provenance" / "mendeley_dataset_metadata_23dp3t88vk_v1.json").read_text(encoding="utf-8"))
print({k: meta.get(k) for k in ("doi", "name", "publish_date") if k in meta})
""")
md("## 3. Frozen development protocol\nFrozen before any model was fitted.")
code("""
print(jl(C.LOGS / "protocol_freeze.jsonl")[0])
print((C.CONFIGS / "DEV_PROTOCOL.md").read_text(encoding="utf-8")[:1200])
""")
md("## 4. Bangla EDA")
code("""
display(csv(C.EDA / "label_distribution.csv"))
show("01_label_prevalence.png"); show("02_label_cooccurrence_conditional.png", 640)
""")
code("""
display(csv(C.EDA / "length_summary.csv"))
show("04_word_length_by_toxicity.png"); show("03_row_block_toxic_rate.png")
""")
code("""
display(csv(C.EDA / "character_classes.csv")); show("05_character_classes.png")
display(csv(C.EDA / "emoji_top25.csv").head(12)); show("09_emoji_by_toxicity.png")
""")
md("### Category-associated tokens (weighted log-odds). Contains offensive words: shown for analysis only.")
code("""
t = csv(C.EDA / "category_associated_tokens.csv")
display(t[t["rank"] <= 8].pivot(index="rank", columns="label", values="token"))
""")
md("## 5. Paired Bangla / Banglish analysis (development only; Banglish is never a Model B feature)")
code("""
s = json.loads((C.EDA / "eda_summary.json").read_text(encoding="utf-8"))
print(json.dumps({k: v for k, v in s.items() if "pair" in k.lower()}, indent=1, ensure_ascii=False)[:2500])
display(csv(C.EDA / "paired_english_word_probe.csv").head(15))
""")
md("## 6. Unicode and preprocessing")
code("""
display(csv(C.PREP / "preprocessing_effects_train.csv")); show("06_preprocessing_effects.png")
for t in ["র\\u200d্যাব", "আমি য়াবো", "তুমি কেমন আছ? 😂"]:
    print(repr(t), "->", repr(U.preprocess(t, "P1", "E0")), "| words:", U.bangla_words(U.p1(t)))
""")
md("## 7. Tokenisation")
code("""
display(csv(C.TOKENIZATION / "tokenizer_summary.csv"))
display(csv(C.TOKENIZATION / "simple_segmenters.csv"))
show("07_tokenizer_length_ecdf.png"); show("08_tokenizer_fragmentation.png")
""")
md("## 8. Classical models (B0–B4, matched B3)")
code("""
for r in jl(C.LOGS / "decisions.jsonl"):
    print(r["id"], "|", r["decision"])
display(csv(C.METRICS / "classical_oof_calibrated_summary.csv"))
show("10_classical_prep_emoji_ablation.png"); show("11_classical_families.png")
""")
md("## 9. Neural models (CUDA): runs, devices, development comparison")
code("""
runs = pd.DataFrame(jl(C.LOGS / "neural_runs.jsonl")); display(runs.drop(columns=[c for c in ("traceback",) if c in runs]))
print(json.dumps(json.loads((C.LOGS / "gpu_verification.json").read_text(encoding="utf-8")), indent=1)[:900])
p = C.METRICS / "neural_development_comparison.csv"
if p.exists(): display(csv(p))
show("12_neural_training_curves.png"); show("13_dev_sel_model_comparison.png")
""")
md("## 10. Frozen finalists and the single validation comparison")
code("""
fz = json.loads((C.CONFIGS / "finalists_frozen.json").read_text(encoding="utf-8"))
print(fz["frozen_at"]); display(pd.DataFrame({k: {"bundle": v["bundle"], "role": v["role"]} for k, v in fz["finalists"].items()}).T)
for e in jl(C.LOGS / "validation_ledger.jsonl"): print(e["timestamp"], e["event"])
sm = csv(C.METRICS / "validation_finalists_summary.csv")
display(sm[["model", "role", "tuned_binary_macro_f1", "tuned_ml_macro_f1", "default_ml_macro_f1", "tuned_ml_macro_average_precision",
            "calibrated_binary_ece", "calibrated_ml_macro_ece"]])
""")
code("""
display(csv(C.METRICS / "validation_bootstrap_ci.csv"))
pr = csv(C.METRICS / "validation_paired_differences.csv"); display(pr[pr.primary_id.notna() & (pr.primary_id != "")])
show("14_validation_finalists_ci.png", 900); show("15_validation_per_label_f1.png", 900); show("16_validation_binary_reliability.png", 520)
""")
md("## 11. Diagnostics: source shift, subgroups, consistency, counterfactuals")
code("""
display(csv(C.DIAGNOSTICS / "block_vs_random_cv.csv")); show("17_block_vs_random.png")
display(csv(C.DIAGNOSTICS / "validation_subgroups.csv").query("model == 'F4'"))
display(csv(C.DIAGNOSTICS / "validation_consistency.csv"))
display(csv(C.DIAGNOSTICS / "validation_alignment_suspect_sensitivity.csv"))
""")
code("""
cs = csv(C.DIAGNOSTICS / "counterfactual_summary.csv"); display(cs[cs.family == "ALL"]); show("18_counterfactual_flip_rates.png", 900)
""")
md("## 12. Preliminary Model A / Model B comparison (validation predictions only)")
code("""
display(csv(C.DIAGNOSTICS / "model_a_vs_b_validation.csv")); display(csv(C.DIAGNOSTICS / "model_a_vs_b_agreement.csv"))
""")
md("## 13. Development predictor (CPU) and efficiency")
code("""
from toxiscan.model_b.inference import ToxiScanBDevelopmentPredictor
p = ToxiScanBDevelopmentPredictor(C.MODELS / fz["finalists"]["F2"]["bundle"].split("/")[-1], device="cpu")
for o in p.predict(["তোমার ভিডিও অনেক সুন্দর", "", "ক" * 2001]):
    print({k: o[k] for k in ("input_status", "warnings", "binary_probability", "binary_decision", "human_review_recommended", "policy")})
display(csv(C.METRICS / "cpu_efficiency.csv"))
""")
md("## 14. Interactive figures (Plotly HTML, open in a browser)")
code("""
print(json.dumps(json.loads((C.FIGURES / "figure_manifest.json").read_text(encoding="utf-8")), indent=1, ensure_ascii=False))
""")
md("""
## 15. Status
Model B Prompt 1 is development evaluation only. No Model B test predictions exist; Model A is unchanged;
no Model C, Django or deployment export. Outputs are advisory decision support for human moderators.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "toxiscan-venv", "display_name": "ToxiScan (.venv)", "language": "python"}
nbf.write(nb, out)
print("wrote", out, len(C), "cells")
