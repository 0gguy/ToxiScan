"""Builds Banglish_Phase3.ipynb (artifact-backed by default).

    .venv\\Scripts\\python.exe scripts\\build_phase3_notebook.py Banglish_Phase3.ipynb
    .venv\\Scripts\\python.exe -m nbconvert --to notebook --execute --inplace \\
        --ExecutePreprocessor.kernel_name=toxiscan-venv Banglish_Phase3.ipynb
"""
import sys

import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
CELLS = []
md = lambda s: CELLS.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: CELLS.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# ToxiScan — Phase 3: Spelling Robustness, Normalisation, Final Evaluation and Export (Model A, Banglish)

CSE 466 · East Delta University. Readable companion to `reports/PHASE_3_REPORT.md`.

**The question of this phase.** Banglish has no standard spelling: *bhalo, valo, balo, vaalo* are the same
word. Does Model A still work when people spell differently, can a spelling *normaliser* help, which model
should be deployed, and how well does it do on data it has never seen?

**Two modes**
* `TRAIN = False` (default, *artifact-backed*): re-displays saved Phase 3 results and figures. Small live
  demos (perturber, normaliser, exported model) run on made-up sentences only. Takes about a minute.
* `TRAIN = True`: re-runs the **development** scripts (dictionary, validation benchmark, candidate
  building, development evaluation). It never runs the test evaluation: the held-out test partition was
  scored exactly **once**, guarded by an append-only ledger, and this notebook only reads those saved results.
""")
code("""
TRAIN = False   # True re-runs DEVELOPMENT scripts only; the one-time test evaluation is never re-run here

import json, sys, subprocess
from pathlib import Path
import pandas as pd, numpy as np
from IPython.display import Image, display, Markdown

ROOT = Path.cwd()
while not (ROOT / "src" / "toxiscan").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from toxiscan.phase2 import data as d2
from toxiscan.phase3 import p3config as C
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 4)
def show(name, w=900): display(Image(filename=str(C.FIGURES / f"{name}.png"), width=w))
def csv(p): return pd.read_csv(p, encoding="utf-8-sig", keep_default_na=False)
def js(p): return json.loads(Path(p).read_text(encoding="utf-8"))
print("Phase 3 artifacts:", C.P3)
""")
md("## 1. Split integrity and start-of-phase audit\nThe shared train/validation/test split from Phase 1 is reused unchanged.")
code("""
v = d2.verify_split(); print(json.dumps(v, indent=1)); assert v["manifest_ok"] and v["fingerprint_ok"]
a = js(C.AUDIT / "audit_start.json")
print({k: a[k] for k in ("timestamp", "n_protected_files", "phase2_frozen", "phase1_snapshot_mismatches")})
""")
code("""
if TRAIN:
    for s in ["p3_build_benchmark.py", "p3_dev_robustness.py", "p3_build_candidates.py", "p3_build_ensemble.py",
              "p3_dev_candidates.py", "p3_select.py", "p3_dev_diagnostics.py", "p3_dev_analysis.py"]:
        subprocess.run([sys.executable, str(ROOT / "scripts" / s)], check=True)
else:
    print("Artifact-backed mode: nothing retrained, nothing re-scored.")
""")
md("""
## 2. Phase 2 review addendum (short version)
Before new work, seven questions about Phase 2 were checked (full text: `reports/PHASE_2_REVIEW_ADDENDUM.md`).
The most important finding: two Phase 2 prediction files stored IDs as Python objects (a pandas 3 change);
Phase 3 migrated copies and now saves only plain arrays. Also: bf16 vs fp32 changes XLM-R probabilities by up
to 0.036, so Phase 3 freezes XLM-R to **fp32**.
""")
code("""
display(csv(C.AUDIT / "xlmr_precision_comparison_dev_cal.csv"))
display(csv(C.AUDIT / "phase2_bundles_cpu_resources.csv")[["bundle", "load_increase_mib", "single_ms_median", "load_seconds"]])
""")
md("""
## 3. Research protocol (frozen before any result)
Every rule — which data is used for what, the metrics, the six primary comparisons, the selection rule —
was written down **before** running experiments (`artifacts/phase3/configs/DEV_PROTOCOL.md`).
Changes made before results were logged as deviations; choices made from development results as decisions.
""")
code("""
for f in ("deviations.jsonl", "decisions.jsonl"):
    for l in (C.LOGS / f).read_text(encoding="utf-8").splitlines():
        e = json.loads(l); print(e.get("id"), "-", (e.get("summary") or e.get("decision") or e.get("change") or "")[:150])
""")
md("""
## 4. How spelling noise is simulated
Three **separate** benchmark groups, each at three severities (S1 = 1 word, S2 = 2 words, S3 = about a third):
* **NAT** — swap a word for a spelling variant that real users wrote in the *training* data;
* **SYN** — rule-based phonetic / vowel / abbreviation changes (e.g. *bh→v*, dropped vowels);
* **TYP** — keyboard typos, letter repetition, spacing.
Protected tokens (negations, identity terms, @mentions, URLs, hashtags) are never changed, and every edit is logged.
Demo on a made-up sentence:
""")
code("""
from toxiscan.phase3 import dictionary as D, perturb as P
from toxiscan.phase3.normalise import Normaliser
dfull = D.load(C.DICTIONARIES / "dict_full_train.json")
pt = P.Perturber(D.clusters_from(dfull))
demo = "ami tomake bhalo bashi na, tumi khub kharap manush"
for g in ("NAT", "SYN", "TYP"):
    for s in ("S1", "S2", "S3"):
        r = pt.perturb(demo, "DEMO", g, s)
        print(f"{g}-{s}: {r['perturbed']!r:60}  status={r['status']}")
""")
md("""
## 5. The spelling dictionary and normaliser
The dictionary is learned **only from training comments**: two Banglish spellings are merged when they share a
phonetic "skeleton" and the paired Bangla-script text shows they are the same word. Strict rules reject
suffix changes (*amaro → amar* changes meaning), names, English words and short tokens.
**N1** applies exact mappings; **N2** also fixes unseen variants whose skeleton points to exactly one known word.
""")
code("""
m = js(C.DICTIONARIES / "dictionary_manifest.json"); print(json.dumps(m["full_train"], indent=1))
n2 = Normaliser(dfull, "N2")
r = n2.normalise("valo laglo, kintu tmi khub kharp")
print(r["normalised"]); [print(" ", c) for c in r["changes"]]
show("f02_dictionary_decisions", 700)
""")
md("## 6. Benchmark coverage and the human review sheet")
code("""
show("f01_perturbation_coverage_validation", 700)
rv = csv(C.REVIEW / "perturbation_review_sheet.csv")
print(len(rv), "rows for human review; judgements filled:", (rv["meaning_preserved"] != "").sum(), "(pending — never simulated)")
""")
md("""
## 7. Development results (validation partition)
**A** = original text, **B** = misspelt text, **C** = normalised original, **D** = normalised misspelt.
Degradation = F1(A) − F1(B); recovery = F1(D) − F1(B). Uncertainty: paired bootstrap over comments (2,000 resamples).
""")
code("""
show("f03_degradation_S2_validation")
r = pd.concat([csv(C.METRICS / f"dev_validation_robustness__{k}.csv") for k in ("frozen", "new")])
r = r[(r.task == "multilabel") & r.condition.isin(["NAT-S2", "SYN-S2", "TYP-S2"])]
display(r[["model", "condition", "n_cohort", "F1_A", "F1_B", "degradation", "degradation_ci_low", "degradation_ci_high",
           "recovery_N1", "recovery_N2"]])
""")
md("### Six primary comparisons (Holm-corrected)\nAll other comparisons are exploratory.")
code("display(csv(C.METRICS / 'dev_primary_comparisons_holm.csv'))")
md("""
## 8. New candidates
* **B3n** — the B3 recipe trained on normalised text (fold-specific dictionaries inside cross-validation).
* **B3aug** — the B3 recipe trained with one SYN-S2 misspelt copy of each training comment.
* **ENS** — α·classical + (1−α)·XLM-R, α picked on DEV_CAL; **rejected** by the pre-declared retention rule.
""")
code("""
show("f18_ensemble_alpha_devcal", 650)
print(json.dumps(js(C.CONFIGS / "provisional_model_selection.json")["ensemble_retention"], indent=1, default=float))
""")
md("""
## 9. Provisional selection (development data only)
Rule: candidates within 0.01 of the best clean **and** best robust multi-label F1 are "comparable"; they must
also meet binary-F1, calibration (ECE ≤ 0.03) and latency (≤ 50 ms) constraints; the **simplest** wins.
""")
code("""
s = js(C.CONFIGS / "provisional_model_selection.json")
display(pd.DataFrame(s["table"]).set_index("model"))
print("Provisional winner:", s["provisional_winner"], "-", s["selection_path"])
show("f13_selection_development", 650)
""")
md("## 10. Development diagnostics")
code("""
show("f16_counterfactual_development", 750); show("f17_block_vs_random_B3n", 750)
""")
md("""
## 11. Pre-test checkpoint
Before the test partition was touched, every protocol file, code file and model file was hashed, and every
frozen model reproduced its saved development predictions. The checkpoint is re-verified live here.
""")
code("""
from toxiscan.utils import sha256_file
proto, fr = js(C.CONFIGS / "pretest_protocol.json"), js(C.CONFIGS / "frozen_candidates.json")
print("checkpoint written:", proto["timestamp"], "| passed:", proto["checkpoint_passed"])
bad = [p for m in fr["candidates"].values() for p, h in m["files"].items() if sha256_file(ROOT / p) != h]
print("frozen model files:", sum(len(m["files"]) for m in fr["candidates"].values()), "| changed since checkpoint:", len(bad))
display(pd.DataFrame(proto["reproduction_check_64_validation_rows"]).T)
""")
md("""
## 12. The single test evaluation (saved results — NOT re-scored)
The ledger below records the one test access. Running the test script again is refused.
""")
code("""
for l in (C.TEST / "test_access_ledger.jsonl").read_text(encoding="utf-8").splitlines():
    e = json.loads(l); print(e["timestamp"], e["event"], {k: e[k] for k in ("provisional_winner_unchanged", "n_test") if k in e})
L = csv(C.TEST / "test_metrics_long.csv")
clean = L[(L.condition == "CLEAN_ALL") & (L.version == "orig")]
display(clean[["model", "n", "binary_macro_f1", "ml_macro_f1", "binary_ece", "binary_roc_auc", "ml_macro_ap"]])
""")
code("""
show("f04_degradation_S2_test"); show("f05_severity_curves_test"); show("f21_binary_severity_curves_test")
show("f14_validation_vs_test")
display(csv(C.TEST / "test_primary_comparisons_holm.csv"))
""")
code("""
show("f06_family_heatmap_test", 800); show("f07_category_degradation_test", 750)
show("f08_normalisation_recovery_test"); show("f22_category_recovery_N2_test"); show("f09_clean_cost_vs_recovery_test", 650)
""")
code("""
show("f10_calibration_shift_test"); show("f11_reliability_B4cal_test", 520)
show("f12_flip_direction_test"); show("f23_probability_change_test"); show("f15_subgroup_fpr_test")
show("f25_representative_failures_validation")
""")
md("""
## 13. External data and fresh data
Two public, licensed Banglish datasets (TB-OLID: offensive; Mendeley 58sff5bdxd: hate) were evaluated
**binary only**, because their labels only partly match ToxiScan's nine categories. Rows overlapping ToxiScan
were removed first. The fresh-data check (30–40 new comments, three annotators) is **pending**: the templates
are ready, and no comments or votes were invented.
""")
code("""
print(json.dumps(js(C.EXTERNAL / "results" / "external_summary.json"), indent=1))
show("f19_external_binary")
e = csv(C.EXTERNAL / "results" / "external_binary_results.csv")
display(e[["source", "model", "version", "n", "binary_macro_f1", "binary_macro_f1_ci_low", "binary_macro_f1_ci_high",
           "binary_recall", "binary_fpr"]])
""")
md("## 14. Final recommendation")
code("""
fr = js(C.CONFIGS / "final_recommendation.json")
display(pd.DataFrame(fr["roles"]).T)
print(fr["deployment_candidate"], "-", fr["status"])
""")
md("""
## 15. The exported model (Django-ready interface)
`ToxiScanA` returns a JSON-ready dictionary: raw decision, an informational normalised path, the difference,
flags, versions and a human-review recommendation. It never takes automatic action.
""")
code("""
from toxiscan.phase3.inference import ToxiScanA
model = ToxiScanA()
for t in ["tumi onek valo manush", "tui ekta faltu", "", None, "x" * 2500]:
    o = model.predict(t)
    print(repr(t)[:30], "->", o["input_status"], "| toxic:", o["raw"] and o["raw"]["is_toxic"],
          "| review:", o["human_review"])
ver = js(C.EXPORT / "verification" / "export_verification.json")
print({k: ver[k] for k in ("reload_equivalence", "batch_equals_single_200", "untrusted_loading", "all_checks_passed")})
show("f20_efficiency", 650); show("f24_size_vs_performance", 600)
""")
md("""
## 16. Interactive figures
Open these HTML files in a browser (they work offline):
`artifacts/phase3/figures/i1_test_robustness_explorer.html`, `i2_test_category_robustness.html`,
`i3_selection_development.html`.

## 17. Limitations
* Validation was already used in Phases 1–2, so development numbers are optimistic; the test number is the honest one.
* Synthetic misspellings are rule-based approximations; the human review of 120 perturbed comments is pending.
* NAT variants come from the training dictionary, so N1/N2 recovery on NAT is optimistic.
* External labels are only partly compatible; external results are exploratory.
* Nothing here supports automatic moderation: the model is an assistant to a human moderator.
""")

nb["cells"] = CELLS
nb["metadata"]["kernelspec"] = {"name": "toxiscan-venv", "display_name": "ToxiScan (.venv)", "language": "python"}
nbf.write(nb, out)
print("wrote", out, len(CELLS), "cells")
