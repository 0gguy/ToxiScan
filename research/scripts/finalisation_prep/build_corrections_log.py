"""Prompt 3A section 2: generate REPORTING_CORRECTIONS_LOG.md from report_corrections.json + a numeric-token diff of v1 vs corrected reports."""
import collections, hashlib, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / "artifacts/finalisation/human_validation/preparation"
C = json.loads((PREP / "report_corrections.json").read_text(encoding="utf-8"))
H = PREP / "report_history"
files = {"M": ("COORDINATED_FINAL_EVALUATION_REPORT.md", "COORDINATED_FINAL_EVALUATION_REPORT.v1_2026-12-13.md"),
         "A": ("ABC_FINAL_COMPARATIVE_ANALYSIS.md", "ABC_FINAL_COMPARATIVE_ANALYSIS.v1_2026-12-13.md")}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
num = re.compile(r"(?<![\w.])[-−+]?\d[\d,]*\.?\d*")
def toks(t): return collections.Counter(x.replace("−", "-").rstrip(".,") for x in num.findall(t))
diff = {}
for k, (cur, old) in files.items():
    a, b = toks((H / old).read_text(encoding="utf-8")), toks((ROOT / "reports" / cur).read_text(encoding="utf-8"))
    diff[k] = (sorted((a - b).elements()), sorted((b - a).elements()))
sec = {"2.1": "Ledger event count", "2.2": "Finalisation roadmap", "2.3": "Statistical wording", "2.4": "Robustness wording", "2.5": "Licensing and deployment",
       "2.6": "Resource measurement", "2.7": "Consistency checks (denominators, rounding, terminology, unsupported claims)"}
def which(c):
    m = re.search(r"\((2\.\d)(?:/(2\.\d))?\)", c["issue"]); return m.group(1) if m else "2.7"
L = ["# Reporting corrections log (Finalisation Prompt 3A, section 2)", "",
     "Status: VERIFIED. Applied 2026-12-15 to `reports/COORDINATED_FINAL_EVALUATION_REPORT.md` and `reports/ABC_FINAL_COMPARATIVE_ANALYSIS.md`.",
     "**No numerical result, sealed evaluation artifact, ledger, lock, checksum manifest, prediction file or authorisation was changed.** Only report wording and two ledger-event descriptions were corrected.", "",
     "## Versions", "", "| Report | v1 (preserved) | SHA-256 v1 | corrected (current) | SHA-256 current |", "|---|---|---|---|---|"]
for k, (cur, old) in files.items():
    L.append(f"| {cur} | `report_history/{old}` | `{sha(H/old)[:16]}…` | `reports/{cur}` | `{sha(ROOT/'reports'/cur)[:16]}…` |")
L += ["", "Scripts: `scripts/finalisation_prep/apply_report_corrections.py` and `apply_report_corrections_addendum.py` (every replacement had to match exactly once); machine-readable list: `report_corrections.json`.", "",
      "## Independent verification of the ledger (2.1)", "",
      "`artifacts/finalisation/coordinated_final/coordinated_test_ledger.jsonl` contains **14** records (`evaluation_started`, `content_loaded`, `model_a_reused`, 6 x `model_scored`, `analysis_completed`, `internal_completed`, `external_started`, `external_completed`, `evaluation_completed`) and its hash chain verifies. The v1 report merged the last two records into one row and said 13. `external_completed` and `evaluation_completed` are separate events (both timestamped 23:32:05). The ledger itself was not modified.", ""]
for s, title in sec.items():
    L += [f"## {s} {title}", ""]
    rows = [c for c in C if which(c) == s]
    if not rows:
        L += ["No wording change required; see the note below.", ""]
    for c in rows:
        L += [f"### {c['id']} - {c['issue']} ({'main report' if c['file']=='M' else 'ABC analysis'}, section {c['section']})", "",
              "- **Before:** " + c["old"].replace("\n", " ⏎ "), "- **After:** " + c["new"].replace("\n", " ⏎ "), "- **Evidence:** " + (c["evidence"] or "owner instruction"), ""]
L += ["## Notes on items inspected without a numerical change", "",
      "- **2.6** The resource-sampler deviation (DEV-P2R2-1) is retained unchanged. The evaluator process's own CPU and memory measurements are unavailable and were not estimated or reconstructed. Export single-call latencies and the coordinated run's wall-clock stage times are now explicitly labelled as non-comparable (C06a).",
      "- **2.7 BOC arithmetic - no discrepancy.** `external_summary.json`: 44,001 rows, 344 development overlaps, 47 held-out overlaps, 390 excluded. Recomputed from `external_boc_heldout_overlap.csv` and `artifacts/model_b/phase2/external/overlap_boc.csv`: held-out 47, development 344, both 1, union **390**, 44,001 - 390 = **43,611** (the evaluated cohort). Model B's earlier 43,657 = 44,001 - 344, and 43,657 - 43,611 = 46 = 47 - 1. The v1 wording ('removing 344 ... and 47') implied 391; only the wording changed (C07a, C07b). No evaluation output was edited.",
      "- **2.7 Other checks with no change needed:** ledger timestamps; internal 1,666.0 s + external ~59 s = 1,725.3 s; BOC licence and the other table values against their sources; per-system ZWJ degradations; the 0.4-3.8 range (selected systems only: now stated); the selected-model per-script gaps. The primary/secondary/descriptive tables match `comparisons_*.csv` (automatic check in `validate_preparation.py`).", "",
      "## Numeric-token difference between v1 and the corrected reports", "",
      "Numeric tokens that appear in one version and not the other (multiset difference). Every removed token should be explained by a correction above; this is a transparency aid, not a numerical-result check.", ""]
for k, (cur, _) in files.items():
    r, a = diff[k]
    L += [f"- **{cur}** removed: {', '.join(r) or 'none'}", f"  added: {', '.join(a) or 'none'}"]
L += ["", "Interpretation: the only numeric token removed from either report is `13` (the wrong ledger-event count). Tokens added are: new counts (14, 390, 44,001, 47, 43,611, 1); values that were already in the tables and are now restated in prose with their intervals (e.g. P3 block CI -0.0311..0.0035, P6 CI -0.0100..0.0143, p_Holm 0.148); values newly cited from `robustness_metrics.csv` to document non-monotonic severity cases and the true S2 range (B2b_aug TYP 0.007/0.020/0.019; B3aug SYN 0.003/-0.002/0.015; C4 ZWJ 0.009; R9 Banglish SYN-S2 4.2 points; ZWJ list); and dates, IDs and section numbers. No point estimate, p-value, CI endpoint or metric value in an existing table was altered."]
(PREP / "REPORTING_CORRECTIONS_LOG.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print(len(C), "corrections;", {k: (len(v[0]), len(v[1])) for k, v in diff.items()})
print("removed M:", diff["M"][0]); print("added M:", diff["M"][1]); print("removed A:", diff["A"][0]); print("added A:", diff["A"][1])
