"""Prompt 3A section 2: apply wording/consistency corrections to the two final evaluation reports.

Edits ONLY reports/COORDINATED_FINAL_EVALUATION_REPORT.md and reports/ABC_FINAL_COMPARATIVE_ANALYSIS.md.
No sealed evaluation artifact, ledger or number is touched. Every replacement must match exactly once
(otherwise the script aborts before writing). Output: preparation/report_corrections.json (used for the log).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "reports/COORDINATED_FINAL_EVALUATION_REPORT.md"
A = ROOT / "reports/ABC_FINAL_COMPARATIVE_ANALYSIS.md"
OUT = ROOT / "artifacts/finalisation/human_validation/preparation/report_corrections.json"

CF = "artifacts/finalisation/coordinated_final"
C = []  # (id, file, section, issue, old, new, evidence)


def add(i, f, sec, issue, old, new, ev):
    C.append(dict(id=i, file=f, section=sec, issue=issue, old=old, new=new, evidence=ev))


# ---- 2.1 ledger count --------------------------------------------------------------------------------------
add("C01a", "M", "5", "ledger event count (2.1)",
    "SHA-256 `ae287e05…`, 13 events.",
    "SHA-256 `ae287e05…`, **14 events**; hash chain verified (re-verified in Prompt 3A).",
    f"{CF}/coordinated_test_ledger.jsonl: 14 records, Ledger.verify_chain() = True")
add("C01b", "M", "5", "ledger table merged two events (2.1)",
    "| 13 | `external_completed` → `evaluation_completed` | 23:32:05 | 14 external rows; tb_olid, mendeley and boc all completed; `completion_status = complete` |",
    "| 13 | `external_completed` | 23:32:05 | 14 external rows; tb_olid, mendeley and boc all completed |\n"
    "| 14 | `evaluation_completed` | 23:32:05 | terminal event; `completion_status = complete`; `selected_unchanged` = B4cal / R9c / C3aug; 1,725.3 s |",
    "ledger events 13 (external_completed) and 14 (evaluation_completed) are separate records")

# ---- 2.2 roadmap -------------------------------------------------------------------------------------------
add("C02a", "M", "27", "roadmap (2.2)",
    "5. Authorise Finalisation Prompt 3 (handover and documentation) when ready. It has **not** been started.\n"
    "6. Django integration remains with the backend teammate. It has not been started, and no Git operations were performed.",
    "5. Remaining finalisation workflow (correction, Prompt 3A):\n"
    "   - **Prompt 3A**: reporting corrections, fresh-data audit and human-validation preparation (no model inference).\n"
    "   - **Prompt 3B**: analysis of genuine completed human annotations and the fresh-data evaluation (owner authorisation required).\n"
    "   - **Prompt 4**: consolidated documentation and portable integration handover.\n"
    "   - **Prompt 5**: GitHub preparation and owner-reviewed release.\n"
    "6. Django implementation belongs to another teammate and is outside this workflow. No Git operations were performed.",
    "owner instruction, Prompt 3A section 2.2")
add("C02b", "A", "10", "roadmap (2.2)",
    "5. Larger natural-spelling Bangla resources and richer Bangla normalisation dictionaries.",
    "5. Larger natural-spelling Bangla resources and richer Bangla normalisation dictionaries.\n\n"
    "## 11. Remaining finalisation workflow\n\n"
    "- **Prompt 3A**: reporting corrections, fresh-data audit and human-validation preparation.\n"
    "- **Prompt 3B**: analysis of genuine completed annotations and the fresh-data evaluation.\n"
    "- **Prompt 4**: consolidated documentation and portable integration handover.\n"
    "- **Prompt 5**: GitHub preparation and owner-reviewed release.\n"
    "- Django implementation belongs to another teammate and is outside this workflow.",
    "owner instruction, Prompt 3A section 2.2")

# ---- 2.3 statistical wording -------------------------------------------------------------------------------
add("C03a", "M", "1", "'essentially tied' (2.3)",
    "- The balanced S2 robustness summary R_bal is essentially tied: C3aug 0.6500 vs A+B 0.6481. The difference is +0.0019, p_Holm = 0.776. [Verified: P6, `CR/tables/T09`]",
    "- The balanced S2 robustness summary R_bal is numerically close: C3aug 0.6500 vs A+B 0.6481, a difference of +0.0019 (95% CI [−0.0100, 0.0143], p_Holm = 0.776). The interval is compatible with a small difference in either direction. The result is **not significant, and equivalence is not demonstrated** (no equivalence margin was predeclared). [Verified: P6, `CR/tables/T09`]",
    f"{CF}/comparisons_primary.csv P6")
add("C03b", "M", "1", "P3 interval wording (2.3)",
    "C3aug is numerically behind: −0.0130 [−0.0265, −0.0009]. The raw p is 0.037, but the result is **not significant after Holm correction** (p_Holm = 0.148), and the block-sensitivity interval includes 0.",
    "C3aug is numerically behind: −0.0130. Its ordinary 95% pair-cluster interval [−0.0265, −0.0009] excludes 0 and the raw p is 0.037, but that interval is **not adjusted for multiplicity**. The Holm-adjusted test is **not significant** (p_Holm = 0.148), and the block-sensitivity interval [−0.0311, 0.0035] includes 0.",
    f"{CF}/comparisons_primary.csv P3 (estimate -0.01298, CI -0.02653..-0.00088, block CI -0.03108..0.00350, p 0.037, p_holm 0.148)")
add("C03c", "M", "16", "P3 multiplicity note (2.3)",
    "- No primary result supports equivalence; no equivalence test was predeclared.",
    "- **P3** shows why the two columns must be read together: its ordinary 95% interval excludes 0, but that interval is not multiplicity-adjusted; the Holm-adjusted test (p_Holm 0.148) is not significant, so the primary-family conclusion is **inconclusive**.\n"
    "- No primary result supports equivalence; no equivalence test was predeclared. Numerical closeness (P1, P6) and non-significance are not evidence of equivalence.",
    f"{CF}/comparisons_primary.csv")
add("C03d", "A", "4", "'essentially tied' (2.3)",
    "4. **Overall perturbed performance is essentially tied.** R_bal is C3aug 0.650 vs A+B 0.648.",
    "4. **Overall perturbed performance is numerically close but equivalence is not shown.** R_bal is C3aug 0.650 vs A+B 0.648 (difference +0.002, 95% CI [−0.010, +0.014], Holm p = 0.78). The interval allows a small difference in either direction.",
    f"{CF}/comparisons_primary.csv P6")
add("C03e", "A", "7", "'perturbed performance tied' (2.3)",
    "perturbed performance tied, consistency much higher.",
    "perturbed performance numerically close (not shown equivalent), consistency higher.",
    f"{CF}/comparisons_primary.csv P6; consistency_metrics.csv")
add("C03f", "A", "3", "P3 interval wording (2.3)",
    "| P3: C3aug vs A+B, balanced ML-F1 | −0.013 | [−0.027, −0.001] | 0.15 | not significant after correction |",
    "| P3: C3aug vs A+B, balanced ML-F1 | −0.013 | [−0.027, −0.001] (not multiplicity-adjusted) | 0.15 | not significant after correction; inconclusive |",
    f"{CF}/comparisons_primary.csv P3")

# ---- 2.4 robustness wording ----------------------------------------------------------------------------------
add("C04a", "M", "11", "monotonic severity claim and S2 range (2.4)",
    "[Interpretation] At moderate severity (S2), synthetic spelling variation costs between 0.4 and 3.8 ML-F1 points and flips 2–6% of binary decisions. Damage grows with severity. C3aug degrades less",
    "[Interpretation] For the four selected system-script combinations at moderate severity (S2), synthetic spelling variation costs between 0.4 and 3.8 ML-F1 points and flips 2–6% of binary decisions (alternatives range up to 4.2 points, e.g. R9 on Banglish SYN-S2). Degradation **generally increases with severity** but is not monotonic in every condition (see the cases listed above). C3aug degrades less",
    f"{CF}/robustness_metrics.csv: S2 ML degradation over all non-insufficient SYN/TYP-S2 rows ranges -0.002 to 0.0415")
add("C04b", "M", "11", "non-monotonic cases not listed (2.4)",
    "- C3aug Bangla TYP: 0.008 → 0.028 → 0.023.",
    "- C3aug Bangla TYP: 0.008 → 0.028 → 0.023 (**S3 is lower than S2**; the same non-monotonic pattern occurs for the B2b_aug Bangla TYP condition, 0.007 → 0.020 → 0.019, and, among Model A references, for B3aug Banglish SYN, 0.003 → −0.002 → 0.015).",
    f"{CF}/robustness_metrics.csv (checked all SYN/TYP S1<S2<S3 sequences: 6 of the ML/binary sequences are non-monotonic)")
add("C04c", "A", "4", "monotonic severity claim (2.4)",
    "   - At moderate severity (S2), category F1 falls by 0.4–3.8 points and 2–6% of toxic/non-toxic decisions flip.\n   - At the highest severity the damage roughly doubles; R9c loses 8.5 points under TYP-S3.",
    "   - For the four selected system-script combinations at moderate severity (S2), category F1 falls by 0.4–3.8 points and 2–6% of toxic/non-toxic decisions flip.\n   - Damage **generally increases with severity** but not in every condition: for example, C3aug on Bangla typing noise drops 2.8 points at S2 but 2.3 points at S3. At the highest severity the largest drop is R9c under TYP-S3 (8.5 points).",
    f"{CF}/robustness_metrics.csv")
add("C04d", "A", "7", "monotonic severity claim (2.4)",
    "Moderate synthetic variation costs 0.4–3.8 category-F1 points and flips 2–6% of decisions. Damage grows with severity.",
    "For the selected systems, moderate (S2) synthetic variation costs 0.4–3.8 category-F1 points and flips 2–6% of decisions. Damage generally increases with severity, though not in every condition.",
    f"{CF}/robustness_metrics.csv")
add("C04e", "A", "4", "terminology (2.7): ZWJ effect restricted to named systems",
    "Inserting zero-width joiners hurt the XLM-R models slightly (up to 2.2 points) but did not affect R9c.",
    "Inserting zero-width joiners reduced ML-F1 for R9 (2.2 points), F5c (1.3), B2b_aug (1.1), C4 (0.9) and C3aug (0.5) but did not change R9c.",
    f"{CF}/robustness_metrics.csv FMT-insert_zwj (B2b_aug is a classical model, so the earlier 'XLM-R models' phrasing was inaccurate)")

add("C04f", "M", "11", "ZWJ list omitted C4 (2.7)",
    "- **ZWJ insertion** reduces ML-F1 by 0.022 for R9, 0.013 for F5c, 0.011 for B2b_aug and 0.005 for C3aug. R9c is unaffected.",
    "- **ZWJ insertion** reduces ML-F1 by 0.022 for R9, 0.013 for F5c, 0.011 for B2b_aug, 0.009 for C4 and 0.005 for C3aug. R9c is unaffected.",
    f"{CF}/robustness_metrics.csv FMT-insert_zwj")

# ---- 2.5 licensing / deployment ------------------------------------------------------------------------------
add("C05a", "M", "9", "licence wording (2.5)",
    "   - C3aug is one classical model with a 19 MiB bundle, about 3 ms per call, and no non-commercial weights.\n   - The specialist pair needs a router plus two models, and R9c's weights are non-commercial (CC BY-NC-SA).",
    "   - C3aug is one classical model with a 19 MiB bundle and a documented export latency of about 3 ms per call. It contains no non-commercial neural weights, but **no complete licensing audit has been performed** (see section 20).\n   - The specialist pair needs a router plus two models, and R9c's BanglaBERT-based weights are restricted to non-commercial use (CC BY-NC-SA 4.0).",
    "reports/MODEL_B_PHASE_2_REPORT.md (licence notes); reports/MODEL_C_PHASE_2_REPORT.md")
add("C05b", "M", "20", "licence table cell (2.5)",
    "| **Model C `modelC_v1` (C3aug)** |", "| **Model C `modelC_v1` (C3aug)** |", "")  # placeholder replaced below
C.pop()
add("C05b", "M", "20", "licence table cell (2.5)",
    "| none (MIT/BSD components) | `MODEL_C_PHASE_2_REPORT.md` |",
    "| no neural weights; component and dependency licences not audited here | `MODEL_C_PHASE_2_REPORT.md` |",
    "reports/MODEL_C_PHASE_2_REPORT.md")
add("C05c", "M", "20", "licence table cell (2.5)",
    "| RSS increase ~0.20 GB | none | same |",
    "| RSS increase ~0.20 GB | no third-party model weights; dependency licences not audited here | same |",
    "reports/MODEL_B_PHASE_2_REPORT.md")
add("C05d", "M", "20", "licence and deployment interpretation (2.5)",
    "- A unified C3aug deployment is about 7× faster per call than R9c, about 20× smaller on disk, and carries no non-commercial restriction.\n- The specialist pair needs a router plus two models, but makes only one call per comment.",
    "- On the documented export measurements, C3aug is about 7× faster per call than R9c and about 20× smaller on disk (sizes were reported as MB and MiB in different documents, so the ratio is approximate).\n"
    "- **Licensing must be separated into four questions, and only part of the first has been examined:**\n"
    "  1. *Model-weight licensing* (documented): R9c's BanglaBERT-derived weights are CC BY-NC-SA 4.0, i.e. non-commercial academic use only; C3aug and B4cal contain no third-party neural weights.\n"
    "  2. *Dataset licensing*: the ToxiScan corpus is CC BY 4.0 (Mendeley 10.17632/23dp3t88vk.1); external datasets carry their own licences (TB-OLID AGPL-3.0). No audit of how dataset licences propagate to trained models or derived artifacts has been done.\n"
    "  3. *Dependency licensing*: Python packages and any normaliser resources used at inference have **not** been audited in this evaluation.\n"
    "  4. *Use*: the models are suitable for academic demonstration. Potential commercial deployment would need a separate licensing review and the safety validation that is still pending.\n"
    "- The specialist pair needs a router plus two models, but makes only one call per comment.",
    "licence facts from reports/MODEL_B_PHASE_2_REPORT.md and reports/PHASE_3_REPORT.md; no licence audit executed")
add("C05e", "A", "8", "licence table row (2.5)",
    "| Licence | R9c weights **non-commercial** (CC BY-NC-SA 4.0) | no non-commercial weights |",
    "| Model-weight licence (documented; dataset and dependency licences not audited) | R9c weights **non-commercial** (CC BY-NC-SA 4.0); B4cal has no third-party weights | no third-party neural weights |",
    "reports/MODEL_B_PHASE_2_REPORT.md")
add("C05f", "A", "8", "licence-unrestricted claim (2.5)",
    "- **C3aug** suits a lightweight, consistent, licence-unrestricted deployment, at the cost of about 3.6 Bangla points.",
    "- **C3aug** suits a lightweight and more script-consistent deployment, at the cost of about 3.6 Bangla points. It has no non-commercial neural weights, but that does not make a deployment licence-unrestricted: dataset and dependency licences have not been audited, and commercial use would need a separate review.",
    "owner review, Prompt 3A 2.5")

# ---- 2.6 resource measurement --------------------------------------------------------------------------------
add("C06a", "M", "20", "export latency vs execution runtime (2.6)",
    "**Run time in this evaluation (CPU fp32, batch scoring of all conditions).** R9 749.7 s; F5c 447.7 s; R9c 345.0 s; C3aug 13.4 s; C4 12.4 s; B2b_aug 7.6 s.",
    "**Run time in this evaluation (CPU fp32, batch scoring of the whole benchmark: clean plus all perturbation conditions).** R9 749.7 s; F5c 447.7 s; R9c 345.0 s; C3aug 13.4 s; C4 12.4 s; B2b_aug 7.6 s. These are wall-clock stage times from the ledger. They are **not comparable** with the export single-comment latencies in the table above (different workload, batching and sessions), and **the evaluator process's own CPU and memory measurements are unavailable** (deviation DEV-P2R2-1); none were estimated or reconstructed.",
    f"{CF}/coordinated_run.json timing_s; deviation DEV-P2R2-1")

# ---- 2.7 consistency / terminology ---------------------------------------------------------------------------
add("C07a", "M", "1", "BOC exclusion arithmetic wording (2.7)",
    "- **BOC** (Bangla; 43,611 rows after removing 344 development overlaps and 47 newly found held-out overlaps):",
    "- **BOC** (Bangla; 44,001 original rows, 344 development overlaps and 47 newly detected held-out overlaps, of which 1 row is in both sets, so 390 unique exclusions; 43,611 rows evaluated):",
    f"{CF}/external_summary.json overlap.boc (n_total 44001, n_dev 344, n_heldout 47, n_excluded 390); recomputed union of ext_id flags: held-out 47, dev 344, both 1, union 390, 44,001-390 = 43,611")
add("C07b", "M", "18", "BOC table clarity + licence (2.7)",
    "| 344 dev + **47 held-out** (3 exact, 32 normalised, 44 near-duplicate; categories overlap) → 390 unique | 43,611 | not restated in the evaluation outputs; see Model B Phase 2 external documentation |",
    "| 344 dev + **47 held-out**; 1 row is in both, so **390 unique** (44,001 − 390 = 43,611). Held-out match types: 3 exact, 32 normalised, 44 near-duplicate (categories overlap; 47 rows have any match) | 43,611 | CC BY 4.0 as documented in the Model B external loader (`src/toxiscan/model_b/phase2/external.py`); not restated in the evaluation outputs |",
    f"{CF}/external_boc_heldout_overlap.csv; artifacts/model_b/phase2/external/overlap_boc.csv")
add("C07c", "A", "8", "terminology: F1 is not accuracy (2.7)",
    "| Bangla category accuracy | **higher** (R9c 0.699) | 0.664 |\n| Banglish category accuracy | 0.653 | 0.663 (not significantly different) |",
    "| Bangla category F1 (ML macro-F1) | **higher** (R9c 0.699) | 0.664 |\n| Banglish category F1 (ML macro-F1) | 0.653 | 0.663 (not significantly different) |",
    "metric is multi-label macro-F1, not accuracy")
add("C07d", "A", "4", "terminology: 'category F1 falls' wording kept; no change", "", "", "")
C.pop()


def main() -> int:
    texts = {"M": M.read_text(encoding="utf-8"), "A": A.read_text(encoding="utf-8")}
    for c in C:
        t = texts[c["file"]]
        n = t.count(c["old"])
        if n != 1:
            print(f"ABORT: {c['id']} old text occurs {n} times", file=sys.stderr)
            return 1
        texts[c["file"]] = t.replace(c["old"], c["new"])
    # status banner (both reports) recording the correction
    note_m = ("> **Revision 2 (2026-12-15, Prompt 3A):** reporting corrections applied (ledger count, wording of statistical, robustness, "
              "licensing and resource statements, BOC arithmetic, roadmap). **No numerical result and no sealed evaluation artifact was changed.** "
              "The previous version is preserved in `artifacts/finalisation/human_validation/preparation/report_history/`; "
              "see `artifacts/finalisation/human_validation/preparation/REPORTING_CORRECTIONS_LOG.md`.\n\n")
    for k in ("M", "A"):
        t = texts[k]
        marker = "\n---\n"
        i = t.index(marker)
        texts[k] = t[:i] + "\n" + note_m.rstrip("\n") + "\n" + t[i:]
    M.write_text(texts["M"], encoding="utf-8")
    A.write_text(texts["A"], encoding="utf-8")
    OUT.write_text(json.dumps(C, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"applied {len(C)} corrections")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
