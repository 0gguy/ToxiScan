"""Prompt 3A section 2.7 addendum: three further wording corrections found during the consistency read of the two reports
(equivalence implied by 'parity'; 'independent' external datasets). Appends to preparation/report_corrections.json. No numbers change."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "reports/COORDINATED_FINAL_EVALUATION_REPORT.md"; A = ROOT / "reports/ABC_FINAL_COMPARATIVE_ANALYSIS.md"
OUT = ROOT / "artifacts/finalisation/human_validation/preparation/report_corrections.json"
CF = "artifacts/finalisation/coordinated_final"
C = [
 dict(id="C08a", file="M", section="21", issue="'parity' implies equivalence (2.3/2.7)",
      old="Treat R9's held-out lead, and C4's parity with C3aug, as **future research questions**.",
      new="Treat R9's numerical held-out lead, and C4's numerical closeness to C3aug (D1 interval includes 0; equivalence is not demonstrated), as **future research questions**.",
      evidence=f"{CF}/comparisons_descriptive.csv D1 (+0.0031 [-0.0046, 0.0116])"),
 dict(id="C08b", file="M", section="18", issue="'independent' external dataset status (2.7)",
      old="| TB-OLID | Banglish | eligible (independent) |",
      new="| TB-OLID | Banglish | eligible under the frozen plan (labelled independent there; independence rests on surface-overlap screening only) |",
      evidence="artifacts/finalisation/pretest/configs/external_overlap_plan.json"),
 dict(id="C08c", file="A", section="6", issue="'independent' external dataset status (2.7)",
      old="| BOC (43,611 comments) | Bangla | independent; overlaps removed (344 development + 47 newly found held-out) |",
      new="| BOC (43,611 comments) | Bangla | separate public dataset, eligible under the frozen plan; overlaps removed (344 development + 47 newly found held-out, 1 row in both = 390 unique) |",
      evidence=f"{CF}/external_summary.json"),
 dict(id="C08d", file="A", section="6", issue="'independent' external dataset status (2.7)",
      old="| TB-OLID (4,995) | Banglish | independent; different \"offensive\" definition |",
      new="| TB-OLID (4,995) | Banglish | separate public dataset, eligible under the frozen plan (independence beyond overlap screening not established); different \"offensive\" definition |",
      evidence="artifacts/finalisation/pretest/configs/external_overlap_plan.json"),
]
t = {"M": M.read_text(encoding="utf-8"), "A": A.read_text(encoding="utf-8")}
for c in C:
    if t[c["file"]].count(c["old"]) != 1:
        print("ABORT", c["id"], t[c["file"]].count(c["old"])); sys.exit(1)
    t[c["file"]] = t[c["file"]].replace(c["old"], c["new"])
M.write_text(t["M"], encoding="utf-8"); A.write_text(t["A"], encoding="utf-8")
prev = json.loads(OUT.read_text(encoding="utf-8")); OUT.write_text(json.dumps(prev + C, indent=1, ensure_ascii=False), encoding="utf-8")
print("applied", len(C), "total", len(prev) + len(C))
