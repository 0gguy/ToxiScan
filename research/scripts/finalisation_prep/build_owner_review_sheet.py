"""Simplified revision: ONE compact owner-review sheet for script flags, privacy holds and low-confidence name flags (overlaps merged).
Decision cells are left EMPTY; nothing is included, rewritten or decided automatically. Contains raw comments: owner only."""
import sys
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_common as P
PREP, ADMIN = P.PREP, P.PREP / "ADMIN_PRIVATE"
m = pd.read_csv(ADMIN / "fresh_pool_master_PRIVATE.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
script = m.script_status == "NEEDS_HUMAN_SCRIPT_CHECK"
priv = m.privacy_hold_from_reviewers.str.lower() == "true"
name = m.possible_name_tokens.astype(int) > 0
g = m[script | priv | name].copy()
flags = lambda r: "; ".join(x for x, c in (("SCRIPT", r.script_status == "NEEDS_HUMAN_SCRIPT_CHECK"), ("PRIVACY-HELD", r.privacy_hold_from_reviewers.lower() == "true"), ("NAME-TOKEN(low confidence)", int(r.possible_name_tokens) > 0)) if c)
df = pd.DataFrame({"comment_id": g.comment_id, "pool": g.pool, "flags": [flags(r) for r in g.itertuples()],
                   "why_flagged": [("script: " + r.script_reason if r.script_status == "NEEDS_HUMAN_SCRIPT_CHECK" else "") + (" | collector: " + r.collector_audit_notes.split(";")[-1].strip() if r.privacy_hold_from_reviewers.lower() == "true" else "") for r in g.itertuples()],
                   "comment_text_OWNER_ONLY": g.text})
inputs = ["script_decision", "privacy_decision", "redacted_text", "owner_notes"]
for c in inputs: df[c] = None
wb = Workbook(); ws = wb.active; ws.title = "Instructions"
for i, t in enumerate(["OWNER REVIEW: script flags, privacy holds and name flags (one row per comment; overlapping flags merged). Contains raw comments: do not share.",
  "Fill only the shaded cells. BLANK = no decision (nothing is changed).",
  "script_decision: leave blank = let the three annotators confirm the script in `script_check` (default). `exclude` = remove the comment from the pool.",
  "privacy_decision: PRIVACY-HELD rows (C028, C039, C040) stay OUT of reviewer files unless you choose `include` or `redact` (then paste the exact replacement text in redacted_text). `exclude` removes them. For NAME-TOKEN rows blank = keep as is; choose `redact`/`exclude` only if you judge a private person is identifiable.",
  "Offensive wording is part of the task and must not be removed for that reason. Save as OWNER_SCRIPT_PRIVACY_REVIEW.xlsx (same folder), then regenerate with build_annotation_workbooks.py BEFORE annotation starts."], 1):
    P.put_text(ws, i, 1, t, bold=(i == 1))
ws.column_dimensions["A"].width = 170
ws = wb.create_sheet("Review")
P.write_table(ws, df, widths={"comment_text_OWNER_ONLY": 70, "why_flagged": 60, "flags": 30, "redacted_text": 50, "owner_notes": 30}, input_cols=inputs)
n = len(df); hdr = list(df.columns)
from openpyxl.utils import get_column_letter as L
for col, lst in (("script_decision", '"exclude"'), ("privacy_decision", '"include,exclude,redact"')):
    d = DataValidation(type="list", formula1=lst, allow_blank=True); ws.add_data_validation(d); d.add(f"{L(hdr.index(col)+1)}2:{L(hdr.index(col)+1)}{n+1}")
wb.save(PREP / "OWNER_SCRIPT_PRIVACY_REVIEW.xlsx")
print(n, "rows;", "script", int(script.sum()), "privacy", int(priv.sum()), "name", int(name.sum()), "union", n)
