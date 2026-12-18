"""Prompt 3A sections 5, 6, 8: codebooks (EN + BN) and the three blinded, independent reviewer workbooks.

Deterministic: identical inputs + seeds -> identical files. NO judgement field is populated; a blank cell means "not annotated".
Reviewer files contain ONLY: item_no, comment_id, comment_text, reviewer_id and the empty annotation columns. They never contain
model outputs, collector labels, topic, platform, source links, collector identity, audit notes, other reviewers' answers or the
perturbation/synthetic information. Privacy-held comments are excluded unless the owner records a decision in
ADMIN_PRIVATE/pool_resolutions.csv (include / exclude / redact with replacement text; every redaction is logged).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codebook_content as CB  # noqa: E402
import prep_common as P  # noqa: E402

PREP, ADMIN = P.PREP, P.PREP / "ADMIN_PRIVATE"
REVIEWERS = {"R1": 1, "R2": 2, "R3": 3}
SEEDS = {r: P.SEED_ROOT + 1000 * k for r, k in REVIEWERS.items()}
LABELS = P.load_labels_authoritative()
assert LABELS == list(CB.CATS.keys()), "codebook categories must match label_definitions.json in name and order"
ANN_COLS = ["script_check", "binary_label"] + LABELS + ["uncertain", "uncertainty_reason", "context_needed", "skip_comment", "reviewer_notes"]


def codebooks() -> None:
    en = ["# Annotation codebook (English) - ToxiScan fresh-data validation",
          "",
          "**Status: PROPOSED for owner approval. Version 1.0 (2026-12-15). Nothing here has been annotated.**",
          "",
          "> **Content warning.** Comments can be abusive, obscene, hateful, sexual or violent. You may skip any comment (`skip_comment` = yes) and stop at any time.",
          "",
          "## 0. What this guide is",
          "- The nine categories, their names and their ORDER are exactly the project's (`artifacts/data/label_definitions.json`): " + ", ".join(LABELS) + ".",
          "- The one-line *project definition* of each category is the project's own operational definition (`artifacts/phase3/fresh_data/ANNOTATION_GUIDELINES.md`). The original dataset (Mendeley 10.17632/23dp3t88vk.1) describes the types by name only.",
          "- Everything else (inclusion, exclusion, boundaries, examples) is **PROPOSED annotation guidance written for this study**. It is not the dataset authors' text and does not create a new label ontology.",
          "- **Illustrative examples are invented for this guide.** They are not from any dataset, are never part of the fresh evaluation data, and must not be copied into any annotation file.",
          "- Annotators are project teammates (and collectors). They are not independent external experts and may remember their own collected comments. Annotate each comment on its own merits.",
          "",
          "## 1. General rules"]
    for i, (h, t) in enumerate(CB.GENERAL_EN, 1):
        en.append(f"{i}. **{h}** {t}")
    en += ["", "## 2. How to record uncertainty",
           "- `uncertain` = yes when you are not confident that another careful annotator would reach the same answer. Choose a reason in `uncertainty_reason`: " + ", ".join(f"`{r}`" for r in CB.UNCERTAINTY_REASONS) + ".",
           "- `context_needed` = yes when the comment depends on a missing video/post/earlier comment.",
           "- Still give your best answer. Uncertain items are **never relabelled by the coordinator**: all three raw votes are kept; uncertain flags are used later for a sensitivity analysis and to prioritise adjudication (see the evaluation protocol).",
           "", "## 3. The nine categories (in project order)"]
    for k, c in CB.CATS.items():
        en += ["", f"### {k}", f"- **Project definition:** {c['project_definition']}.",
               "- **Include (PROPOSED):** " + " ".join(c["include_en"]),
               "- **Do not include (PROPOSED):** " + " ".join(c["exclude_en"]),
               "- **Boundaries (PROPOSED):** " + c["boundary_en"],
               "- **Illustrative examples (INVENTED, never dataset items):**"]
        for t, lang, note in c["examples"]:
            en.append(f"  - [{lang}] \"{t}\" -> {note}")
    (PREP / "ANNOTATION_CODEBOOK_ENGLISH.md").write_text("\n".join(en) + "\n", encoding="utf-8")

    bn = ["# অ্যানোটেশন গাইড (বাংলা) - ToxiScan নতুন-ডেটা যাচাই", "",
          "**অবস্থা: মালিকের অনুমোদনের জন্য প্রস্তাবিত (PROPOSED)। সংস্করণ ১.০ (২০২৬-১২-১৫)। এখানে কোনো মন্তব্য এখনো লেবেল করা হয়নি।**", "",
          "> **সতর্কতা।** মন্তব্যে গালাগাল, অশ্লীল, ঘৃণা, যৌন বা সহিংস কথা থাকতে পারে। যেকোনো মন্তব্য এড়িয়ে যেতে পারেন (`skip_comment` = yes) এবং যেকোনো সময় থামতে পারেন।", "",
          "## ০. এই গাইড সম্পর্কে",
          "- নয়টি ক্যাটাগরির নাম ও **ক্রম** প্রকল্পের মূল তালিকা (`artifacts/data/label_definitions.json`) অনুযায়ী: " + ", ".join(LABELS) + "। কলামের নাম সবসময় ইংরেজিতেই থাকবে।",
          "- প্রতিটি ক্যাটাগরির এক লাইনের *প্রকল্প-সংজ্ঞা* প্রকল্পের নিজস্ব কর্মসংজ্ঞা থেকে নেওয়া (ইংরেজি আসল লাইনটি ইংরেজি গাইডে আছে)। মূল ডেটাসেটে ধরনগুলোর শুধু নাম দেওয়া আছে।",
          "- বাকি সব (কী ধরবেন, কী ধরবেন না, সীমারেখা, উদাহরণ) এই গবেষণার জন্য **প্রস্তাবিত নির্দেশনা**। এটি ডেটাসেট-লেখকদের লেখা নয় এবং নতুন কোনো লেবেল-কাঠামো তৈরি করে না।",
          "- **উদাহরণগুলো এই গাইডের জন্য বানানো।** এগুলো কোনো ডেটাসেটের অংশ নয়, নতুন মূল্যায়ন-ডেটায় কখনো যাবে না, এবং কোনো অ্যানোটেশন ফাইলে কপি করা যাবে না।",
          "- আপনারা প্রকল্পের সদস্য (ও সংগ্রাহক)—স্বাধীন বাইরের বিশেষজ্ঞ নন, এবং নিজের সংগ্রহ করা মন্তব্য মনে থাকতে পারে। তবু প্রতিটি মন্তব্য নিজের বিচারে করুন।", "",
          "## ১. সাধারণ নিয়ম"]
    for i, (h, t) in enumerate(CB.GENERAL_BN, 1):
        bn.append(f"{i}. **{h}** {t}")
    bn += ["", "## ২. অনিশ্চয়তা কীভাবে লিখবেন",
           "- আরেকজন সতর্ক অ্যানোটেটর একই উত্তর দেবেন—এ ব্যাপারে নিশ্চিত না হলে `uncertain` = yes দিন এবং `uncertainty_reason` থেকে কারণ বাছুন: " + ", ".join(f"`{r}`" for r in CB.UNCERTAINTY_REASONS) + "।",
           "- ভিডিও/পোস্ট/আগের মন্তব্যের অভাবে অর্থ বোঝা না গেলে `context_needed` = yes।",
           "- তবুও আপনার সেরা উত্তরটি দিন। সংগ্রাহক/সমন্বয়কারী অনিশ্চিত আইটেমের লেবেল **নিজে বদলাবেন না**; তিনজনের সব ভোট সংরক্ষিত থাকবে।",
           "", "## ৩. নয়টি ক্যাটাগরি (প্রকল্পের ক্রমে)"]
    for k, c in CB.CATS.items():
        bn += ["", f"### {k} ({c['bn']})", f"- **প্রকল্প-সংজ্ঞা:** {c['bn_def']}  (ইংরেজি আসল: *{c['project_definition']}*)",
               "- **কী ধরবেন (প্রস্তাবিত):** " + " ".join(c["include_bn"]),
               "- **কী ধরবেন না (প্রস্তাবিত):** " + " ".join(c["exclude_bn"]),
               "- **সীমারেখা (প্রস্তাবিত):** " + c["boundary_bn"],
               "- **উদাহরণ (বানানো, ডেটাসেটের নয়):**"]
        for t, lang, note in c["examples"]:
            bn.append(f"  - [{lang}] \"{t}\" → {note}")
    (PREP / "ANNOTATION_CODEBOOK_BANGLA.md").write_text("\n".join(bn) + "\n", encoding="utf-8")


def instructions_sheet(ws, reviewer: str, n_items: int) -> None:
    lines = [
        (f"FRESH-DATA ANNOTATION WORKBOOK - reviewer {reviewer}", True),
        ("STATUS: PROVISIONAL. Eligibility of individual comments is still being confirmed; annotate everything shown. Nothing here is a result.", True),
        ("CONTENT WARNING: comments may contain abuse, obscenity, hate, sexual content or violence. You may skip any comment (write yes in skip_comment) and stop at any time.", True),
        ("", False),
        ("1. Open only YOUR workbook (this one). Work alone, without discussing with anyone, and WITHOUT any AI tool. Do not look at other people's files or at any model output.", False),
        ("2. Go to the sheet `Annotation`. Read each comment in `comment_text` and fill ONLY the shaded cells. Never edit item_no, comment_id, comment_text or reviewer_id (they are locked).", False),
        ("3. A BLANK cell means NOT ANNOTATED. It never means non-toxic and it is never counted as 0. If a comment is non-toxic, write 0 in binary_label and 0 in all nine category columns. A category counts only if it has a value; a category vote needs at least two reviewers to give a value before a label can be formed.", False),
        ("3b. script_check (do this for every comment): `expected_script` tells you which kind of comment this should be. yes = it is written that way (Banglish = romanised Bangla in Latin letters; Native Bangla = Bengali script; Mixed-script = real Bengali AND real Latin-letter words in the same comment; a lone name, acronym, number, emoji or link does not count). no = it is not (e.g. English-only text). unsure = cannot tell. Do not rewrite or translate anything. Your answers decide eligibility later.", False),
        ("4. binary_label: 1 = toxic overall, 0 = not toxic. Category columns (in the project order): 1 = this type applies, 0 = it does not. A toxic comment may have several categories.", False),
        ("5. Project rule: if ANY category is 1 then binary_label must be 1; if binary_label is 0 all nine categories must be 0. If you think a comment is toxic but no category fits: binary_label = 1, all categories 0, uncertain = yes, and explain in reviewer_notes.", False),
        ("6. uncertain = yes when you are not confident another careful annotator would agree; choose uncertainty_reason from the list. context_needed = yes when a missing video/post/earlier comment is needed to understand it. Do not invent context.", False),
        ("7. Mentioning religion, politics, race, identity or sexual topics is NOT automatically toxic. Criticism and disagreement are not toxic. See the `Categories` sheet and ANNOTATION_CODEBOOK_ENGLISH.md / ANNOTATION_CODEBOOK_BANGLA.md.", False),
        ("8. Notes are optional: write nothing for straightforward decisions. Do not correct, translate or rewrite any comment. If you see personal information (phone number, e-mail, address, profile name of a private person), write it in reviewer_notes (describe it, do not copy it) and tell the coordinator.", False),
        (f"9. This workbook has {n_items} comments. Your row order is randomised independently of the other reviewers. Save the file with the same name plus your initials, e.g. FRESH_ANNOTATION_{reviewer}_DONE.xlsx, and return it to the coordinator. Do not send it to anyone else.", False),
        ("10. Independence note: reviewers are project teammates and also collectors; they are not independent external experts and may remember their own collected comments. This is documented as a limitation. Please annotate every comment on its own merits.", False),
        ("11. Annotations are used only for validation. No model prediction or earlier label is shown to you.", False),
    ]
    for i, (t, b) in enumerate(lines, 1):
        P.put_text(ws, i, 1, t, bold=b)
    ws.column_dimensions["A"].width = 170


def categories_sheet(ws) -> None:
    hdr = ["category (column name)", "Bangla name", "project definition (English, verbatim)", "Bangla definition", "include (PROPOSED)", "do not include (PROPOSED)"]
    for j, h in enumerate(hdr, 1):
        P.put_text(ws, 1, j, h, bold=True, fill="D9E1F2")
    for i, (k, c) in enumerate(CB.CATS.items(), 2):
        for j, v in enumerate([k, c["bn"], c["project_definition"], c["bn_def"], " ".join(c["include_en"]), " ".join(c["exclude_en"])], 1):
            P.put_text(ws, i, j, v)
    for j, w in enumerate([24, 22, 45, 45, 60, 60], 1):
        ws.column_dimensions[get_column_letter(j)].width = w


def dv(ws, col_idx, formula, n, title, prompt):
    d = DataValidation(type="list", formula1=formula, allow_blank=True, showErrorMessage=True, errorTitle="Invalid value",
                       error="Please choose a value from the list (or leave blank).", showInputMessage=True, promptTitle=title, prompt=prompt)
    ws.add_data_validation(d)
    L = get_column_letter(col_idx)
    d.add(f"{L}2:{L}{n + 1}")


def build_reviewer(reviewer: str, pool_df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEEDS[reviewer])
    order = rng.permutation(len(pool_df))
    df = pool_df.iloc[order].reset_index(drop=True)
    df.insert(0, "item_no", np.arange(1, len(df) + 1))
    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    instructions_sheet(ws, reviewer, len(df))
    categories_sheet(wb.create_sheet("Categories"))
    ws = wb.create_sheet("Annotation")
    cols = ["item_no", "comment_id", "expected_script", "comment_text", "reviewer_id"] + ANN_COLS
    EXP = {"banglish": "Banglish", "bangla": "Native Bangla", "mixed": "Mixed-script"}
    base = pd.DataFrame({"item_no": df.item_no, "comment_id": df.comment_id, "expected_script": df.pool.map(EXP), "comment_text": df.text, "reviewer_id": reviewer})
    for c in ANN_COLS:
        base[c] = None
    widths = {"expected_script": 15, "script_check": 13, "comment_text": 80, "reviewer_notes": 45, "uncertainty_reason": 26, "item_no": 8, "comment_id": 11, "reviewer_id": 11}
    for c in LABELS:
        widths[c] = 12
    P.write_table(ws, base[cols], widths=widths, input_cols=ANN_COLS)
    n = len(df)
    hdr = cols
    for c in ["binary_label"] + LABELS:
        dv(ws, hdr.index(c) + 1, '"1,0"', n, c, "1 = yes / applies, 0 = no / does not apply. Leave blank = NOT annotated.")
    dv(ws, hdr.index("script_check") + 1, '"yes,no,unsure"', n, "script_check", "yes = written in the expected script style; no; unsure")
    dv(ws, hdr.index("uncertain") + 1, '"yes,no"', n, "uncertain", "yes = not confident another careful annotator would agree")
    dv(ws, hdr.index("context_needed") + 1, '"yes,no"', n, "context_needed", "yes = missing context needed")
    dv(ws, hdr.index("skip_comment") + 1, '"yes"', n, "skip_comment", "yes = I skipped this comment")
    dv(ws, hdr.index("uncertainty_reason") + 1, '"' + ",".join(CB.UNCERTAINTY_REASONS) + '"', n, "uncertainty_reason", "choose the main reason")
    ws.protection.sheet = True
    ws.protection.formatColumns = False
    ws.protection.formatRows = False
    ws.protection.autoFilter = False
    ws.protection.sort = False
    for r in range(2, n + 2):
        for c in ANN_COLS:
            ws.cell(row=r, column=hdr.index(c) + 1).protection = Protection(locked=False)
    wb.properties.creator = "ToxiScan preparation"
    wb.properties.title = f"Fresh annotation {reviewer}"
    wb.save(PREP / f"FRESH_ANNOTATION_{reviewer}.xlsx")
    return df[["item_no", "comment_id"]].assign(reviewer=reviewer, seed=SEEDS[reviewer])


def main() -> int:
    codebooks()
    master = pd.read_csv(ADMIN / "fresh_pool_master_PRIVATE.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    for c in ("include_in_reviewer_workbooks_by_default", "privacy_hold_from_reviewers"):
        master[c] = master[c].str.lower() == "true"
    own = PREP / "OWNER_SCRIPT_PRIVACY_REVIEW.xlsx"
    res = pd.DataFrame(columns=["comment_id", "decision", "redacted_text", "reason", "decided_by", "date"])
    if own.exists():
        from openpyxl import load_workbook
        rows = list(load_workbook(own)["Review"].iter_rows(values_only=True))
        o = pd.DataFrame(rows[1:], columns=list(rows[0])).fillna("")
        recs = []
        for r in o.itertuples():
            if r.script_decision == "exclude":
                recs.append(dict(comment_id=r.comment_id, decision="exclude", redacted_text="", reason="owner script decision", decided_by="owner", date=""))
            elif r.privacy_decision in ("include", "exclude", "redact"):
                recs.append(dict(comment_id=r.comment_id, decision=r.privacy_decision, redacted_text=r.redacted_text, reason="owner privacy decision", decided_by="owner", date=""))
        res = pd.DataFrame(recs, columns=res.columns)
    held = master[master.privacy_hold_from_reviewers]
    pd.DataFrame({"comment_id": held.comment_id, "pool": held.pool, "why_held": "possible private-person identification flagged by the collector (or automatic hard privacy flag)",
                  "decision(include/exclude/redact)": "", "redacted_text(if redact)": "", "reason": "", "decided_by": "", "date": ""}).to_csv(
        ADMIN / "pool_resolutions_TEMPLATE.csv", index=False, encoding="utf-8-sig")
    inc = master[master.include_in_reviewer_workbooks_by_default].copy()
    redaction_log = []
    for _, r in res.iterrows():
        m = master.comment_id == r.comment_id
        if not m.any():
            raise SystemExit(f"resolution for unknown id {r.comment_id}")
        if r.decision == "exclude":
            inc = inc[inc.comment_id != r.comment_id]
        elif r.decision in ("include", "redact"):
            row = master[m].copy()
            if r.decision == "redact":
                redaction_log.append(dict(comment_id=r.comment_id, original_sha256=__import__("hashlib").sha256(row.text.iloc[0].encode()).hexdigest(),
                                          redacted_text_sha256=__import__("hashlib").sha256(r.redacted_text.encode()).hexdigest(), reason=r.reason,
                                          decided_by=r.decided_by, date=r.date, could_affect_toxicity_interpretation="TO BE ASSESSED BY OWNER"))
                row["text"] = r.redacted_text
            inc = pd.concat([inc[inc.comment_id != r.comment_id], row])
    inc = inc.sort_values(["pool", "pool_order"], key=lambda s: s.map({"banglish": 0, "bangla": 1, "mixed": 2}) if s.name == "pool" else s.astype(int)).reset_index(drop=True)
    pd.DataFrame(redaction_log, columns=["comment_id", "original_sha256", "redacted_text_sha256", "reason", "decided_by", "date", "could_affect_toxicity_interpretation"]).to_csv(
        ADMIN / "redaction_log.csv", index=False, encoding="utf-8-sig")
    maps = [build_reviewer(r, inc[["comment_id", "text", "pool"]].reset_index(drop=True)) for r in REVIEWERS]
    mapping = pd.concat(maps).merge(inc[["comment_id", "pool"]], on="comment_id")
    mapping.to_csv(ADMIN / "annotation_row_mapping_PRIVATE.csv", index=False)
    info = dict(n_candidates_in_pools=int(len(master)), n_in_reviewer_workbooks=int(len(inc)), n_held_for_owner_privacy_decision=int(len(held)),
                held_ids=held.comment_id.tolist(), per_pool={p: int((inc.pool == p).sum()) for p in P.POOLS}, seeds=SEEDS, seed_root=P.SEED_ROOT,
                n_redactions_applied=len(redaction_log), judgement_fields_populated=0,
                judgements_required_per_reviewer=dict(comments=int(len(inc)), script_check_cells=int(len(inc)), binary_cells=int(len(inc)), category_cells=int(9 * len(inc)),
                                                       total_decision_cells=int(11 * len(inc))))
    (P.PREP / "data" / "annotation_build_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
