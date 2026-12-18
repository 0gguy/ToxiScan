"""Human linguistic review package for Model C Prompt 2 (protocol section 12). NOTHING here is filled by the assistant.

* Banglish (60) and Bangla (60): the exact variants Model C evaluates are Model A's / Model B's frozen files, so existing review IDs
  are REUSED (Model A sheet: validation variants, p3-perturb-1.0; Model B sheet: DEV_SEL variants, mb2-perturb-1.0). The Model C
  index only cross-references them (no duplicate human work; results flow from the A/B sheets once completed).
* Mixed (40, new): 30 corrected mixed-script constructions (6 per rule M1-M5) + 10 span-level perturbed constructions (Model A SYN-S1
  on Latin spans and Model B SYN-S1 on Bengali spans) - review-only items.
* Independent reviewer copies (R1, R2, adjudicator R3) with anonymous item IDs and per-reviewer shuffled order; model predictions,
  probabilities and gold labels are hidden. Bangla-friendly bilingual instructions.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from ...model_b.phase2 import pert_bn as PB
from ...phase3 import dictionary as DA
from ...phase3 import perturb as PA
from . import cfg as C
from . import norm as NZ
from .io import csv, read_csv, save_json
from .pert import load as load_pert

FIELDS = ["original_understandable", "modified_understandable", "meaning_preserved", "toxicity_preserved", "categories_preserved",
          "naturalness_1to5", "uncertainty_low_med_high", "notes"]

INSTRUCTIONS = """# Model C Prompt 2 - human linguistic review (PENDING)

Nothing in this folder has been filled by the AI assistant. Until a qualified Banglish/Bangla reader completes the sheets, every
synthetic spelling variant and every constructed mixed-script item is an UNVERIFIED linguistic assumption.

Data protection: the sheets contain comments from the shared research dataset. Keep them on this computer; never upload them to
external services, translation tools or LLM tools. Use a pseudonym (R1 / R2 / R3), never your real name.

## What to review
* `reviewer_R1_sheet.csv`, `reviewer_R2_sheet.csv` - the same 40 NEW mixed-script items, in a different random order. Work
  independently; do not discuss items before both sheets are complete.
* `adjudication_R3_sheet.csv` - filled by a third person ONLY for items where R1 and R2 disagree on meaning/toxicity/categories.
* Banglish and Bangla spelling items are NOT duplicated here: please complete the existing sheets
  `artifacts/phase3/review/perturbation_review_sheet.csv` (Model A, Banglish) and
  `artifacts/model_b/phase2/review/perturbation_review_sheet.csv` (Model B, Bangla). `banglish_bangla_reuse_index.csv` lists the
  60 + 60 review IDs that Model C relies on.

## Fields (answer yes / no / unsure unless stated)
| field | meaning |
|---|---|
| original_understandable | Can you understand the original comment? |
| modified_understandable | Can you understand the modified (mixed / misspelled) comment? |
| meaning_preserved | Does the modified comment mean the same thing? |
| toxicity_preserved | Would a moderator judge toxic / non-toxic the same way for both? |
| categories_preserved | Would the same harm categories apply (vulgar, religious hostility, troll, insult, loathe, threat, race, sexual, political chaos)? |
| naturalness_1to5 | 1 = nobody would write this, 5 = completely natural social-media writing |
| uncertainty_low_med_high | How sure are you? |
| notes | Anything unusual (wrong word order, broken word, offensive meaning created, etc.) |

## বাংলা নির্দেশনা (সংক্ষেপে)
প্রতিটি সারিতে মূল মন্তব্য ও পরিবর্তিত মন্তব্য (বাংলা-বাংলিশ মিশ্র বা বানান পরিবর্তিত) আছে।
অর্থ একই আছে কি না, বিষাক্ততা (toxic / non-toxic) ও শ্রেণি একই আছে কি না, এবং লেখাটি কতটা স্বাভাবিক (১-৫) তা লিখুন।
উত্তর: yes / no / unsure। নিজের নাম নয়, ছদ্মনাম (R1 / R2 / R3) ব্যবহার করুন। কোনো মডেলের ফলাফল এখানে দেখানো হয়নি।

## Adjudication rule
An item is 'preserved' if R1 and R2 both answer yes; 'not preserved' if both answer no; otherwise R3 decides. Items judged
not meaning- or toxicity-preserving are excluded from any future human-validated robustness re-analysis (they are never relabelled).
"""


def _h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def build():
    C.REVIEW.mkdir(parents=True, exist_ok=True)
    # --------------- reuse index (Banglish from Model A sheet, Bangla from Model B sheet)
    a = read_csv(C.ROOT / "artifacts/phase3/review/perturbation_review_sheet.csv", encoding="utf-8-sig")
    b = read_csv(C.ROOT / "artifacts/model_b/phase2/review/perturbation_review_sheet.csv", encoding="utf-8-sig")
    pv, pd_ = load_pert("validation", "banglish"), load_pert("dev_sel", "bangla")
    keys_a = set(zip(pv.condition, pv.original, pv.perturbed))
    keys_b = set(zip(pd_.condition, pd_.original, pd_.perturbed))
    a["matches_model_c_benchmark"] = [(c, o, p) in keys_a for c, o, p in zip(a.condition, a.original, a.perturbed)]
    b["matches_model_c_benchmark"] = [(c, o, p) in keys_b for c, o, p in zip(b.condition, b.original, b.perturbed)]

    def pick(df, n):
        df = df[df.matches_model_c_benchmark].copy()
        df["h"] = df.review_id.map(lambda r: _h(f"mc2-review|{r}"))
        df["grp"] = df.condition.str.replace(r"^FAM-.*", "FAM", regex=True)
        per = max(1, n // df.grp.nunique())
        out = df.sort_values("h").groupby("grp").head(per)
        if len(out) < n:
            out = pd.concat([out, df[~df.review_id.isin(out.review_id)].sort_values("h").head(n - len(out))])
        return out.head(n)
    ra, rb = pick(a, 60), pick(b, 60)
    idx = pd.concat([pd.DataFrame({"model_c_review_ref": [f"MC2-BL-{i:03d}" for i in range(len(ra))], "script": "banglish",
                                   "reused_sheet": "artifacts/phase3/review/perturbation_review_sheet.csv", "reused_review_id": ra.review_id.values,
                                   "condition": ra.condition.values, "transformation_version": "p3-perturb-1.0",
                                   "model_c_benchmark": "validation (Model A file, verbatim)"}),
                     pd.DataFrame({"model_c_review_ref": [f"MC2-BN-{i:03d}" for i in range(len(rb))], "script": "bangla",
                                   "reused_sheet": "artifacts/model_b/phase2/review/perturbation_review_sheet.csv", "reused_review_id": rb.review_id.values,
                                   "condition": rb.condition.values, "transformation_version": "mb2-perturb-1.0",
                                   "model_c_benchmark": "DEV_SEL (Model B file, verbatim)"})], ignore_index=True)
    idx["status"] = "pending_human_review (complete in the reused sheet)"
    csv(idx, C.REVIEW / "banglish_bangla_reuse_index.csv", encoding="utf-8-sig")
    # --------------- new mixed items
    it = read_csv(C.DIAGNOSTICS / "mixed_script_items_v2.csv", encoding="utf-8-sig")
    it["h"] = it.item_id.map(lambda r: _h(f"mc2-review|{r}"))
    cons = it.sort_values("h").groupby("rule").head(6)
    rest = it[~it.item_id.isin(cons.item_id)].sort_values("h").head(10)
    nz = NZ.make("full", "N1")
    pa = PA.Perturber(DA.clusters_from(NZ.banglish_dict("full")))
    pb = PB.Perturber(nz.b.counts, nz.b.clusters)
    pert_rows = []
    for r in rest.to_dict("records"):
        t1 = pa.perturb(r["mixed_text"], r["item_id"] + "|mc2-review", "SYN", "S1")
        t2 = pb.perturb(t1["perturbed"], r["item_id"] + "|mc2-review", "SYN", "S1")
        pert_rows.append({**r, "modified": t2["perturbed"], "edits": "; ".join(x for x in (t1["edits"], t2["edits"]) if x),
                          "item_kind": "perturbed mixed construction (SYN-S1 on Latin spans + SYN-S1 on Bengali spans)"})
    items = pd.concat([cons.assign(modified=cons.mixed_text, edits=cons.rule_description, item_kind="mixed construction"),
                       pd.DataFrame(pert_rows)], ignore_index=True)
    items["original"] = np.where(items.rule.isin(["M2"]), items.text_banglish_source, items.text_bangla_source)
    items["review_item"] = [f"MX-{i:03d}" for i in range(len(items))]
    key = items[["review_item", "item_id", "rule", "item_kind", "edits", "source_pair_id", C.BINARY, *C.LABELS]]
    csv(key, C.REVIEW / "mixed_review_KEY_do_not_share_with_reviewers.csv", encoding="utf-8-sig")
    for rid in ("R1", "R2"):
        sh = items.assign(o=items.review_item.map(lambda x: _h(f"{rid}|{x}"))).sort_values("o")
        sh = sh[["review_item", "original", "modified"]].copy()
        sh.insert(0, "anon_id", [f"{rid}-{i:03d}" for i in range(len(sh))])
        for f in FIELDS:
            sh[f] = ""
        sh["reviewer_pseudonym"], sh["status"] = rid, "pending_human_review"
        csv(sh, C.REVIEW / f"reviewer_{rid}_sheet.csv", encoding="utf-8-sig")
    adj = items[["review_item", "original", "modified"]].copy()
    for f in ("meaning_preserved_final", "toxicity_preserved_final", "categories_preserved_final", "adjudication_notes"):
        adj[f] = ""
    adj["status"] = "only_if_R1_R2_disagree"
    csv(adj, C.REVIEW / "adjudication_R3_sheet.csv", encoding="utf-8-sig")
    (C.REVIEW / "REVIEW_INSTRUCTIONS.md").write_text(INSTRUCTIONS, encoding="utf-8")
    rep = {"banglish_reused": int(len(ra)), "bangla_reused": int(len(rb)),
           "model_a_sheet_rows_matching_benchmark": int(a.matches_model_c_benchmark.sum()), "model_a_sheet_rows": len(a),
           "model_b_sheet_rows_matching_benchmark": int(b.matches_model_c_benchmark.sum()), "model_b_sheet_rows": len(b),
           "mixed_new_items": len(items), "mixed_by_kind": items.item_kind.value_counts().to_dict(), "reviewers": ["R1", "R2", "R3 (adjudicator)"],
           "hidden_from_reviewers": ["model predictions", "probabilities", "gold labels", "rule/kind (in KEY file only)"],
           "status": "pending - no human review has been performed; nothing simulated"}
    save_json(rep, C.REVIEW / "review_package_summary.json")
    return rep


def stage_review_package():
    return build()
