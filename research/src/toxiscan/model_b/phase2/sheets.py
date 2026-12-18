"""Human-review sheets and fresh-data templates. Every judgement column is EMPTY and status is pending:
nothing here is annotated, simulated or validated by the assistant."""
from __future__ import annotations

import pandas as pd

from .. import mb_config as C1
from . import cfg as C

PENDING = "pending_human_review"


def perturbation_sheet(g: pd.DataFrame, n_per=40, seed=C.SEED) -> pd.DataFrame:
    g = g[g.status != "unchanged"]
    parts = [g[g.condition == "SYN-S2"].sample(n_per, random_state=seed),
             g[g.condition == "TYP-S2"].sample(n_per, random_state=seed)]
    fam = g[g.condition.str.startswith("FAM-")]
    per_fam = max(1, n_per // fam.condition.nunique())
    parts.append(fam.groupby("condition").sample(n=per_fam, random_state=seed))
    s = pd.concat(parts, ignore_index=True)
    out = pd.DataFrame({"review_id": [f"BR{i:03d}" for i in range(len(s))], "condition": s.condition, "group": s.group,
                        "severity": s.severity, "families_applied": s.families_applied, "edits": s.edits,
                        "original": s.original, "perturbed": s.perturbed})
    for c in ("meaning_preserved", "plausible_real_world_spelling", "toxicity_preserved", "categories_preserved",
              "naturalness_1to5", "reviewer_id", "reviewer_notes"):
        out[c] = ""
    out["status"] = PENDING
    return out


def label_sheet(ds: pd.DataFrame, labels=("Troll-based", "Loathe-based", "Insult-based"), n=20, seed=C.SEED):
    rows = []
    for l in labels:
        s = ds[ds[l] == 1].sample(min(n, int(ds[l].sum())), random_state=seed)
        for _, r in s.iterrows():
            rows.append({"pair_id": r.pair_id, "sampled_for": l, "text_bangla": r[C1.TEXT],
                         "dataset_labels": "|".join(x for x in C1.LABELS if r[x] == 1)})
    out = pd.DataFrame(rows).drop_duplicates("pair_id")
    out.insert(0, "review_id", [f"TLI{i:03d}" for i in range(len(out))])
    for c in ("reviewer_troll", "reviewer_loathe", "reviewer_insult", "reviewer_other_labels", "label_boundary_clear_yes_no",
              "reviewer_id", "reviewer_notes"):
        out[c] = ""
    out["status"] = PENDING
    return out


def counterfactual_sheet(cf: pd.DataFrame) -> pd.DataFrame:
    out = cf[["item_id", "set_id", "family", "variant", "is_reference", "text", "expected_toxic"]].copy()
    for c in ("grammatical_yes_no", "meaning_matches_reference_yes_no", "expected_toxic_agree_yes_no", "reviewer_id",
              "reviewer_notes"):
        out[c] = ""
    out["provenance"] = "constructed by the AI assistant (Prompt 1); NOT human-validated"
    out["status"] = PENDING
    return out


INSTRUCTIONS = """# Model B Prompt 2 - human review instructions (pending)

All sheets in this folder are **pending human review**. No column has been filled by the assistant; nothing here
is evidence until a qualified Bangla reader completes it.

Data protection: the sheets contain comments from the training partition of the shared dataset. Keep them local;
do not upload them to external services or LLM tools.

## perturbation_review_sheet.csv (~120 pairs, DEV_SEL)
For each original/perturbed pair, answer yes / no / unsure:
- meaning_preserved - does the perturbed text mean the same thing?
- plausible_real_world_spelling - would a Bangla user plausibly write it this way?
- toxicity_preserved / categories_preserved - would the original labels still apply?
- naturalness_1to5 - 1 = never seen, 5 = completely natural.
Synthetic SYN/TYP rules are not validated linguistically until this review is complete.

## troll_loathe_insult_sheet.csv
Re-label each comment independently for Troll / Loathe / Insult (0/1) **before** looking at `dataset_labels`
if possible, and say whether the boundary between these categories is clear for that comment.

## counterfactual_review_sheet.csv
The Prompt 1 counterfactual items were constructed by the assistant. Check grammaticality, whether each variant
differs from its reference only in the intended attribute, and whether `expected_toxic` is right.

Set `status` to `reviewed` only for completed rows, and fill `reviewer_id` (a pseudonym, not a name).
"""

FRESH_README = """# Fresh native-Bangla evaluation data (pending; nothing collected)

1. Put 30-60 public, native-Bangla-script comments in `fresh_comments_template.csv` (status `collected`), remove
   personal information, and confirm public availability. Do not copy items from the ToxiScan dataset or the
   external datasets.
2. Three independent annotators fill `fresh_annotations_template.csv` (one row per comment x annotator) using the
   ToxiScan label definitions. Keep individual votes; record adjudication notes in `adjudication_notes`.
3. Requirements checked by `scripts/model_b_fresh_evaluate.py`: 3 annotators per comment, >= 12 toxic and >= 12
   non-toxic comments after majority vote, de-identification confirmed, every vote 0/1.
4. Binary/category rule: if the majority binary label is toxic but no category has a majority, the item's category
   vector is `unresolved` - excluded from category metrics, kept for binary metrics.
5. The evaluator scores the frozen export `artifacts/model_b/phase2/export/modelB_v1` once and never tunes anything.
"""


def fresh_templates(n=40):
    com = pd.DataFrame({"comment_id": [f"BFRESH-{i:03d}" for i in range(1, n + 1)], "text_bangla": "", "source_platform": "",
                        "collection_date": "", "collector_id": "", "public_comment_confirmed": "",
                        "personal_info_removed": "", "status": "pending_collection"})
    ann = pd.DataFrame([{"comment_id": c, "annotator_id": a, "is_toxic": "", **{l: "" for l in C1.LABELS},
                         "confidence_1to3": "", "adjudication_notes": "", "status": "pending_annotation"}
                        for c in com.comment_id for a in ("A1", "A2", "A3")])
    return com, ann
