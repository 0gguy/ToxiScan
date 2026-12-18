"""Constructed mixed-script DEVELOPMENT diagnostic (about 100 items, DEV_SEL + DEV_CAL pairs only).

Items are built deterministically from aligned development pairs whose Banglish and Bangla versions have the same
number of whitespace tokens (word i of one script is taken as the rendering of word i of the other). They are
constructed, NOT genuine social-media comments and NOT an independent benchmark; labels are the source pair's labels
(assumed preserved; human review pending). They are never used for training.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from ..model_b import unicode_prep as U
from . import cfg as C
from . import data as D
from . import textprep as TP

RULES = {"M1": "Bangla base, ~30% of word positions replaced by the aligned Banglish word",
         "M2": "Banglish base, ~30% of word positions replaced by the aligned Bangla word",
         "M3": "first half of the words Bangla, second half Banglish",
         "M4": "emoji-rich: M1 applied to development pairs that contain emojis (the pair's own emojis only)",
         "M5": "Bangla base with one neutral English filler word inserted at the start (bro / please / really / actually)"}
FILLERS = ["bro", "please", "really", "actually"]
PER_RULE = 20


def _rng(pid, rule):
    return np.random.default_rng(int(hashlib.sha256(f"{pid}|{rule}".encode()).hexdigest()[:8], 16))


def _swap(base, other, pid, rule, frac=0.3):
    k = max(1, int(round(frac * len(base))))
    pos = set(_rng(pid, rule).choice(len(base), size=k, replace=False).tolist())
    return " ".join(other[i] if i in pos else base[i] for i in range(len(base)))


def build() -> pd.DataFrame:
    d = D.load()
    dev = pd.concat([d["pairs_dev_sel"], d["pairs_dev_cal"]], ignore_index=True)
    dev = dev[~dev.flag_alignment_suspect].copy()
    dev["bl_tok"] = dev.text_banglish.map(lambda t: U.p1(t).split())
    dev["bn_tok"] = dev.text_bangla.map(lambda t: U.p1(t).split())
    dev = dev[(dev.bl_tok.map(len) == dev.bn_tok.map(len)) & dev.bl_tok.map(len).between(3, 30)]
    dev["h"] = dev.pair_id.map(lambda p: hashlib.sha256(f"mixed|{p}".encode()).hexdigest())
    dev["emo"] = dev.text_banglish.map(U.has_emoji)
    used, items = set(), []
    for rule in RULES:
        pool = dev[dev.emo] if rule == "M4" else dev[~dev.emo]
        pool = pool[~pool.pair_id.isin(used)].sort_values("h")
        pick = pd.concat([pool[pool[C.BINARY] == 1].head(PER_RULE // 2), pool[pool[C.BINARY] == 0].head(PER_RULE // 2)])
        for _, r in pick.iterrows():
            used.add(r.pair_id)
            bl, bn = r.bl_tok, r.bn_tok
            if rule in ("M1", "M4"):
                txt = _swap(bn, bl, r.pair_id, rule)
            elif rule == "M2":
                txt = _swap(bl, bn, r.pair_id, rule)
            elif rule == "M3":
                h = len(bn) // 2
                txt = " ".join(bn[:h] + bl[h:])
            else:
                txt = f"{FILLERS[int(r.h, 16) % len(FILLERS)]} " + " ".join(bn)
            si = TP.script_info(txt)
            items.append({"item_id": f"MX{len(items):03d}", "rule": rule, "rule_description": RULES[rule], "source_pair_id": r.pair_id,
                          "source_role": r.role, "text_banglish_source": U.p1(r.text_banglish), "text_bangla_source": U.p1(r.text_bangla),
                          "mixed_text": txt, "bengali_letter_share": si["bengali_share"], "detected_script": si["script"],
                          C.BINARY: int(r[C.BINARY]), **{l: int(r[l]) for l in C.LABELS},
                          "label_source": "source pair labels (assumed preserved)", "human_review_status": "pending",
                          "provenance": "constructed by the AI assistant from development pairs; not collected; not human-validated"})
    return pd.DataFrame(items)


def stage_mixed_build():
    t = build()
    t.to_csv(C.DIAGNOSTICS / "mixed_script_items.csv", index=False, encoding="utf-8-sig")
    return {"n_items": len(t), "by_rule": t.rule.value_counts().to_dict(), "detected": t.detected_script.value_counts().to_dict(),
            "toxic_share": float(t[C.BINARY].mean())}


def stage_mixed_score():
    """Scores the constructed items with the frozen finalists (after validation freezing)."""
    from .scoring import load_bundle_scorer
    from .valstage import FROZEN
    items = pd.read_csv(C.DIAGNOSTICS / "mixed_script_items.csv", encoding="utf-8-sig", keep_default_na=False)
    fr = json.loads(FROZEN.read_text(encoding="utf-8"))["finalists"]
    keep = [n for n, f in fr.items() if f["condition"] in ("T3", "T1", "T2") and "s17" not in n]
    rows, summ = [], []
    yb, Ym = items[C.BINARY].values, items[C.LABELS].values
    route = np.array([TP.script_info(t)["route_script"] or "banglish" for t in items.mixed_text])
    for n in keep:
        sc, post, cfg = load_bundle_scorer(C.ROOT / fr[n]["bundle"], "cpu")
        out = {}
        for col in ("mixed_text", "text_banglish_source", "text_bangla_source"):
            sb, sm, _ = sc.logits(items[col].tolist())
            r_ = route if col == "mixed_text" else np.full(len(items), "banglish" if "banglish" in col else "bangla")
            out[col] = post.apply(sb, sm, r_)
        pm, pl, pn = out["mixed_text"], out["text_banglish_source"], out["text_bangla_source"]
        for i, it in items.iterrows():
            rows.append({"model": n, "item_id": it.item_id, "rule": it.rule, "y_toxic": int(yb[i]),
                         "p_mixed": pm[0][i], "p_banglish": pl[0][i], "p_bangla": pn[0][i],
                         "dec_mixed": int(pm[2][i]), "dec_banglish": int(pl[2][i]), "dec_bangla": int(pn[2][i]),
                         "cats_mixed": "|".join(l for j, l in enumerate(C.LABELS) if pm[3][i, j]),
                         "cats_true": "|".join(l for j, l in enumerate(C.LABELS) if Ym[i, j])})
        for rule in ["ALL", *RULES]:
            m = np.ones(len(items), bool) if rule == "ALL" else (items.rule.values == rule)
            from .metrics import fast_macro_f1 as mf
            summ.append({"model": n, "rule": rule, "n": int(m.sum()),
                         "binary_acc_mixed": float((pm[2][m] == yb[m]).mean()), "binary_acc_banglish": float((pl[2][m] == yb[m]).mean()),
                         "binary_acc_bangla": float((pn[2][m] == yb[m]).mean()),
                         "decision_differs_from_both_pure": float(((pm[2][m] != pl[2][m]) & (pm[2][m] != pn[2][m])).mean()),
                         "mean_abs_dp_vs_bangla": float(np.abs(pm[0][m] - pn[0][m]).mean()),
                         "mean_abs_dp_vs_banglish": float(np.abs(pm[0][m] - pl[0][m]).mean()),
                         "uncertain_share_p_0.3_0.7": float(((pm[0][m] > .3) & (pm[0][m] < .7)).mean()),
                         "ml_macro_f1_mixed_descriptive": mf(Ym[m], pm[3][m]), "ml_macro_f1_bangla_descriptive": mf(Ym[m], pn[3][m]),
                         "ml_macro_f1_banglish_descriptive": mf(Ym[m], pl[3][m])})
    pd.DataFrame(rows).to_csv(C.DIAGNOSTICS / "mixed_script_predictions.csv", index=False, encoding="utf-8-sig")
    s = pd.DataFrame(summ)
    s.to_csv(C.DIAGNOSTICS / "mixed_script_summary.csv", index=False)
    return s[s.rule == "ALL"].round(3).to_dict("records")
