"""Combined-data EDA (TRAINING partition only; illustrations use DEV_SEL/DEV_CAL ids only, non-toxic text only).

Earlier full-corpus Model A/B EDA is reused by reference and not repeated. Nothing here reads validation or test text.
"""
from __future__ import annotations

import collections
import json
import unicodedata

import numpy as np
import pandas as pd

from ..model_b import unicode_prep as U
from ..phase2 import diagnostics as dgA
from . import cfg as C
from . import data as D
from . import textprep as TP


def _pct(a, qs=(50, 90, 95, 99)):
    a = np.asarray(a)
    return {"mean": float(a.mean()), **{f"p{q}": float(np.percentile(a, q)) for q in qs}, "max": int(a.max())}


def _punct(t):
    return [ch for ch in t if unicodedata.category(ch).startswith("P")]


def stage_eda():
    d = D.load()
    tr, ptr = d["train"], d["pairs_train"]
    out = {}
    # 1-2 structure and representation balance
    struct = []
    for role in ("fit", "dev_sel", "dev_cal"):
        sub = tr[tr.role == role]
        struct.append({"role": role, "pairs": sub.pair_id.nunique(), "instances": len(sub),
                       **{f"n_{s}": int((sub.script == s).sum()) for s in C.SCRIPTS}})
    struct.append({"role": "train (all)", "pairs": ptr.pair_id.nunique(), "instances": len(tr),
                   **{f"n_{s}": int((tr.script == s).sum()) for s in C.SCRIPTS}})
    struct.append({"role": "validation (counts only)", "pairs": len(d["pairs_val"]), "instances": len(d["val"]),
                   "n_banglish": len(d["pairs_val"]), "n_bangla": len(d["pairs_val"])})
    struct.append({"role": "test (manifest counts only, not constructed)", "pairs": C.EXPECTED_PAIRS["test"],
                   "instances": C.EXPECTED_INSTANCES["test"], "n_banglish": 0, "n_bangla": 0})
    pd.DataFrame(struct).to_csv(C.EDA / "structure_pairs_vs_instances.csv", index=False)
    # 3-4 label distributions (pair vs instance)
    lab = []
    for col in [C.BINARY, *C.LABELS]:
        lab.append({"label": col, "pairs_positive": int(ptr[col].sum()), "instances_positive": int(tr[col].sum()),
                    "pair_rate": float(ptr[col].mean()), "instance_rate": float(tr[col].mean()),
                    **{f"rate_{s}": float(tr[tr.script == s][col].mean()) for s in C.SCRIPTS}})
    lab = pd.DataFrame(lab)
    lab.to_csv(C.EDA / "label_distribution_train.csv", index=False)
    out["label_rates_identical_pair_vs_instance"] = bool(np.allclose(lab.pair_rate, lab.instance_rate))
    tox = ptr[ptr[C.BINARY] == 1]
    out["toxic_pairs_label_cardinality"] = _pct(tox[C.LABELS].sum(1))
    # 5 length by representation (P1)
    tr = tr.assign(p1=TP.preprocess_many(tr.text, "P1"))
    tr["n_chars"] = tr.p1.str.len()
    tr["n_words"] = tr.p1.map(lambda t: len(TP.words(t)))
    tr["n_ws_tokens"] = tr.p1.map(lambda t: len(t.split()))
    ln = []
    for s in C.SCRIPTS:
        sub = tr[tr.script == s]
        for m in ("n_chars", "n_words", "n_ws_tokens"):
            ln.append({"script": s, "measure": m, **_pct(sub[m])})
    pd.DataFrame(ln).to_csv(C.EDA / "length_by_script.csv", index=False)
    wide = tr.pivot(index="pair_id", columns="script", values=["n_chars", "n_ws_tokens"])
    out["pair_char_ratio_bangla_over_banglish"] = _pct((wide["n_chars"]["bangla"] / wide["n_chars"]["banglish"].clip(lower=1)).values)
    out["pairs_equal_whitespace_token_count"] = float((wide["n_ws_tokens"]["bangla"] == wide["n_ws_tokens"]["banglish"]).mean())
    tr[["instance_id", "pair_id", "script", "role", "n_chars", "n_words", "n_ws_tokens", C.BINARY]].to_csv(
        C.EDA / "instance_lengths_train.csv", index=False)
    # 6-7 vocabulary by script, shared tokens
    voc = {s: collections.Counter(w.lower() for t in tr[tr.script == s].p1 for w in TP.words(t)) for s in C.SCRIPTS}
    shared = set(voc["banglish"]) & set(voc["bangla"])
    vrows = [{"script": s, "types": len(v), "tokens": int(sum(v.values())), "hapax_types": sum(1 for x in v.values() if x == 1),
              "types_shared_with_other_script": len(shared),
              "token_share_of_shared_types": float(sum(v[w] for w in shared) / max(1, sum(v.values())))} for s, v in voc.items()]
    pd.DataFrame(vrows).to_csv(C.EDA / "vocabulary_by_script.csv", index=False)
    sh = sorted(shared, key=lambda w: -(voc["banglish"][w] + voc["bangla"][w]))[:60]
    pd.DataFrame([{"token": w, "count_banglish": voc["banglish"][w], "count_bangla": voc["bangla"][w],
                   "kind": "digits" if w.isdigit() else ("bengali" if any(U.is_bengali(c) for c in w) else "latin")}
                  for w in sh]).to_csv(C.EDA / "shared_tokens_top60.csv", index=False)
    # 8 emoji and punctuation preservation across pairs
    em = tr.assign(emojis=tr.text.map(lambda t: tuple(sorted(U.emoji_list(t)))), punct=tr.text.map(lambda t: len(_punct(t))))
    ew = em.pivot(index="pair_id", columns="script", values=["emojis", "punct"])
    has_e = (ew["emojis"]["banglish"].map(len) > 0) | (ew["emojis"]["bangla"].map(len) > 0)
    out["emoji"] = {"pairs_with_any_emoji": int(has_e.sum()),
                    "identical_emoji_multiset_among_those": float((ew["emojis"]["banglish"] == ew["emojis"]["bangla"])[has_e].mean()),
                    "emoji_only_in_banglish": int(((ew["emojis"]["banglish"].map(len) > 0) & (ew["emojis"]["bangla"].map(len) == 0)).sum()),
                    "emoji_only_in_bangla": int(((ew["emojis"]["bangla"].map(len) > 0) & (ew["emojis"]["banglish"].map(len) == 0)).sum())}
    out["punctuation"] = {"identical_punct_count_share": float((ew["punct"]["banglish"] == ew["punct"]["bangla"]).mean()),
                          "mean_punct_banglish": float(ew["punct"]["banglish"].mean()),
                          "mean_punct_bangla": float(ew["punct"]["bangla"].mean())}
    # 9 Unicode representation differences
    uni = []
    for s in C.SCRIPTS:
        t = tr[tr.script == s].text
        uni.append({"script": s, "nfc_changes_text": float((t != t.map(lambda x: unicodedata.normalize("NFC", x))).mean()),
                    "p1_changes_text": float((t != t.map(lambda x: U.p1(x))).mean()),
                    "has_zwj": float(t.str.contains(U.ZWJ).mean()), "has_zwnj": float(t.str.contains(U.ZWNJ).mean()),
                    "has_precomposed_nukta_letters": float(t.str.contains("[ড়ঢ়য়]").mean()),
                    "has_decomposed_nukta": float(t.str.contains("়").mean()),
                    "has_bengali_digits": float(t.str.contains("[০-৯]").mean()), "has_ascii_digits": float(t.str.contains("[0-9]").mean()),
                    "has_variation_selector": float(t.str.contains("[︎️]").mean()),
                    "has_format_char_removed_by_P1": float(t.map(lambda x: any(c in U.FORMAT_REMOVE for c in x)).mean())})
    pd.DataFrame(uni).to_csv(C.EDA / "unicode_by_script.csv", index=False)
    # 10 script mix
    si = tr.p1.map(TP.script_info)
    tr["detected"] = si.map(lambda r: r["script"])
    tr["bengali_share"] = si.map(lambda r: r["bengali_share"])
    mix = pd.crosstab(tr.script, tr.detected)
    mix.to_csv(C.EDA / "script_detection_by_representation.csv")
    out["script_detection_accuracy_route"] = float((tr.p1.map(lambda t: TP.script_info(t)["route_script"]) == tr.script).mean())
    # 11 duplicates within / across representations
    dup = {}
    for s in C.SCRIPTS:
        sub = tr[tr.script == s]
        key = sub.p1.str.lower()
        dup[s] = {"distinct_texts": int(key.nunique()), "instances": len(sub), "duplicate_instances": int(key.duplicated(keep=False).sum())}
    kb = tr[tr.script == "banglish"].set_index("pair_id").p1.str.lower()
    kn = tr[tr.script == "bangla"].set_index("pair_id").p1
    pairs = pd.DataFrame({"bl": kb, "bn": kn})
    many_bl_to_bn = pairs.groupby("bn").bl.nunique()
    many_bn_to_bl = pairs.groupby("bl").bn.nunique()
    dup["bangla_texts_with_several_banglish_spellings"] = int((many_bl_to_bn > 1).sum())
    dup["banglish_texts_with_several_bangla_renderings"] = int((many_bn_to_bl > 1).sum())
    out["duplicates"] = dup
    # 12 transliteration-induced information loss (Latin words kept or lost in the Bangla rendering)
    bl_latin = tr[tr.script == "banglish"].set_index("pair_id").p1.map(lambda t: TP.letter_counts(t)["latin_letters"])
    bn_latin = tr[tr.script == "bangla"].set_index("pair_id").p1.map(lambda t: TP.letter_counts(t)["latin_letters"])
    out["transliteration"] = {"bangla_instances_with_latin_letters": float((bn_latin > 0).mean()),
                              "banglish_instances_with_bengali_letters": float((tr[tr.script == "banglish"].p1.map(lambda t: TP.letter_counts(t)["bengali_letters"]) > 0).mean()),
                              "pairs_word_count_mismatch": float((wide["n_ws_tokens"]["bangla"] != wide["n_ws_tokens"]["banglish"]).mean())}
    # 13 alignment-suspect pairs
    out["alignment_suspect_pairs_train"] = int(ptr.flag_alignment_suspect.sum())
    out["alignment_suspect_by_role"] = ptr.groupby("role").flag_alignment_suspect.sum().astype(int).to_dict()
    # 14 source-row-block structure (Model A regions)
    ptr = ptr.assign(region=dgA.region_of(ptr.source_row.values))
    blk = ptr.groupby("region")[[C.BINARY, *C.LABELS]].mean()
    blk.insert(0, "n_pairs", ptr.groupby("region").size())
    blk.to_csv(C.EDA / "label_rates_by_source_region.csv")
    # 15 category cues by script: smoothed log-odds of word types (training only; CSV only, not plotted)
    cue = []
    for s in C.SCRIPTS:
        sub = tr[tr.script == s]
        toks = [set(w.lower() for w in TP.words(t)) for t in sub.p1]
        for labc in C.LABELS:
            y = sub[labc].values == 1
            pos, neg = collections.Counter(), collections.Counter()
            for ts, yy in zip(toks, y):
                (pos if yy else neg).update(ts)
            npos, nneg = y.sum(), (~y).sum()
            sc = {w: np.log((pos[w] + 1) / (npos + 2)) - np.log((neg[w] + 1) / (nneg + 2)) for w in pos if pos[w] >= 5}
            for w, v in sorted(sc.items(), key=lambda kv: -kv[1])[:10]:
                cue.append({"script": s, "label": labc, "token": w, "log_odds": round(float(v), 3), "pos_docs": pos[w]})
    pd.DataFrame(cue).to_csv(C.EDA / "category_cues_by_script_TRAIN_ONLY.csv", index=False, encoding="utf-8")
    cs = pd.DataFrame(cue)
    out["cue_token_overlap_between_scripts_per_label"] = {
        l: len(set(cs[(cs.label == l) & (cs.script == "banglish")].token) & set(cs[(cs.label == l) & (cs.script == "bangla")].token))
        for l in C.LABELS}
    # development-only illustration (non-toxic, alignment-ok DEV_SEL pairs, short)
    dv = d["pairs_dev_sel"]
    ex = dv[(dv[C.BINARY] == 0) & (~dv.flag_alignment_suspect)].copy()
    ex = ex[ex.text_banglish.str.len().between(15, 60)].head(5)
    out["illustrative_dev_sel_nontoxic_pairs"] = ex[["pair_id", "text_banglish", "text_bangla"]].to_dict("records")
    (C.EDA / "eda_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return out
