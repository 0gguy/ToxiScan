"""Multilingual tokeniser analysis on TRAINING text, separately for Banglish and Bangla (no model is trained here).

Tokenisers: XLM-R (N2), BanglaBERT (N3 candidate) and MuRIL (one additional multilingual tokeniser, audit only).
Model B's ``tokenization.analyse`` is reused read-only for the per-tokeniser statistics. The sequence-length
rule and the R3 (BanglaBERT) training condition are the ones frozen in dev_protocol.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..model_b import tokenization as TB
from ..model_b import unicode_prep as U
from . import cfg as C
from . import data as D
from . import declog as L
from . import textprep as TP

PREP = {"xlmr": "P1", "banglabert": "P2", "muril": "P1"}
LENS = (128, 160, 192)
MIXED_PROBES = [   # author-written probes (not dataset comments)
    "tumi onek bhalo", "তুমি অনেক ভালো", "tumi অনেক bhalo 😊", "ভাই video ta nice hoise", "খুববববব valo ❤️",
    "r‍্যাব asche", "eta ki sotti? না, একদম না!", "ami ১২৩ taka dibo", "😂😂😂", "This is really bad",
]


def load_tok(key):
    from transformers import AutoTokenizer
    spec = C.HF[key]
    return AutoTokenizer.from_pretrained(spec["hf_id"], revision=spec["revision"], trust_remote_code=False)


def stage_tokenization():
    d = D.load()
    fit = d["fit"]
    rows, trunc, probes, lens_store = [], [], [], {}
    for key in ("xlmr", "banglabert", "muril"):
        tok = load_tok(key)
        if key not in TB.TOKENIZER_PREP:
            TB.TOKENIZER_PREP[key] = PREP[key]          # local registration only (Model B module object, not its file)
            TB.C.HF_CANDIDATES.setdefault(key, C.HF[key])
        for s in C.SCRIPTS:
            sub = fit[fit.script == s]
            texts = TP.preprocess_many(sub.text, PREP[key])
            summ, tr_tab, lens = TB.analyse(tok, key, texts, sub)
            summ.update({"script": s, "n_texts": len(texts), "preprocessing": PREP[key]})
            for L_ in LENS:
                summ[f"truncated_at_{L_}"] = float(np.mean(lens > L_))
            # combining-mark / emoji / Banglish behaviour extras
            if s == "bangla":
                summ["roundtrip_keeps_zwj_share"] = _zwj_roundtrip(tok, texts)
            rows.append(summ)
            lens_store[(key, s)] = lens
            for L_ in LENS:
                trunc.append({"tokenizer": key, "script": s, "max_len": L_, "truncated_share": float(np.mean(lens > L_)),
                              "truncated_toxic_share": float(np.mean(lens[sub[C.BINARY].values == 1] > L_))})
        for p in MIXED_PROBES:
            t = TP.preprocess(p, PREP[key])
            ids = tok(t, add_special_tokens=False)["input_ids"]
            probes.append({"tokenizer": key, "probe": p, "script": TP.script_info(p)["script"], "n_tokens": len(ids),
                           "tokens": " | ".join(tok.convert_ids_to_tokens(ids)), "n_unk": int(sum(i == tok.unk_token_id for i in ids)),
                           "decoded": tok.decode(ids)})
    summ = pd.DataFrame(rows)
    summ.to_csv(C.TOKENIZATION / "tokenizer_summary_by_script.csv", index=False)
    pd.DataFrame(trunc).to_csv(C.TOKENIZATION / "truncation_by_length.csv", index=False)
    pd.DataFrame(probes).to_csv(C.TOKENIZATION / "mixed_script_probes.csv", index=False, encoding="utf-8")
    np.savez(C.TOKENIZATION / "fit_token_lengths.npz",
             **{f"{k}__{s}": v.astype(np.int32) for (k, s), v in lens_store.items()})
    # CharCNN code-point lengths (P1)
    cl = {s: np.array([len(U.p1(t)) for t in fit[fit.script == s].text]) for s in C.SCRIPTS}
    allc = np.concatenate(list(cl.values()))
    char_len = int(np.clip(int(np.ceil(np.percentile(allc, 99) / 50) * 50), 300, 600))
    # frozen rules -> decisions
    out = {"charcnn_max_len": char_len, "charcnn_p99_codepoints": float(np.percentile(allc, 99)),
           "charcnn_truncated_share_by_script": {s: float(np.mean(v > char_len)) for s, v in cl.items()}}
    for key in ("xlmr", "banglabert"):
        chosen = next((L_ for L_ in LENS if all(np.mean(lens_store[(key, s)] > L_) <= 0.01 for s in C.SCRIPTS)), 192)
        out[f"{key}_max_len"] = int(chosen)
        out[f"{key}_truncated_at_chosen"] = {s: float(np.mean(lens_store[(key, s)] > chosen)) for s in C.SCRIPTS}
    g = summ.set_index(["tokenizer", "script"])
    bb_unk = float(g.loc[("banglabert", "banglish"), "unk_token_rate"])
    bb_tpw = float(g.loc[("banglabert", "banglish"), "tokens_per_word"])
    xl_tpw = float(g.loc[("xlmr", "banglish"), "tokens_per_word"])
    out["R3_rule"] = {"banglabert_banglish_unk_rate": bb_unk, "banglabert_banglish_tokens_per_word": bb_tpw,
                      "xlmr_banglish_tokens_per_word": xl_tpw, "ratio": bb_tpw / xl_tpw,
                      "train_R3": bool(bb_unk <= 0.005 and bb_tpw <= 1.25 * xl_tpw)}
    (C.TOKENIZATION / "tokenizer_decisions.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L.decision("MC-DEC-1", f"Sequence lengths by the frozen rule: XLM-R {out['xlmr_max_len']}, BanglaBERT {out['banglabert_max_len']}, "
                           f"CharCNN {char_len} code points", evidence="tokenization/tokenizer_decisions.json")
    L.decision("MC-DEC-2", ("R3 BanglaBERT combined WILL be trained" if out["R3_rule"]["train_R3"] else
                            "R3 BanglaBERT combined SKIPPED by the frozen tokenizer rule") + f": {out['R3_rule']}",
               evidence="tokenization/tokenizer_decisions.json")
    return {"decisions": out, "summary": summ[["tokenizer", "script", "mean_tokens", "p99", "unk_token_rate", "tokens_per_word",
                                               "words_split_into_multiple_pieces", "emoji_unk_rate", "truncated_at_128"]].round(4).to_dict("records")}


def _zwj_roundtrip(tok, texts):
    with_zwj = [t for t in texts if U.ZWJ in t][:200]
    if not with_zwj:
        return None
    kept = [U.ZWJ in tok.decode(tok(t, add_special_tokens=False)["input_ids"]) for t in with_zwj]
    return float(np.mean(kept))
