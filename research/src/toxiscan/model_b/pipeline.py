"""Model B stage functions (called by scripts/model_b_phase1.py). Training data only unless stated."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from ..utils import save_json
from . import data as D
from . import eda as E
from . import mb_config as C

ENC = "utf-8-sig"


def csv(df: pd.DataFrame, path, index=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding=ENC)


def log(msg: str):
    print(msg, flush=True)
    C.LOGS.mkdir(parents=True, exist_ok=True)
    with open(C.LOGS / "model_b_phase1.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


# =============================================================================================
def stage_eda(d: dict) -> dict:
    t0 = time.time()
    train = d["train"]
    D.assert_no_test(train)
    out = {"scope": "official training partition (7,092 pairs); validation and test not used"}
    out["structure"] = E.structure(train)
    lt = E.label_tables(train)
    csv(lt["distribution"], C.EDA / "label_distribution.csv")
    csv(lt["cardinality_toxic"], C.EDA / "label_cardinality_toxic.csv")
    csv(lt["cooccurrence"], C.EDA / "label_cooccurrence.csv", index=True)
    csv(lt["cooccurrence_conditional"], C.EDA / "label_cooccurrence_conditional.csv", index=True)
    out["labels"] = lt["summary"]
    feat = E.per_comment_features(train[C.TEXT])
    feat.insert(0, "pair_id", train.pair_id.values)
    feat.insert(1, "is_toxic", train[C.BINARY].values)
    csv(feat, C.EDA / "per_comment_features_train.csv")
    y = train[C.BINARY].values
    csv(E.length_summary(feat, y), C.EDA / "length_summary.csv")
    vs, freq = E.vocabulary(train[C.TEXT])
    out["vocabulary"] = vs
    csv(freq.head(3000), C.EDA / "token_frequency_top3000.csv")
    csv(E.category_tokens(train), C.EDA / "category_associated_tokens.csv")
    csv(E.emoji_table(train), C.EDA / "emoji_top25.csv")
    csv(E.char_class_table(train[C.TEXT]), C.EDA / "character_classes.csv")
    rates = {}
    for col in ("has_emoji", "has_latin", "has_repeat3", "nfc_differs", "nfkc_differs_from_nfc"):
        rates[col] = {"all": float(feat[col].mean()), "toxic": float(feat.loc[y == 1, col].mean()),
                      "non_toxic": float(feat.loc[y == 0, col].mean())}
    for col in ("n_format_chars", "n_unicode_space_variants", "n_zwj", "n_zwnj", "n_newlines", "n_mixed_script_tokens",
                "n_bengali_digits", "n_latin_digits", "n_danda"):
        rates[f"{col}>0"] = {"all": float((feat[col] > 0).mean()), "toxic": float((feat.loc[y == 1, col] > 0).mean()),
                             "non_toxic": float((feat.loc[y == 0, col] > 0).mean())}
    rates["mean_latin_share_of_letters"] = {"all": float(feat.latin_share_of_letters.mean()),
                                            "toxic": float(feat.loc[y == 1, "latin_share_of_letters"].mean()),
                                            "non_toxic": float(feat.loc[y == 0, "latin_share_of_letters"].mean())}
    rates["mean_punct"] = {"all": float(feat.n_punct.mean()), "toxic": float(feat.loc[y == 1, "n_punct"].mean()),
                           "non_toxic": float(feat.loc[y == 0, "n_punct"].mean())}
    out["rates_by_class"] = rates
    anom, anom_ex = E.orthography_anomalies(train[C.TEXT])
    csv(anom, C.EDA / "orthography_anomalies.csv")
    csv(anom_ex, C.EDA / "orthography_anomaly_examples.csv")
    eff, eff_ex = E.preprocessing_effects(train[C.TEXT], train.pair_id)
    csv(eff, C.PREP / "preprocessing_effects_train.csv")
    csv(eff_ex, C.PREP / "preprocessing_before_after_examples.csv")
    # row-block structure
    blocks = E.row_blocks(train)
    csv(blocks, C.EDA / "row_block_label_structure.csv")
    csv(E.block_text_profile(train, feat), C.EDA / "row_block_text_profile.csv")
    out["row_blocks"] = {"n_blocks": int(len(blocks)), "toxic_rate_min": float(blocks.toxic_rate.min()),
                         "toxic_rate_max": float(blocks.toxic_rate.max()),
                         "blocks_all_toxic_ge_0.95": int((blocks.toxic_rate >= 0.95).sum()),
                         "blocks_all_non_toxic_le_0.05": int((blocks.toxic_rate <= 0.05).sum())}
    # paired analysis
    pf, ps, pex = E.paired(train)
    pf.insert(0, "pair_id", train.pair_id.values)
    csv(pf, C.EDA / "paired_features_train.csv")
    csv(pex, C.EDA / "paired_conversion_examples_train.csv")
    csv(E.english_loanword_probe(train), C.EDA / "paired_english_word_probe.csv")
    out["paired"] = ps
    out["seconds"] = round(time.time() - t0, 1)
    save_json(out, C.EDA / "eda_summary.json")
    log(f"EDA done in {out['seconds']}s")
    return out


# =============================================================================================
def stage_tokenization(d: dict) -> dict:
    from . import tokenization as T
    from . import unicode_prep as U
    t0 = time.time()
    train = d["train"]
    D.assert_no_test(train)
    out = {"scope": "official training partition"}
    p1_texts = U.preprocess_many(train[C.TEXT], "P1")
    csv(T.simple_segmenters(p1_texts), C.TOKENIZATION / "simple_segmenters.csv")
    char_lens = np.array([len(t) for t in p1_texts])
    out["charcnn_max_len"] = T.choose_max_len(char_lens, T.CHAR_LENGTHS)
    out["charcnn_truncation"] = {L: float(np.mean(char_lens > L)) for L in T.CHAR_LENGTHS}
    summ, trunc, probes, lens_tab = [], [], [], {}
    for key in ("xlmr", "banglabert", "l3cube_bengali_bert", "sagor_bangla_bert"):
        tok = T.load_tokenizer(key)
        texts = U.preprocess_many(train[C.TEXT], T.TOKENIZER_PREP[key])
        s, tr, lens = T.analyse(tok, key, texts, train)
        s["selected_max_len"] = T.choose_max_len(lens)
        summ.append(s); trunc.append(tr); probes.append(T.probe_table(tok, key))
        lens_tab[key] = lens
        # Banglish comparison for the cross-script tokenizer (paired fragmentation)
        if key == "xlmr":
            bl = U.preprocess_many(train[C.PAIR_TEXT], "P0")
            sb, _, lb = T.analyse(tok, key, bl, train)
            out["xlmr_banglish_same_pairs"] = {k: sb[k] for k in ("mean_tokens", "median_tokens", "p95", "p99",
                                                                  "tokens_per_word", "words_split_into_multiple_pieces")}
            lens_tab["xlmr_banglish"] = lb
        log(f"tokenizer {key}: mean {s['mean_tokens']:.1f}, p99 {s['p99']:.0f}, max_len {s['selected_max_len']}")
    sdf = pd.DataFrame(summ)
    csv(sdf, C.TOKENIZATION / "tokenizer_summary.csv")
    csv(pd.concat(trunc), C.TOKENIZATION / "tokenizer_truncation_by_label.csv")
    csv(pd.concat(probes), C.TOKENIZATION / "tokenizer_probes.csv")
    L = pd.DataFrame({k: pd.Series(v) for k, v in lens_tab.items()})
    L["chars_p1"] = pd.Series(char_lens)
    L.insert(0, "pair_id", train.pair_id.values)
    L.insert(1, "is_toxic", train[C.BINARY].values)
    csv(L, C.TOKENIZATION / "train_sequence_lengths.csv")
    out["selected_max_len"] = dict(zip(sdf.tokenizer, sdf.selected_max_len))
    out["seconds"] = round(time.time() - t0, 1)
    save_json(out, C.TOKENIZATION / "tokenization_summary.json")
    return out
