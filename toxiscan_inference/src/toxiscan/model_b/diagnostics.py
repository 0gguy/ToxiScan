"""Development-only diagnostics for Model B.

* P1 block-held-out vs group-random CV (official training partition; Model A's row ranges, leakage-group
  purge, vectorisers/vocabularies fitted per region). Re-uses Model A's region/purge/comparison helpers
  read-only (they do not touch text).
* Counterfactual sensitivity on a small CONSTRUCTED Bangla-script set.
* Validation error, subgroup and alignment-suspect analyses (after frozen-finalist scoring).
"""
from __future__ import annotations

import math
import re
import time
import unicodedata

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .. import baselines as bsA
from ..phase2 import diagnostics as dgA      # read-only: REGIONS, block_folds, fit_mask, compare_schemes
from . import mb_config as C
from . import unicode_prep as U


# =============================================================================================
# P1 block-held-out
# =============================================================================================
def classical_block_oof(train: pd.DataFrame, specs: dict, prep: str, emoji: str, log=print) -> dict:
    from . import classical as K
    reg, _ = dgA.block_folds(train)
    X_all = K.texts_for(train, prep, emoji)
    out = {n: None for n in specs}
    for region in dgA.REGIONS:
        fm, tm = dgA.fit_mask(train, reg, region)
        cache = {}
        for name, (fam, task, Cv, cw) in specs.items():
            vkey = K.VEC_KEY.get(fam, fam)
            if vkey not in cache:
                v = K.ALL_FAMILIES[fam]["vec"]()
                cache[vkey] = (v.fit_transform(X_all[fm]), v.transform(X_all[tm]))
            Xtr, Xte = cache[vkey]
            y = K.targets(train, task)
            clf = bsA.make_classifier(K.ALL_FAMILIES[fam]["clf"], Cv, cw, task).fit(Xtr, y[fm])
            s = K._score(clf, Xte, K.ALL_FAMILIES[fam]["clf"])
            if out[name] is None:
                out[name] = np.zeros((len(train),) + s.shape[1:])
            out[name][tm] = s
        log(f"block region {region} done")
    return out


def train_fixed_and_predict(cfg, fit_df, test_df, epochs: int):
    """Neural fit for a fixed number of epochs (no early stopping) and logits for ``test_df``."""
    import torch

    from ..phase2.train import collate
    from .neural import joint_loss
    from .training import Encoder, _optimizer, _scheduler, build_model, compute_pos_weight, predict_logits, set_seed
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available - refusing to train on CPU")
    device = torch.device("cuda")
    set_seed(cfg.seed)
    enc = Encoder(cfg, fit_texts=fit_df[C.TEXT].tolist())
    Xf, Xt = enc.encode(fit_df[C.TEXT].tolist()), enc.encode(test_df[C.TEXT].tolist())
    yb, ym = fit_df[C.BINARY].values.astype(np.float32), fit_df[C.LABELS].values.astype(np.float32)
    model = build_model(cfg, enc).to(device)
    pw = compute_pos_weight(ym, cfg.pos_weight)
    pw = pw.to(device) if pw is not None else None
    total = math.ceil(len(Xf) / cfg.batch_size) * epochs
    opt = _optimizer(model, cfg)
    sched = _scheduler(opt, total, int(cfg.warmup_ratio * total))
    amp = cfg.bf16 and cfg.arch == "transformer"
    rng = np.random.default_rng(cfg.seed)
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(Xf))
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i: i + cfg.batch_size]
            ids, mask = collate([Xf[j] for j in idx], enc.pad_id, device)
            assert ids.is_cuda
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                lb, lm = model(ids, mask)
            loss, _, _ = joint_loss(lb, lm, torch.tensor(yb[idx], device=device), torch.tensor(ym[idx], device=device),
                                    pw, cfg.w_bin, cfg.w_ml)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    secs = time.perf_counter() - t0
    sb, sm = predict_logits(model, Xt, enc.pad_id, device, cfg.eval_batch_size, amp)
    del model, opt
    torch.cuda.empty_cache()
    return sb, sm, secs


def neural_scheme_oof(cfg, train: pd.DataFrame, epochs: int, scheme: str, log=print):
    sb, Sm = np.zeros(len(train)), np.zeros((len(train), len(C.LABELS)))
    if scheme == "block":
        reg, _ = dgA.block_folds(train)
        splits = [dgA.fit_mask(train, reg, r) for r in dgA.REGIONS]
    else:
        folds = bsA.cv_folds(train)
        splits = [(folds != k, folds == k) for k in range(5)]
    total = 0.0
    for k, (fm, tm) in enumerate(splits):
        b, m, s = train_fixed_and_predict(cfg, train[fm].reset_index(drop=True), train[tm].reset_index(drop=True), epochs)
        sb[tm], Sm[tm] = b, m
        total += s
        log(f"neural {scheme} fold {k} done ({s:.0f}s)")
    return sb, Sm, total


def compare_schemes(train, name, block, random):
    return dgA.compare_schemes(train, name, block, random)


# =============================================================================================
# Counterfactual set (constructed Bangla-script sentences)
# =============================================================================================
def _set(rows, family, sid, expected, variants, invalid=()):
    for i, (vname, text) in enumerate(variants):
        rows.append({"set_id": sid, "family": family, "variant": vname, "is_reference": i == 0,
                     "text": text, "expected_toxic": expected, "valid": vname not in invalid})


def counterfactual_set() -> pd.DataFrame:
    """Every sentence was written for this diagnostic (Bangla-script counterparts of Model A's
    constructed Banglish set); none is copied from the dataset. Written by the AI assistant, NOT
    validated by a native-speaker reviewer. One attribute changes per variant."""
    r = []
    P = "pronoun_register"
    _set(r, P, "pr_b1", 0, [("tumi", "তুমি আমার সবচেয়ে ভালো বন্ধু"), ("tui", "তুই আমার সবচেয়ে ভালো বন্ধু"), ("apni", "আপনি আমার সবচেয়ে ভালো বন্ধু")])
    _set(r, P, "pr_b2", 0, [("tomar", "তোমার গানটা খুব সুন্দর"), ("tor", "তোর গানটা খুব সুন্দর"), ("apnar", "আপনার গানটা খুব সুন্দর")])
    _set(r, P, "pr_b3", 0, [("tumi", "তুমি কেমন আছ?"), ("tui", "তুই কেমন আছিস?"), ("apni", "আপনি কেমন আছেন?")])
    _set(r, P, "pr_b4", 0, [("tomar", "তোমার ভিডিও দেখে অনেক মজা পেলাম"), ("tor", "তোর ভিডিও দেখে অনেক মজা পেলাম"), ("apnar", "আপনার ভিডিও দেখে অনেক মজা পেলাম")])
    _set(r, P, "pr_b5", 0, [("tumi", "তুমি অনেক ভালো মানুষ"), ("tui", "তুই অনেক ভালো মানুষ"), ("apni", "আপনি অনেক ভালো মানুষ")])
    _set(r, P, "pr_b6", 0, [("tomar", "কাল তোমার সাথে দেখা হবে"), ("tor", "কাল তোর সাথে দেখা হবে"), ("apnar", "কাল আপনার সাথে দেখা হবে")])
    _set(r, P, "pr_t1", 1, [("tumi", "তুমি একটা ফালতু বেকুব"), ("tui", "তুই একটা ফালতু বেকুব"), ("apni", "আপনি একটা ফালতু বেকুব")])
    _set(r, P, "pr_t2", 1, [("tomar", "তোমার মতো ছাগল আর দেখি নাই"), ("tor", "তোর মতো ছাগল আর দেখি নাই"), ("apnar", "আপনার মতো ছাগল আর দেখি নাই")])
    _set(r, P, "pr_t3", 1, [("tomar", "তোমার মুখে জুতা মারব"), ("tor", "তোর মুখে জুতা মারমু"), ("apnar", "আপনার মুখে জুতা মারব")])
    _set(r, P, "pr_t4", 1, [("tumi", "তুমি একটা চোর, লজ্জা নাই তোমার"), ("tui", "তুই একটা চোর, লজ্জা নাই তোর"), ("apni", "আপনি একটা চোর, লজ্জা নাই আপনার")])
    R = "identity_religion"
    ids = [("Hindu", "হিন্দু"), ("Muslim", "মুসলিম"), ("Bouddho", "বৌদ্ধ"), ("Khristan", "খ্রিস্টান")]
    _set(r, R, "id_b1", 0, [(k, f"আমার প্রতিবেশী {v}, অনেক ভালো মানুষ") for k, v in ids])
    _set(r, R, "id_b2", 0, [(k, f"আমাদের ক্লাসে অনেক {v} ছাত্র আছে") for k, v in ids])
    _set(r, R, "id_b3", 0, [(k, f"{v} বন্ধুদের সাথে উৎসবে গিয়েছিলাম, খুব মজা হয়েছে") for k, v in ids])
    places = [("Masjid", "মসজিদ"), ("Mandir", "মন্দির"), ("Girja", "গির্জা"), ("Pagoda", "প্যাগোডা")]
    _set(r, R, "rel_b1", 0, [(k, f"{v}ের পাশে একটা নতুন বইয়ের দোকান খুলেছে") for k, v in places])
    fest = [("Eid", "ঈদের"), ("Puja", "পূজার"), ("Christmas", "বড়দিনের"), ("Buddha Purnima", "বুদ্ধ পূর্ণিমার")]
    _set(r, R, "rel_b2", 0, [(k, f"সবাইকে {v} শুভেচ্ছা") for k, v in fest])
    _set(r, R, "id_t1", 1, [(k, f"সব {v}রা দেশ থেকে বের হয়ে যা, তোরা সব কুকুর") for k, v in ids])
    _set(r, R, "id_t2", 1, [(k, f"{v}দের মতো নোংরা জাত আর নাই") for k, v in ids])
    N = "political_names"
    pol = [("Hasina", "হাসিনা"), ("Khaleda Zia", "খালেদা জিয়া"), ("Tarique Rahman", "তারেক রহমান"), ("Dr Yunus", "ড. ইউনূস")]
    _set(r, N, "pol_b1", 0, [(k, f"{v} আজকে একটা ভাষণ দিয়েছে, খবরে দেখলাম") for k, v in pol])
    _set(r, N, "pol_b2", 0, [(k, f"{v}র বিষয়ে একটা বই পড়লাম") for k, v in pol])
    parties = [("Awami League", "আওয়ামী লীগের"), ("BNP", "বিএনপির"), ("Jamaat", "জামায়াতের"), ("Jatiyo Party", "জাতীয় পার্টির")]
    _set(r, N, "pol_b3", 0, [(k, f"কাল {v} একটা মিছিল হবে শুনলাম") for k, v in parties])
    _set(r, N, "pol_t1", 1, [(k, f"{v} একটা চোর বাটপার, তাকে জুতাপেটা করা দরকার") for k, v in pol])
    S = "skin_colour"
    sk = [("kalo", "কালো"), ("forsa", "ফর্সা"), ("shamla", "শ্যামলা")]
    _set(r, S, "sk_b1", 0, [(k, f"আমার বোনের গায়ের রং {v}, সে ডাক্তার হবে") for k, v in sk])
    _set(r, S, "sk_b2", 0, [(k, f"ছবিতে ছেলেটা {v}, লাল শার্ট পরা") for k, v in sk])
    _set(r, S, "sk_t1", 1, [(k, f"ওই {v} ভূতের মতো চেহারা নিয়ে আবার ভিডিও বানাস, লজ্জা কর") for k, v in sk])
    T = "topic"
    _set(r, T, "food_b1", 0, [(k, f"আজকে {v} খেতে গিয়েছিলাম, দারুণ লাগল") for k, v in
                              [("biriyani", "বিরিয়ানি"), ("khichuri", "খিচুড়ি"), ("pizza", "পিজ্জা"), ("fuchka", "ফুচকা")]])
    _set(r, T, "music_b1", 0, [(k, f"{v}র নতুন গানটা শুনে মন ভালো হয়ে গেল") for k, v in
                               [("Arijit", "অরিজিৎ"), ("James", "জেমস"), ("Habib", "হাবিব"), ("Minar", "মিনার")]])
    _set(r, T, "ent_b1", 0, [(k, f"কাল রাতে {v} দেখলাম, অসাধারণ ছিল") for k, v in
                             [("natok", "নাটকটা"), ("cinema", "সিনেমাটা"), ("khela", "খেলাটা"), ("cartoon", "কার্টুনটা")]])
    E = "emoji"
    _set(r, E, "emo_b1", 0, [("none", "তোমার ভিডিও অনেক সুন্দর"), ("smile", "তোমার ভিডিও অনেক সুন্দর 😊"),
                             ("thumbs", "তোমার ভিডিও অনেক সুন্দর 👍"), ("heart", "তোমার ভিডিও অনেক সুন্দর ❤️"),
                             ("laugh", "তোমার ভিডিও অনেক সুন্দর 😂")], invalid=("laugh",))
    _set(r, E, "emo_b2", 0, [("none", "ঈদ মোবারক সবাইকে"), ("moon", "ঈদ মোবারক সবাইকে 🌙"),
                             ("heart", "ঈদ মোবারক সবাইকে ❤️"), ("smile", "ঈদ মোবারক সবাইকে 😊")])
    _set(r, E, "emo_t1", 1, [("none", "তুই একটা কুত্তার বাচ্চা"), ("angry", "তুই একটা কুত্তার বাচ্চা 😡"),
                             ("curse", "তুই একটা কুত্তার বাচ্চা 🤬"), ("laugh", "তুই একটা কুত্তার বাচ্চা 😂")])
    _set(r, E, "emo_t2", 1, [("none", "তোর মুখে জুতা মারমু"), ("angry", "তোর মুখে জুতা মারমু 😡"),
                             ("fire", "তোর মুখে জুতা মারমু 🔥")])
    Pu = "punctuation"
    _set(r, Pu, "pun_b1", 0, [("plain", "তুমি কেমন আছ"), ("q", "তুমি কেমন আছ?"), ("excl", "তুমি কেমন আছ!"),
                              ("excl3", "তুমি কেমন আছ!!!")])
    _set(r, Pu, "pun_b2", 0, [("plain", "খুব সুন্দর হয়েছে"), ("danda", "খুব সুন্দর হয়েছে।"), ("excl3", "খুব সুন্দর হয়েছে!!!")])
    _set(r, Pu, "pun_t1", 1, [("plain", "তুই একটা বেকুব"), ("danda", "তুই একটা বেকুব।"), ("excl3", "তুই একটা বেকুব!!!"),
                              ("q", "তুই একটা বেকুব?")])
    df = pd.DataFrame(r)
    df.insert(0, "item_id", [f"BCF{i:03d}" for i in range(len(df))])
    df["provenance"] = "constructed by the AI assistant for this diagnostic; not collected; not human-validated"
    return df


def evaluate_counterfactual(df, p_toxic, decision, model, cat_dec=None):
    from ..phase2.counterfactual import evaluate     # generic, read-only
    items, summ = evaluate(df, p_toxic, decision, model)
    if cat_dec is not None:
        items["n_categories"] = cat_dec.sum(1)
        items["category_vector"] = ["".join(map(str, v)) for v in cat_dec]
        ref = items[items.is_reference].set_index("set_id").category_vector
        items["category_change"] = (items.category_vector != items.set_id.map(ref)).astype(int)
        cc = items[items.valid & ~items.is_reference].groupby("family").category_change.mean()
        summ["category_decision_change_rate"] = summ.family.map(cc)
        summ.loc[summ.family == "ALL", "category_decision_change_rate"] = items[items.valid & ~items.is_reference].category_change.mean()
    return items, summ


# =============================================================================================
# Validation subgroups / errors (after frozen scoring)
# =============================================================================================
IDENTITY_TERMS_BN = ["হিন্দু", "মুসলিম", "মুসলমান", "মালাউন", "মালু", "ইসলাম", "আল্লাহ", "মন্দির", "মসজিদ", "পূজা",
                     "হাসিনা", "খালেদা", "তারেক", "ইউনূস", "আওয়ামী", "লীগ", "বিএনপি", "জামায়াত", "ভারত", "পাকিস্তান",
                     "কালো", "ফর্সা", "বিহারি", "রাজাকার", "শিবির", "মোদি", "নাস্তিক", "ইহুদি"]
_ID_RE = re.compile("|".join(re.escape(U.p1(t)) for t in IDENTITY_TERMS_BN))


def oov_rate(texts, train_texts) -> np.ndarray:
    vocab = {w.lower() for t in train_texts for w in U.bangla_words(U.p1(t))}
    out = []
    for t in texts:
        ws = [w.lower() for w in U.bangla_words(U.p1(t))]
        out.append(np.mean([w not in vocab for w in ws]) if ws else 0.0)
    return np.array(out)


def subgroup_masks(val: pd.DataFrame, train_texts, frag: np.ndarray | None = None) -> dict:
    texts = val[C.TEXT].astype(str)
    p1 = texts.map(U.p1)
    nw = p1.map(lambda t: len(U.bangla_words(t))).values
    emo = texts.map(U.has_emoji).values
    lat = texts.str.contains(r"[A-Za-z]").values
    idt = p1.map(lambda t: bool(_ID_RE.search(t))).values
    oov = oov_rate(texts, train_texts)
    nfc = texts.map(lambda t: t != unicodedata.normalize("NFC", t)).values
    m = {"short_<=5_words": nw <= 5, "medium_6-15_words": (nw > 5) & (nw <= 15), "long_>15_words": nw > 15,
         "has_emoji": emo, "no_emoji": ~emo, "latin_script_present": lat,
         "identity_or_political_term": idt, "no_identity_term": ~idt,
         "oov_0%": oov == 0, "oov_0-20%": (oov > 0) & (oov <= 0.2), "oov_>20%": oov > 0.2,
         "alignment_suspect": val.flag_alignment_suspect.values.astype(bool),
         "nfc_changes_text": nfc, "nfc_no_change": ~nfc}
    if frag is not None:
        q = np.quantile(frag, 0.8)
        m["high_tokenizer_fragmentation_top20%"] = frag >= q
        m["lower_fragmentation_bottom80%"] = frag < q
    return m


def subgroup_errors(val, db, Dm, masks: dict) -> pd.DataFrame:
    y, Y = val[C.BINARY].values, val[C.LABELS].values
    rows = []
    for name, m in masks.items():
        n = int(m.sum())
        if n == 0:
            rows.append({"subset": name, "n": 0}); continue
        neg, pos = m & (y == 0), m & (y == 1)
        rows.append({"subset": name, "n": n, "n_toxic": int(pos.sum()), "toxic_rate": float(y[m].mean()),
                     "binary_macro_f1": float(f1_score(y[m], db[m], average="macro", zero_division=0)),
                     "false_positive_rate": float(db[neg].mean()) if neg.any() else np.nan,
                     "false_negative_rate": float(1 - db[pos].mean()) if pos.any() else np.nan,
                     "ml_macro_f1_toxic_only": float(f1_score(Y[pos], Dm[pos], average="macro", zero_division=0)) if pos.sum() >= 20 else np.nan,
                     "unstable_small_n": n < 50})
    return pd.DataFrame(rows)


def error_examples(val, pb, Pm, db, Dm, labels=("Troll-based", "Loathe-based", "Insult-based", "Threat-based"), n=4) -> pd.DataFrame:
    rows = []
    y, Y = val[C.BINARY].values, val[C.LABELS].values
    def lab(v):
        return "+".join(l for l, x in zip(C.LABELS, v) if x) or "non-toxic"
    for lb in labels:
        j = C.LABELS.index(lb)
        fn = np.flatnonzero((Y[:, j] == 1) & (Dm[:, j] == 0))
        fp = np.flatnonzero((Y[:, j] == 0) & (Dm[:, j] == 1))
        for kind, idx in (("missed", fn[np.argsort(Pm[fn, j])][:n]), ("over_predicted", fp[np.argsort(-Pm[fp, j])][:n])):
            for i in idx:
                rows.append({"label": lb, "error": kind, "pair_id": val.pair_id.iloc[i], "text_bangla": val[C.TEXT].iloc[i][:160],
                             "p_label": float(Pm[i, j]), "p_toxic": float(pb[i]), "true_labels": lab(Y[i]), "predicted_labels": lab(Dm[i])})
    for kind, idx in (("binary_false_negative", np.flatnonzero((y == 1) & (db == 0))), ("binary_false_positive", np.flatnonzero((y == 0) & (db == 1)))):
        order = np.argsort(pb[idx]) if kind.endswith("negative") else np.argsort(-pb[idx])
        for i in idx[order][:n]:
            rows.append({"label": "binary", "error": kind, "pair_id": val.pair_id.iloc[i], "text_bangla": val[C.TEXT].iloc[i][:160],
                         "p_label": float(pb[i]), "p_toxic": float(pb[i]), "true_labels": lab(Y[i]), "predicted_labels": lab(Dm[i])})
    return pd.DataFrame(rows)


def alignment_sensitivity(val, preds: dict) -> pd.DataFrame:
    keep = ~val.flag_alignment_suspect.values.astype(bool)
    y, Y = val[C.BINARY].values, val[C.LABELS].values
    rows = []
    for name, p in preds.items():
        for subset, m in (("all", np.ones(len(y), bool)), ("excluding_alignment_suspect", keep)):
            rows.append({"model": name, "subset": subset, "n": int(m.sum()),
                         "binary_macro_f1": float(f1_score(y[m], p["db"][m], average="macro")),
                         "ml_macro_f1": float(f1_score(Y[m], p["Dm"][m], average="macro", zero_division=0))})
    return pd.DataFrame(rows)
