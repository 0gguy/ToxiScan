"""Development-only robustness diagnostics (official training partition; validation untouched).

P1  Block-aware generalisation. The ORIGINAL ROW NUMBER defines held-out regions (it never enters a
    model). Pre-declared, label-agnostic rule: four equal-width row ranges
        R1 0-2499 | R2 2500-4999 | R3 5000-7499 | R4 7500-10233.
    For each region: every training row in it is held out; any other training row whose leakage group
    has a member in the region is purged from fitting; vectorisers / vocabularies are fitted on the
    remaining rows only. The comparison scheme is the group-random 5-fold CV used everywhere else.
    Both schemes predict every training row exactly once, so pooled metrics compare identical rows.
    Row ranges are only a proxy for collection batches; this is NOT cross-source testing.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from .. import baselines as bs
from . import classical as cl
from . import p2config as C

REGIONS = {"R1_rows_0-2499": (0, 2499), "R2_rows_2500-4999": (2500, 4999),
           "R3_rows_5000-7499": (5000, 7499), "R4_rows_7500-10233": (7500, 10233)}


def region_of(source_row: np.ndarray) -> np.ndarray:
    out = np.empty(len(source_row), dtype=object)
    for name, (lo, hi) in REGIONS.items():
        out[(source_row >= lo) & (source_row <= hi)] = name
    return out


def block_folds(train: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Returns (region label per row, purge table). Fitting rows for region R = not in R and not purged."""
    reg = region_of(train["source_row"].values)
    rows = []
    for name in REGIONS:
        test = reg == name
        groups_test = set(train.loc[test, "group_id"])
        purged = (~test) & train["group_id"].isin(groups_test).values
        rows.append({"region": name, "n_heldout": int(test.sum()), "toxic_rate": float(train.loc[test, C.BINARY].mean()),
                     "n_fit_before_purge": int((~test).sum()), "n_purged": int(purged.sum()),
                     "n_fit": int(((~test) & ~purged).sum()),
                     **{f"n_{l}": int(train.loc[test, l].sum()) for l in C.LABELS}})
    return reg, pd.DataFrame(rows)


def fit_mask(train, reg, name):
    test = reg == name
    purged = (~test) & train["group_id"].isin(set(train.loc[test, "group_id"])).values
    return (~test) & ~purged, test


def classical_block_oof(train: pd.DataFrame, specs: dict, log=print) -> dict:
    reg, _ = block_folds(train)
    texts = train[C.TEXT].values
    out = {n: None for n in specs}
    vec_for = {"B2a_charwb_LR": bs.charwb_vectorizer, "B3_word+charwb_LR": bs.word_charwb_union,
               "B4_word+charwb_SVM": bs.word_charwb_union}
    for name in REGIONS:
        fm, tm = fit_mask(train, reg, name)
        cache = {}
        for sname, (fam, task, Cval, cw) in specs.items():
            vkey = fam if fam == "B2a_charwb_LR" else "union"
            if vkey not in cache:
                v = vec_for[fam]()
                cache[vkey] = (v.fit_transform(texts[fm]), v.transform(texts[tm]))
            Xtr, Xte = cache[vkey]
            y = bs.targets(train, task)
            kind = bs.FAMILIES[fam]["clf"]
            clf = bs.make_classifier(kind, Cval, cw, task).fit(Xtr, y[fm])
            s, _ = cl._score(clf, Xte, kind)
            if out[sname] is None:
                out[sname] = np.zeros((len(train),) + s.shape[1:])
            out[sname][tm] = s
        log(f"P1 classical region {name} done")
    return out


def score_metrics(y, Y, sb, Sm) -> dict:
    """Decision at score 0 (= probability 0.5 for log-odds / logits; margin 0 for SVM)."""
    db, Dm = (sb >= 0).astype(int), (Sm >= 0).astype(int)
    r = {"n": len(y), "toxic_rate": float(y.mean()),
         "binary_macro_f1": float(skm.f1_score(y, db, average="macro", zero_division=0)),
         "binary_balanced_accuracy": float(skm.balanced_accuracy_score(y, db)) if len(np.unique(y)) > 1 else np.nan,
         "false_positive_rate": float(db[y == 0].mean()) if (y == 0).any() else np.nan,
         "false_negative_rate": float(1 - db[y == 1].mean()) if (y == 1).any() else np.nan,
         "binary_roc_auc": float(skm.roc_auc_score(y, sb)) if len(np.unique(y)) > 1 else np.nan,
         "ml_macro_f1": float(skm.f1_score(Y, Dm, average="macro", zero_division=0)),
         "ml_macro_ap": float(np.mean([skm.average_precision_score(Y[:, j], Sm[:, j])
                                       for j in range(Y.shape[1]) if Y[:, j].sum() > 0])),
         "n_labels_with_positives": int((Y.sum(0) > 0).sum())}
    tox = y == 1
    if tox.sum() > 0:
        r["ml_macro_f1_toxic_only"] = float(skm.f1_score(Y[tox], Dm[tox], average="macro", zero_division=0))
    return r


def compare_schemes(train, model_name, block_scores: tuple, random_scores: tuple) -> pd.DataFrame:
    reg = region_of(train["source_row"].values)
    y, Y = train[C.BINARY].values, train[C.LABELS].values
    rows = []
    for scheme, (sb, Sm) in (("block_heldout", block_scores), ("group_random_cv", random_scores)):
        rows.append({"model": model_name, "scheme": scheme, "region": "ALL (pooled)", **score_metrics(y, Y, sb, Sm)})
        for name in REGIONS:
            m = reg == name
            rows.append({"model": model_name, "scheme": scheme, "region": name,
                         **score_metrics(y[m], Y[m], sb[m], Sm[m])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# Neural fold training without early stopping (fixed epochs chosen in the main run)
# ------------------------------------------------------------------------------------------
def train_fixed_and_predict(cfg, fit_df: pd.DataFrame, test_df: pd.DataFrame, epochs: int):
    import math

    import torch

    from .models import joint_loss
    from .train import Encoder, _optimizer, _scheduler, build_model, collate, compute_pos_weight, predict_logits, set_seed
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
    use_amp = cfg.bf16 and cfg.arch == "transformer"
    rng = np.random.default_rng(cfg.seed)
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(Xf))
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i: i + cfg.batch_size]
            ids, mask = collate([Xf[j] for j in idx], enc.pad_id, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                lb, lm = model(ids, mask)
            loss, _, _ = joint_loss(lb, lm, torch.tensor(yb[idx], device=device), torch.tensor(ym[idx], device=device),
                                    pw, cfg.w_bin, cfg.w_ml)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    secs = time.perf_counter() - t0
    sb, sm = predict_logits(model, Xt, enc.pad_id, device, cfg.eval_batch_size, use_amp)
    del model, opt
    torch.cuda.empty_cache()
    return sb, sm, secs


def neural_scheme_oof(cfg, train: pd.DataFrame, epochs: int, scheme: str, log=print):
    """OOF logits over the official training partition for 'block' or 'random' folds."""
    sb = np.zeros(len(train)); Sm = np.zeros((len(train), len(C.LABELS)))
    if scheme == "block":
        reg, _ = block_folds(train)
        splits = [fit_mask(train, reg, name) for name in REGIONS]
    else:
        folds = bs.cv_folds(train)
        splits = [(folds != k, folds == k) for k in range(5)]
    secs = 0.0
    for k, (fm, tm) in enumerate(splits):
        b, m, s = train_fixed_and_predict(cfg, train[fm].reset_index(drop=True), train[tm].reset_index(drop=True), epochs)
        sb[tm], Sm[tm] = b, m
        secs += s
        log(f"P1 neural {cfg.name} {scheme} fold {k} done ({s:.0f}s)")
    return sb, Sm, secs
