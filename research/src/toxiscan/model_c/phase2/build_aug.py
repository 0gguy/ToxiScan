"""Build the adopted C3aug candidate (protocol section 10): full-training refit + 5-fold OOF Platt calibration.

Inside every OOF fold the augmentation uses fold-specific dictionaries/vocabulary (Model A dict_fold{k}; Model B SpellDict built
on training pairs outside fold k) and only fold-training instances are perturbed; held-out folds are scored on CLEAN text.
The final model uses the full training partition + augmentation from full-training dictionaries.
"""
from __future__ import annotations

import json
import shutil
import time

import numpy as np
import pandas as pd

from ...phase3 import dictionary as DA
from .. import data as D
from .. import postcal as PC
from . import cfg as C
from . import declog as L
from . import norm as NZ
from .dev import augment, c3_spec, fit_scorer
from .io import save_json, sha

NAME = "modelC_union_lr_aug"


def stage_build_c3aug():
    t0 = time.time()
    d = D.load()
    tr = d["train"]
    spec = c3_spec()
    n = len(tr)
    oof_b, oof_m = np.zeros(n), np.zeros((n, len(C.LABELS)))
    audit = []
    for k in range(5):
        trk, vak = tr[tr.fold != k], tr[tr.fold == k]
        nzk = NZ.make_fold(k, d)
        aug = augment(trk, DA.clusters_from(NZ.banglish_dict(str(k))), nzk.b)
        assert not (set(aug.pair_id) & set(vak.pair_id))
        audit.append({"fold": k, "n_train_instances": len(trk), "n_aug": len(aug), "aug_equal_heldout_text": len(set(aug.text) & set(vak.text)),
                      "groups_shared_with_heldout": len(set(trk.group_id) & set(vak.group_id))})
        sc = fit_scorer(pd.concat([trk, aug[trk.columns]], ignore_index=True), spec=spec)
        sb, sm, _ = sc.logits(vak.text.tolist())
        m = (tr.fold == k).values
        oof_b[m], oof_m[m] = sb, sm
    np.savez(C.PREDICTIONS / f"oof__{NAME}.npz", instance_id=np.asarray(tr.instance_id.values, dtype="U"), binary=oof_b, multilabel=oof_m)
    res = PC.fit_post(oof_b, tr[C.BINARY].values, oof_m, tr[C.LABELS].values, tr.fold.values, "platt", "log_odds", tr.script.values, unified=True)
    full_nz = NZ.make("full", "N1", d)
    aug = augment(tr, DA.clusters_from(NZ.banglish_dict("full")), full_nz.b)
    t1 = time.perf_counter()
    sc = fit_scorer(pd.concat([tr, aug[tr.columns]], ignore_index=True), spec=spec)
    fit_s = time.perf_counter() - t1
    out = C.MODELS / NAME
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    import joblib
    for task, p in sc.pipes.items():
        joblib.dump(p, out / f"{task}.joblib", compress=3)
    (out / "model_config.json").write_text(json.dumps({
        "arch": "classical", "family": "C3", "family_id": "modelC_union_lr", "description": "C3 union word+char_wb TF-IDF LR + dual-script augmentation",
        "condition": "T3", "score_type": "log_odds", "labels": C.LABELS, "binary_target": C.BINARY,
        "binary_definition": "1 if any of the nine toxic labels is 1", "text_input": "one text instance (any script)",
        "prep": spec["prep"], "emoji": spec["emoji"], "hyperparameters": {k: list(v) for k, v in spec["hp"].items()},
        "augmentation": {"salt": "mc2-aug", "per_instance": "at most one SYN-or-TYP S1-or-S2 variant (group/severity by hash)",
                         "banglish_generator": "Model A p3-perturb-1.0", "bangla_generator": "Model B mb2-perturb-1.0",
                         "n_original_instances": len(tr), "n_augmented_instances": len(aug),
                         "aug_by_script": aug.script.value_counts().to_dict()},
        "fitting_data": f"all official training instances ({len(tr)}) + {len(aug)} synthetic variants (same pairs/labels)",
        "calibration_data": "out-of-fold scores (5 pair-level group-aware folds; fold-internal augmentation/dictionaries)",
        "split_fingerprint": C.SPLIT_FINGERPRINT, "model_version": f"modelC-{NAME}", "seed": C.SEED, "refit_seconds": fit_s},
        indent=1), encoding="utf-8")
    PC._write_post(out, res, {"arch": "classical", "condition": "T3"})
    rep = {"oof_audit": audit, "policy": res["policy"], "K1_rule": res.get("K1_rule"), "crossfit_by_script_K0": res["crossfit_by_script_K0"],
           "n_aug_full": len(aug), "seconds": round(time.time() - t0, 1), "bundle_files": {p.name: sha(p) for p in sorted(out.iterdir())}}
    save_json(rep, C.METRICS / f"build__{NAME}.json")
    L.decision("MC2-DEC-C3AUG-BUILT", f"{NAME} built (full training + augmentation; OOF Platt calibration)", policy=res["policy"])
    return {k: rep[k] for k in ("oof_audit", "policy", "K1_rule", "crossfit_by_script_K0", "n_aug_full", "seconds")}
