"""Scorer adapters for the frozen Model B / Model C candidates - thin wrappers around EXACTLY the loaders their validation batches
used (no new scoring code):

  Model B: model_b/phase2/valstages.load(name, device="cpu") -> dev.predict(scorer, post, texts)
           (R9c / F5c: NeuralScorer, truncation at 128 tokens, CPU fp32; B2b_aug: classical)
  Model C: model_c/scoring.load_bundle_scorer(bundle, "cpu", "fp32") -> scorer.logits -> Post.apply (K0)
           (C3aug / C4: classical; R9: XLM-R windows, max logit, then calibration)

Every adapter returns probabilities, decisions and a per-text long-input flag. Precision: CPU float32 for all neural candidates
(the reference precision of both prompts). Loading a scorer never reads held-out content.
"""
from __future__ import annotations

import json

import numpy as np

MODEL_B = ("R9c", "B2b_aug", "F5c")
MODEL_C = {"C3aug": "artifacts/model_c/phase2/models/modelC_union_lr_aug", "C4": "artifacts/model_c/phase1/models/modelC_union_svm",
           "R9": "artifacts/model_c/phase2/models/mc2_xlmr_T3_ep16_s42"}


class Pred(dict):
    """keys: pb (n,), Pm (n,9), db (n,), Dm (n,9), long (n,) bool"""


class BScorer:
    script_scope = ("bangla",)

    def __init__(self, name: str):
        from ...model_b.phase2 import dev as V
        from ...model_b.phase2 import valstages as VS
        self.name, self.V = name, V
        self.sc, self.post = VS.load(name, device="cpu")
        self.neural = getattr(self.sc, "kind", "") == "neural"

    def predict(self, texts) -> Pred:
        texts = [str(t) for t in texts]
        pb, Pm, db, Dm = self.V.predict(self.sc, self.post, texts)
        if self.neural:
            enc = self.sc.encoder
            lens = np.array([len(x) for x in enc.tok(enc.prep(texts), truncation=False)["input_ids"]]) if texts else np.zeros(0)
            long = lens > enc.cfg.max_len                         # == Model B's own n_truncated rule
        else:
            long = np.zeros(len(texts), bool)
        return Pred(pb=np.asarray(pb, float), Pm=np.asarray(Pm, float), db=np.asarray(db, int), Dm=np.asarray(Dm, int), long=long)


class CScorer:
    script_scope = ("banglish", "bangla")

    def __init__(self, name: str, root):
        from ...model_c.scoring import load_bundle_scorer
        self.name = name
        self.sc, self.post, self.cfg = load_bundle_scorer(root / MODEL_C[name], "cpu", "fp32")

    def predict(self, texts) -> Pred:
        texts = [str(t) for t in texts]
        sb, sm, nw = self.sc.logits(texts)
        pb, Pm, db, Dm = self.post.apply(np.asarray(sb, float), np.asarray(sm, float))
        return Pred(pb=pb, Pm=Pm, db=db, Dm=Dm, long=np.asarray(nw) > 1)


def real_factories() -> dict:
    from .. import cfg as F
    f = {n: (lambda n=n: BScorer(n)) for n in MODEL_B}
    f.update({n: (lambda n=n: CScorer(n, F.ROOT)) for n in MODEL_C})
    return f


def real_normalisers(data) -> dict:
    """Advisory N1 normalisers (frozen, full-training dictionaries): Model B SpellDict N1 (Bangla) and Model C's script-aware N1.
    Built from the TRAINING partition only, after the guards have passed."""
    from ...model_c import data as DC
    from ...model_c.phase2 import norm as NZ
    d = DC.load()
    nz = NZ.make("full", "N1", d)
    sd = data._bn_dict if getattr(data, "_bn_dict", None) is not None else nz.b
    return {"B_N1": lambda ts: sd.normalise_many([str(t) for t in ts], "N1"), "C_N1": nz.many}


def real_split_check() -> list[str]:
    from ...model_b import data as DB
    r = DB.verify_split()
    return [] if r.get("all_ok") else [f"shared split verification failed: {json.dumps(r, default=str)[:300]}"]


def real_bundle_checks() -> list[str]:
    """Model B / Model C frozen bundle hashes recomputed with their OWN hash functions (incl. referenced neural weights)."""
    from .. import cfg as F
    from ...model_b.phase2 import valstages as VS
    from ...model_c.valstage import bundle_hashes
    errs = []
    fb = json.loads(F.B_FROZEN.read_text(encoding="utf-8"))
    for n in MODEL_B:
        if VS._bundle_hashes(n) != fb["candidates"][n]["bundle_hashes"]:
            errs.append(f"Model B bundle {n} changed after freeze")
    fc = json.loads(F.C_FROZEN.read_text(encoding="utf-8"))
    for n, rel in MODEL_C.items():
        if fc["candidates"][n]["bundle"] != rel or bundle_hashes(F.ROOT / rel) != fc["candidates"][n]["bundle_hashes"]:
            errs.append(f"Model C bundle {n} changed after freeze")
    return errs
