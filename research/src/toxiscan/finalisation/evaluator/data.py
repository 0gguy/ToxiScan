"""Held-out data access for the coordinated evaluator. EVERY method that touches held-out content first requires the ledger state
'started' (so the append-only start record always precedes content access) and appends to ctx.access_log.

* test pairs: artifacts/data/paired_dataset_clean.csv rows with partition == 'test' (Model A's own loader rule); ids verified
  against the split manifest; count verified against the frozen inventory.
* Model A: SAVED predictions only (allow_pickle=False, pair-id order verified); decisions = EACH system's own frozen thresholds (rev1).
* Banglish perturbations: Model A's SAVED test_perturbations.csv (p3-perturb-1.0, full-training dictionary) - reused for Model C
  so Model A and Model C see identical perturbed texts; row order verified against Model A's bench predictions.
* Bangla perturbations: generated ONCE with Model B's frozen generator (mb2-perturb-1.0) and the full-training SpellDict
  (verified equal to Model B's saved full_dictionary.json), shared by Model B and Model C.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .context import Ctx
from .ledger import Ledger

LABELS = ["Vulgar-based", "Religious-Hostility", "Troll-based", "Insult-based", "Loathe-based", "Threat-based", "Race-based",
          "Sexual-based", "Political-Chaos"]
BINARY = "is_toxic"
PAIR_COLS = ["pair_id", "group_id", "source_row", "text_banglish", "text_bangla", BINARY, *LABELS]


# Revision 1: every saved Model A system is decided with ITS OWN frozen thresholds, exactly as Model A's original evaluation did
# (phase3/analysis.py::BUNDLES + thresholds(); phase3/evaluate.py: decision = probability >= threshold, label order = LABELS).
# The saved npz files hold calibrated probabilities only (no decisions), so no calibration is applied here.
MODEL_A_THRESHOLD_FILES = {
    "B4cal": "artifacts/phase2/models/classical_B4cal/thresholds.json",
    "B3o": "artifacts/phase2/models/classical_B3o/thresholds.json",
    "B2a": "artifacts/phase2/models/classical_B2a/thresholds.json",
    "B3_matched": "artifacts/phase2/models/classical_B3_matched/thresholds.json",
    "XLMR": "artifacts/phase2/models/xlmr_E0_pw-sqrt_s42/thresholds.json",
    "B3n": "artifacts/phase3/models/classical_B3n/thresholds.json",
    "B3aug": "artifacts/phase3/models/classical_B3aug/thresholds.json",
    "ENS": "artifacts/phase3/models/ensemble_B3m_xlmr/ensemble_config.json",   # thresholds under the "thresholds" key
}


def load_model_a_thresholds(root, name: str) -> tuple[float, np.ndarray]:
    """(binary threshold, 9 category thresholds in LABELS order) for one Model A system - Model A's own rule."""
    if name not in MODEL_A_THRESHOLD_FILES:
        raise ValueError(f"no frozen threshold file registered for Model A system '{name}'")
    raw = json.loads((root / MODEL_A_THRESHOLD_FILES[name]).read_text(encoding="utf-8"))
    t = raw["thresholds"] if name == "ENS" else raw
    ml = t["multilabel_thresholds"]
    if set(ml) != set(LABELS):
        raise ValueError(f"Model A '{name}' threshold labels differ from the frozen label set")
    tb, tm = float(t["binary_threshold"]), np.array([float(ml[l]) for l in LABELS], float)
    if not (0.0 <= tb <= 1.0 and np.all((tm >= 0.0) & (tm <= 1.0))):
        raise ValueError(f"Model A '{name}' thresholds outside [0, 1]")
    return tb, tm


class AccessBeforeStartError(RuntimeError):
    pass


class ProjectData:
    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self._test = None

    # ------------------------------------------------------------------ guard
    def _require_started(self, what: str):
        if Ledger(self.ctx.ledger).state() != "started":
            raise AccessBeforeStartError(f"refusing to access {what}: the ledger has no open 'evaluation_started' record")
        self.ctx.access_log.append(("content_access", what))

    def _inventory(self) -> dict:
        return json.loads(self.ctx.inventory.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ held-out pairs
    def test_pairs(self) -> pd.DataFrame:
        if self._test is not None:
            return self._test
        self._require_started("held-out test pairs")
        inv = self._inventory()
        df = pd.read_csv(self.ctx.root / inv["data"]["paired_dataset"], encoding="utf-8-sig", keep_default_na=False,
                         dtype={"text_banglish": str, "text_bangla": str, "pair_id": str, "group_id": str})
        t = df[df["partition"] == "test"].reset_index(drop=True)
        man = pd.read_csv(self.ctx.split_manifest, encoding="utf-8-sig", keep_default_na=False, dtype={"pair_id": str})
        if len(t) != inv["data"]["n_test_pairs"]:
            raise ValueError(f"held-out size {len(t)} != frozen {inv['data']['n_test_pairs']}")
        if set(t.pair_id) != set(man.loc[man.partition == "test", "pair_id"]):
            raise ValueError("held-out pair ids differ from the split manifest")
        if t.pair_id.duplicated().any():
            raise ValueError("duplicate held-out pair ids")
        t[BINARY] = t[BINARY].astype(int)
        for l in LABELS:
            t[l] = t[l].astype(int)
        if not (t[BINARY].values == t[LABELS].values.max(1)).all():
            raise ValueError("binary label is not 'any of the nine labels'")
        self._test = t[PAIR_COLS].copy()
        return self._test

    def train_pairs(self) -> pd.DataFrame:
        """Training partition (development data; needed to rebuild the frozen Bangla perturbation dictionary)."""
        inv = self._inventory()
        df = pd.read_csv(self.ctx.root / inv["data"]["paired_dataset"], encoding="utf-8-sig", keep_default_na=False,
                         dtype={"text_banglish": str, "text_bangla": str, "pair_id": str})
        return df[df["partition"] == "train"].reset_index(drop=True)

    # ------------------------------------------------------------------ Model A saved outputs
    def model_a(self) -> dict:
        self._require_started("Model A saved held-out predictions")
        from ...phase3.io import load_scores
        inv = self._inventory()
        a = inv["model_a"]
        if a["thresholds"] != MODEL_A_THRESHOLD_FILES[a["primary"]]:
            raise ValueError("inventory threshold path for the Model A primary differs from the registered frozen file")
        per = {name: load_model_a_thresholds(self.ctx.root, name) for name in a["saved_predictions"]}
        t_bin, t_ml = per[a["primary"]]
        test = self.test_pairs()
        bench_csv = self.banglish_perturbations()
        out = {}
        for name, rec in a["saved_predictions"].items():
            base = load_scores(self.ctx.root / rec["base"], expected_ids=test.pair_id.values)
            bench = load_scores(self.ctx.root / rec["bench"], expected_ids=bench_csv.pair_id.values)
            out[name] = {"base": base, "bench": bench}
        return {"thresholds": (t_bin, t_ml), "per_system_thresholds": per, "models": out, "primary": a["primary"]}

    # ------------------------------------------------------------------ perturbations
    def banglish_perturbations(self) -> pd.DataFrame:
        if getattr(self, "_bl", None) is not None:
            return self._bl
        self._require_started("Model A saved held-out Banglish perturbations")
        inv = self._inventory()
        b = pd.read_csv(self.ctx.root / inv["perturbations"]["banglish_saved"], encoding="utf-8-sig", keep_default_na=False,
                        dtype={"pair_id": str, "original": str, "perturbed": str})
        test = self.test_pairs()
        if not set(b.pair_id) <= set(test.pair_id):
            raise ValueError("Banglish perturbations reference non-test pairs")
        orig = dict(zip(test.pair_id, test.text_banglish))
        if not all(orig[p] == o for p, o in zip(b.pair_id, b.original)):
            raise ValueError("Model A perturbation 'original' differs from held-out Banglish text")
        self._bl = b
        return b

    def bangla_perturbations(self) -> pd.DataFrame:
        if getattr(self, "_bn", None) is not None:
            return self._bn
        self._require_started("held-out Bangla perturbation generation")
        from ...model_b.phase2 import pert_bn as P
        from ...model_b.phase2 import spelldict as S
        inv = self._inventory()
        tr = self.train_pairs()
        sd = S.build(tr["text_bangla"].astype(str).tolist(), tr["text_banglish"].astype(str).tolist())
        ref = json.loads((self.ctx.root / inv["perturbations"]["bangla_dictionary_reference"]).read_text(encoding="utf-8"))
        if sd.mapping != ref["mapping"]:
            raise ValueError("rebuilt Bangla dictionary differs from Model B's frozen full-training dictionary")
        test = self.test_pairs()
        g = P.generate(test, P.Perturber(sd.counts, sd.clusters), text_col="text_bangla")
        u = P.unicode_variants(test, text_col="text_bangla")
        f = pd.DataFrame([P.fmt_variant(t, pid, fam) for pid, t in zip(test.pair_id, test.text_bangla) for fam in P.FMT_FAMILIES])
        self._bn = pd.concat([g, u, f], ignore_index=True)
        self._bn_dict = sd
        return self._bn
