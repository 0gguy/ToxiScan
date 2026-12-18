"""Phase 2 finalisation: diagnostics, frozen-finalist validation evaluation, analysis, figures, QA.

    .venv\\Scripts\\python.exe scripts\\p2_finalise.py [--skip-p1-transformer]

Requires the neural plan (scripts/run_phase2.py) to have completed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan import config  # noqa: E402
from toxiscan.phase2 import data, experiments as ex, figures2 as fg, p2config as C, stages  # noqa: E402
from toxiscan.utils import save_json, sha256_file  # noqa: E402

CRITERIA = ("Shortlist fixed BEFORE validation access from DEV_SEL / DEV_CAL / OOF evidence only: "
            "(1) best CharCNN configuration; (2) best Transformer configuration (seed 42); "
            "(3) classical B3o (probability-producing reference, OOF-calibrated); (4) classical B4cal "
            "(nominal Phase 1 multi-label leader, Platt-calibrated margins); (5) matched B3 trained on the "
            "neural FIT subset (same data as neural models). Primary metric multi-label macro-F1, then binary "
            "macro-F1, weak-label F1, P1/P2 robustness, calibration, consistency, efficiency.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-p1-transformer", action="store_true")
    ap.add_argument("--stage", default="all")
    args = ap.parse_args()
    d = data.load_all()
    dec = json.loads((C.CONFIGS / "selection_decisions.json").read_text())
    tf, cc = dec["transformer_final"], dec["charcnn_final"]
    finalists = {
        cc: C.MODELS / cc,
        tf: C.MODELS / tf,
        "classical_B3o": C.MODELS / "classical_B3o",
        "classical_B4cal": C.MODELS / "classical_B4cal",
        "classical_B3_matched": C.MODELS / "classical_B3_matched",
    }
    st = args.stage

    # ---- P1 neural block-aware diagnostics (training partition only) ----------------------
    if st in ("all", "p1"):
        sys.path.insert(0, str(ROOT / "scripts"))
        from p2_train import parse
        for name in ([cc] + ([] if args.skip_p1_transformer else [tf])):
            if (C.DIAGNOSTICS / f"p1_block_vs_random__{name}.csv").exists():
                continue
            rj = json.loads((C.METRICS / f"run__{name}.json").read_text())
            cfgd = rj["config"]
            spec = (f"{cfgd['arch'] if cfgd['arch']=='charcnn' else cfgd['hf_key']}:{cfgd['preprocessing']}:"
                    f"{cfgd['pos_weight']}:{cfgd['seed']}"
                    + (f":{cfgd['lr']:g}" if cfgd['arch'] != 'charcnn' and cfgd['lr'] != 2e-5 else ""))
            stages.stage_p1_neural(d, parse(spec), epochs=int(rj["best_epoch"]))

    # ---- Frozen finalists on official validation -------------------------------------------
    if st in ("all", "val"):
        res = stages.stage_finalists({k: str(v) for k, v in finalists.items()}, d, CRITERIA)
        import pickle
        with open(C.PREDICTIONS / "validation_finalists_preds.pkl", "wb") as f:
            pickle.dump({k: {kk: np.asarray(vv) for kk, vv in v.items()} for k, v in res["preds"].items()}, f)
        stages.stage_analysis(res, d, primary=[tf, "classical_B3o"])

    # ---- Counterfactual P2 -----------------------------------------------------------------
    if st in ("all", "cf"):
        stages.stage_counterfactual({k: str(v) for k, v in finalists.items() if k != "classical_B3_matched"})

    # ---- Reload + CPU inference ------------------------------------------------------------
    if st in ("all", "cpu"):
        stages.stage_reload_and_cpu({k: str(v) for k, v in finalists.items()}, d)

    # ---- Figures ---------------------------------------------------------------------------
    if st in ("all", "fig"):
        make_figures(d, dec, finalists)


def make_figures(d, dec, finalists):
    import pickle
    val = d["val"]
    yb, Y = val[C.BINARY].values, val[C.LABELS].values
    with open(C.PREDICTIONS / "validation_finalists_preds.pkl", "rb") as f:
        preds = pickle.load(f)
    summ = pd.read_csv(C.METRICS / "validation_finalists_summary.csv", encoding="utf-8-sig")
    ci = pd.read_csv(C.METRICS / "validation_finalists_bootstrap_ci.csv", encoding="utf-8-sig")
    per = pd.read_csv(C.METRICS / "validation_finalists_per_label.csv", encoding="utf-8-sig")
    tuned = per[per.kind == "tuned_threshold"]
    tf, cc = dec["transformer_final"], dec["charcnn_final"]
    hist_runs = [cc, tf] + [r for r in ("muril_E0_pw-none_s42", "xlmr_E0_pw-none_s42") if r != tf
                            and (C.METRICS / f"history__{r}.csv").exists()][:1]
    fg.learning_curves({r: pd.read_csv(C.METRICS / f"history__{r}.csv") for r in hist_runs})
    fg.model_comparison(summ, ci)
    fg.binary_confusions(preds, yb)
    fg.per_label_confusions(Y, preds[tf]["Dm"], tf, "validation_per_label_confusion_transformer.png")
    fg.per_label_heatmap(tuned)
    fg.precision_recall_bars(tuned[tuned.model.isin([tf, "classical_B3o", cc])])
    fg.roc_pr(preds, yb)
    fg.reliability({k: v for k, v in preds.items() if k in (tf, "classical_B3o", cc)}, yb, Y)
    card = pd.read_csv(C.DIAGNOSTICS / "validation_label_cardinality.csv", encoding="utf-8-sig")
    fg.cardinality_plot(card[card.model == tf], tf)
    fg.token_lengths(pd.read_csv(C.METRICS / "tokenizer_train_lengths.csv"))
    # emoji ablation
    nd = pd.read_csv(C.METRICS / "neural_development_comparison.csv", encoding="utf-8-sig")
    key = tf.split("_")[0]
    abl = nd[nd.run.str.contains(r"_s42$") & (nd.run.str.startswith("charcnn") | nd.run.str.startswith(key))]
    abl = abl[abl.run.isin([r for r in abl.run if r.split("_pw-")[1].split("_")[0] ==
                            (cc if r.startswith("charcnn") else tf).split("_pw-")[1].split("_")[0]])]
    long = []
    for _, r in abl.iterrows():
        arch = "CharCNN" if r.run.startswith("charcnn") else key
        long += [{"group": f"{arch} - DEV_SEL ML macro-F1", "variant": r.preprocessing, "value": r.dev_sel_ml_macro_f1_bestglobal},
                 {"group": f"{arch} - DEV_SEL binary macro-F1", "variant": r.preprocessing, "value": r.dev_sel_binary_macro_f1},
                 {"group": f"{arch} - emoji comments ML AP", "variant": r.preprocessing, "value": r.dev_emoji_ml_macro_ap},
                 {"group": f"{arch} - emoji-free ML AP", "variant": r.preprocessing, "value": r.dev_no_emoji_ml_macro_ap}]
    L = pd.DataFrame(long).sort_values(["group", "variant"])
    L.to_csv(C.METRICS / "emoji_ablation_long.csv", index=False)
    fg.grouped_bars(L, "group", "variant", "value", "Emoji ablation (E0 keep / E1 remove / E2 text names) - DEV_SEL (+DEV_CAL for subgroups)",
                    "score", "emoji_ablation.png")
    # P1
    p1 = [pd.read_csv(p, encoding="utf-8-sig") for p in C.DIAGNOSTICS.glob("p1_block_vs_random*.csv")]
    P1 = pd.concat(p1)
    P1 = P1[P1.region == "ALL (pooled)"]
    long = [{"group": f"{r.model} {m}", "variant": r.scheme, "value": r[m]} for _, r in P1.iterrows()
            for m in ("binary_macro_f1", "ml_macro_f1")]
    fg.grouped_bars(pd.DataFrame(long), "group", "variant", "value",
                    "P1 block-held-out vs group-random CV - official TRAINING partition (pooled OOF)", "macro-F1",
                    "p1_block_vs_random.png")
    # P2
    cfs = pd.read_csv(C.DIAGNOSTICS / "p2_counterfactual_summary.csv", encoding="utf-8-sig")
    cfs = cfs[cfs.family != "ALL"]
    fg.grouped_bars(cfs.rename(columns={"family": "group", "model": "variant"}), "group", "variant", "mean_abs_dp",
                    "P2 counterfactual sensitivity: mean |change in P(toxic)| per variant (author-built set)",
                    "mean |delta P(toxic)|", "p2_counterfactual_sensitivity.png", ylim=(0, 0.6))


if __name__ == "__main__":
    main()
