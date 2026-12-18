"""ToxiScan Phase 2 - headless pipeline (Model A only; training + validation partitions only).

    .venv\\Scripts\\python.exe scripts\\run_phase2.py            # run every missing stage
    .venv\\Scripts\\python.exe scripts\\run_phase2.py --report   # artifact-backed: rebuild tables/figures only

Neural runs that already have artifacts/phase2/metrics/run__<name>.json are not retrained (delete the file
to retrain). Every selection between stages applies the pre-declared rule in phase2/experiments.py to
DEV_SEL scores only. The official validation partition is scored once, for the frozen finalists.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.phase2 import data, experiments as ex, p2config as C, stages  # noqa: E402
from toxiscan.utils import save_json  # noqa: E402

PY = sys.executable


def train(specs):
    todo = [s for s in specs if not (C.METRICS / f"run__{parse_name(s)}.json").exists()]
    if todo:
        subprocess.run([PY, str(ROOT / "scripts" / "p2_train.py"), *todo], check=True)


def parse_name(spec):
    sys.path.insert(0, str(ROOT / "scripts"))
    from p2_train import parse
    return parse(spec).name


def plan() -> dict:
    """Runs the pre-declared neural plan stage by stage and records every decision."""
    decisions = {}
    # N1 - architecture comparison (+ documented MuRIL lr retry: configs/deviation_N1_muril_lr.json)
    train(["charcnn:E0:none:42", "xlmr:E0:none:42", "muril:E0:none:42", "muril:E0:none:42:5e-5"])
    tf_best, s = ex.select(["xlmr_E0_pw-none_s42", "muril_E0_pw-none_s42", "muril_E0_pw-none_lr5e-05_s42"])
    key = tf_best.split("_")[0]
    lr = ":5e-5" if "_lr5e-05" in tf_best else ""
    lt = "_lr5e-05" if lr else ""
    decisions["N1_transformer"] = {"selected": tf_best, "dev_sel_scores": s}
    # N2 - moderated positive weights
    train(["charcnn:E0:sqrt:42", f"{key}:E0:sqrt:42{lr}"])
    c_sel, s1 = ex.select(["charcnn_E0_pw-none_s42", "charcnn_E0_pw-sqrt_s42"])
    t_sel, s2 = ex.select([f"{key}_E0_pw-none{lt}_s42", f"{key}_E0_pw-sqrt{lt}_s42"])
    decisions["N2_charcnn"] = {"selected": c_sel, "dev_sel_scores": s1}
    decisions["N2_transformer"] = {"selected": t_sel, "dev_sel_scores": s2}
    c_pw, t_pw = c_sel.split("_pw-")[1].split("_")[0], t_sel.split("_pw-")[1].split("_")[0]
    # N3 - emoji ablation
    train([f"charcnn:E1:{c_pw}:42", f"charcnn:E2:{c_pw}:42", f"{key}:E1:{t_pw}:42{lr}", f"{key}:E2:{t_pw}:42{lr}"])
    c_e, s3 = ex.select([f"charcnn_E0_pw-{c_pw}_s42", f"charcnn_E1_pw-{c_pw}_s42", f"charcnn_E2_pw-{c_pw}_s42"])
    t_e, s4 = ex.select([f"{key}_E0_pw-{t_pw}{lt}_s42", f"{key}_E1_pw-{t_pw}{lt}_s42", f"{key}_E2_pw-{t_pw}{lt}_s42"])
    decisions["N3_charcnn"] = {"selected": c_e, "dev_sel_scores": s3}
    decisions["N3_transformer"] = {"selected": t_e, "dev_sel_scores": s4}
    pre = t_e.split("_")[1]
    # N4 - repeated seeds of the leading transformer configuration
    train([f"{key}:{pre}:{t_pw}:{sd}{lr}" for sd in C.REPEAT_SEEDS])
    decisions["N4_seeds"] = [f"{key}_{pre}_pw-{t_pw}{lt}_s{sd}" for sd in (42, *C.REPEAT_SEEDS)]
    decisions["charcnn_final"], decisions["transformer_final"] = c_e, t_e
    save_json(decisions, C.CONFIGS / "selection_decisions.json")
    return decisions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="artifact-backed mode: no training, no validation scoring")
    args = ap.parse_args()
    for p in C.ALL_DIRS:
        p.mkdir(parents=True, exist_ok=True)
    v = data.verify_split()
    assert v["manifest_ok"] and v["fingerprint_ok"], v
    if args.report:
        print(json.dumps(json.loads((C.CONFIGS / "selection_decisions.json").read_text()), indent=1))
        return
    d = data.load_all()
    if not (C.METRICS / "classical_optimisation.json").exists():
        stages.stage_classical(d)
    dec = plan()
    stages.stage_neural_postproc(d)
    print(json.dumps(dec, indent=1))
    print("Neural plan complete. Finalist evaluation, diagnostics and QA: see scripts/p2_finalise.py")


if __name__ == "__main__":
    main()
