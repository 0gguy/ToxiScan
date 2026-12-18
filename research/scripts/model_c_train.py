r"""Model C neural runs (hard maximum: 8 full runs). Usage:

    .venv\Scripts\python.exe scripts\model_c_train.py R1 R2 ...      full runs (logged, budgeted)
    .venv\Scripts\python.exe scripts\model_c_train.py --smoke R2     1-epoch code-path check on 256 instances (not saved, not a run)

R7 and R8 are resolved by the frozen rules in dev_protocol.json from R2's (and R7's) DEV_SEL results.
"""
import json
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from toxiscan.model_c import cfg as C  # noqa: E402
from toxiscan.model_c import declog as L  # noqa: E402
from toxiscan.model_c import neural as N  # noqa: E402

BUDGET = 8


def completed():
    return {e["run"]: e for e in L.read("neural_runs.jsonl") if e["event"] == "completed"}


def run_json(name):
    return json.loads((C.METRICS / f"run__{name}.json").read_text(encoding="utf-8"))


def resolve(run_id):
    if run_id == "R7":
        r2 = run_json(N.recipe("R2").name)["dev_sel_disagreement_final"]
        cons = r2["binary_decision_disagreement"] > 0.05 or r2["mean_abs_dp_binary"] > 0.05
        rid = "R7cons" if cons else "R7pw"
        L.decision("MC-DEC-R7", f"R7 = {rid} by the frozen rule (R2 DEV_SEL disagreement {r2})")
        return rid
    if run_id == "R8":
        r2 = run_json(N.recipe("R2").name)["dev_sel_final_gpu"]["ml_balanced_bestglobal"]
        best = ("R2", r2)
        for alt in ("R7cons", "R7pw"):
            p = C.METRICS / f"run__{N.recipe(alt).name}.json"
            if p.exists():
                v = run_json(N.recipe(alt).name)["dev_sel_final_gpu"]["ml_balanced_bestglobal"]
                if v >= r2 + 0.010:
                    best = (alt, v)
        L.decision("MC-DEC-R8", f"principal unified transformer for the seed-17 repeat = {best[0]} (rule: R2 unless an "
                                f"alternative beats it on DEV_SEL by >= 0.010); R8 copies its recipe with seed 17")
        base = N.recipe(best[0])
        base.name, base.seed, base.run_id = base.name.replace("_s42", "_s17"), 17, "R8"
        return base
    return run_id


def main(argv):
    smoke = "--smoke" in argv
    ids = [a for a in argv if not a.startswith("--")]
    for rid in ids:
        r = resolve(rid)
        cfg = r if isinstance(r, N.MCRunConfig) else N.recipe(r)
        cfg.run_id = rid
        if smoke:
            cfg.extra = {"smoke_n": 256}
            cfg.max_epochs, cfg.fit_eval_n = 1, 64
            res = N.train_run(cfg)
            print(json.dumps({k: res[k] for k in ("status", "train_seconds", "peak_gpu_mib", "exposure", "device_checks")}, indent=1, default=str))
            continue
        done = completed()
        if rid in done:
            print(f"{rid} already completed - skipped"); continue
        if len(done) >= BUDGET:
            raise SystemExit("REFUSED: the 8-run neural budget is exhausted")
        L.run_event(rid, "started", name=cfg.name, config=cfg.__dict__)
        try:
            res = N.train_run(cfg)
        except Exception as e:
            L.run_event(rid, "failed", name=cfg.name, error=repr(e), trace=traceback.format_exc()[-2000:])
            raise
        L.run_event(rid, "completed", name=cfg.name, best_epoch=res["best_epoch"], epochs_run=res["epochs_run"],
                    train_seconds=round(res["train_seconds"], 1), peak_gpu_mib=round(res["peak_gpu_mib"]),
                    dev_sel_balanced=res["dev_sel_final_gpu"]["ml_balanced_bestglobal"])
        print(f"== {rid} {cfg.name} completed: best epoch {res['best_epoch']}, DEV_SEL balanced "
              f"{res['dev_sel_final_gpu']['ml_balanced_bestglobal']:.4f}, {res['train_seconds']:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1:])
