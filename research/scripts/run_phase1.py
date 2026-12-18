"""Run the complete Phase 1 pipeline headlessly (same functions as the notebook).

Usage (from the project root):
    .venv\\Scripts\\python.exe scripts\\run_phase1.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan import data_prep as dp  # noqa: E402
from toxiscan import pipeline as pl  # noqa: E402


def main():
    pl.stage_start()
    pl.stage_environment()
    bl, bn = dp.load_raw()
    pl.stage_eda_verification(bl, bn)
    prep = pl.stage_prepare(bl, bn)
    pl.stage_split(prep["pairs"])
    del bl, bn, prep  # nothing below needs the full corpus
    train, val = pl.load_development_data()
    shortcut = pl.stage_shortcut_audit(train, val)
    base = pl.stage_baselines(train, val)
    print(pl.stage_provenance_subgroups(train, val, shortcut, base).round(3).to_string())
    reload = pl.stage_reload_check(base["results"], val)
    print(reload.to_string())
    qa = pl.stage_final_qa()
    if not reload.drop(columns=["model", "task"]).all().all() or not qa["originals_unchanged"]:
        raise SystemExit("QA failed")


if __name__ == "__main__":
    main()
