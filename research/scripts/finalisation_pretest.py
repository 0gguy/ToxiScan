r"""Finalisation Prompt 1 stage runner (pre-test readiness). No stage reads held-out test content.

    .venv\Scripts\python.exe scripts\finalisation_pretest.py <stage>
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

STAGES = {
    "audit_start": ("toxiscan.finalisation.audit", "run", ("start",), "short"),
    "audit_end": ("toxiscan.finalisation.audit", "run", ("end",), "short"),
    "block_dictionary_audit": ("toxiscan.finalisation.blockdiag", "stage_dictionary_audit", (), None),
    "block_corrected": ("toxiscan.finalisation.blockdiag", "stage_corrected", (), None),
    "rules_audit": ("toxiscan.finalisation.rules_audit", "stage_rules", (), None),
    "chronology": ("toxiscan.finalisation.rules_audit", "stage_chronology", (), None),
    "robustness_check": ("toxiscan.finalisation.rules_audit", "stage_robustness_table", (), None),
    "contracts": ("toxiscan.finalisation.contracts", "stage_contracts", (), None),
    "standalone": ("toxiscan.finalisation.contracts", "stage_standalone", (), None),
    "long_input": ("toxiscan.finalisation.longinput", "stage_long_input", (), None),
    "protocol": ("toxiscan.finalisation.protocol", "stage_protocol", (), None),
    "human_inventory": ("toxiscan.finalisation.humaninv", "stage_inventory", (), None),
    "synthetic_e2e": ("toxiscan.finalisation.evaluator.synthetic", "stage_synthetic_e2e", (), None),
    "dev_preflight": ("toxiscan.finalisation.evaluator.synthetic", "stage_dev_preflight", (), None),
    "checkpoint": ("toxiscan.finalisation.checkpoint", "stage_checkpoint", (), None),
    # readiness revision 2 (RD-2): failure-policy amendment and pickle-free external compat artifacts (external data only)
    "failure_policy": ("toxiscan.finalisation.failpolicy", "stage_failure_policy", (), None),
    "external_compat": ("toxiscan.finalisation.evaluator.extcompat", "stage_build_compat", (), None),
    "production_audit": ("toxiscan.finalisation.prodaudit", "stage_production_audit", (), None),
}


def main():
    st = sys.argv[1]
    mod, fn, args, short = STAGES[st]
    m = importlib.import_module(mod)
    t0 = time.time()
    rep = getattr(m, fn)(*args)
    if short:
        rep = getattr(m, short)(rep)
    print(json.dumps(rep, indent=1, default=str, ensure_ascii=False)[:20000])
    print(f"[{st}] {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
