r"""Evaluates the frozen Model C export on owner-collected fresh MIXED-SCRIPT comments (Prompt 2 protocol section 21).

    .venv\Scripts\python.exe scripts\model_c_fresh_evaluate.py --i-am-authorised

Refuses to run unless (1) the owner passes --i-am-authorised, (2) artifacts/model_c/phase2/fresh_data holds >= 24 genuine collected
comments with three independent 0/1 annotations each and >= 12 toxic / >= 12 non-toxic after majority vote, and (3) no previous run
exists in the append-only ledger. Never simulates votes; tunes nothing.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from toxiscan.model_c.phase2 import cfg as C  # noqa: E402
from toxiscan.model_c.phase2 import fresh as F  # noqa: E402

LEDGER = C.FRESH / "fresh_evaluation_ledger.jsonl"


def main(argv):
    if "--i-am-authorised" not in argv:
        raise SystemExit("REFUSED: owner authorisation flag missing (--i-am-authorised)")
    if LEDGER.exists() and LEDGER.read_text(encoding="utf-8").strip():
        raise SystemExit("REFUSED: fresh data already evaluated once (ledger exists)")
    com = pd.read_csv(C.FRESH / "fresh_comments_template.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    ann = pd.read_csv(C.FRESH / "fresh_annotations_template.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    errs = F.check(com, ann)
    if errs:
        raise SystemExit("REFUSED: fresh data incomplete:\n- " + "\n- ".join(errs))
    from sklearn.metrics import f1_score
    from toxiscan.model_c.phase2.export_runtime import ToxiScanC
    col = com[com.status == "collected"].reset_index(drop=True)
    maj = F.majority(ann[ann.comment_id.isin(col.comment_id)]).loc[col.comment_id]
    m = ToxiScanC()
    out = m.predict(col.text_mixed.tolist())
    y = maj.is_toxic.values
    d = [int(o["binary"]["decision"]) if o["binary"] else 0 for o in out]
    res = {"n": len(col), "binary_macro_f1": float(f1_score(y, d, average="macro")), "no_decision": sum(o["binary"] is None for o in out),
           "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
           "data_sha256": hashlib.sha256((C.FRESH / "fresh_comments_template.csv").read_bytes()).hexdigest()}
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
