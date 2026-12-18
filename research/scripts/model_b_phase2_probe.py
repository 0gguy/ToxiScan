r"""Parity check: official csebuetnlp normalizer (isolated .venv_normalizer) vs Model B adapter (main .venv).

    .venv\Scripts\python.exe scripts\model_b_phase2_probe.py <tmp_dir>

Texts: the official TRAINING partition (development data) plus a fixed edge-case suite. No validation or
test text. The isolated interpreter receives the texts through a temporary JSON file in <tmp_dir>
(outside the project) and returns the official outputs; nothing leaves the machine.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RUNNER = r"""
import json, sys
from normalizer import normalize
src, dst = sys.argv[1], sys.argv[2]
texts = json.load(open(src, encoding="utf-8"))
json.dump([normalize(t) for t in texts], open(dst, "w", encoding="utf-8"), ensure_ascii=False)
"""

EDGE = [
    "আমি য\u09bcাবো", "আমি য়াবো", "ড\u09bc ঢ\u09bc য\u09bc", "\u09dc\u09dd\u09df", "ব\u09bc", "কে\u09be কে\u09d7", "অ\u09be",
    "র\u200d্যাব", "র্যাব", "ক\u200cষ", "ভালো 🤦\u200d♂️", "👨\u200d👩\u200d👧 পরিবার", "❤️\u200d🔥", "👍🏽", "1️⃣", "🇧🇩",
    "“ভালো” ‘মন্দ’ «উদ্ধৃতি»", "এটা—সেটা … শেষ", "a\u00a0b\u200bc\u2060d", "&amp; &lt;b&gt;", "<b>&amp;</b>",
    "ＡＢＣ１２３", "ﬁne ﬂow", "Café naïve", "https://example.com/a?b=1 লিংক", "www.test.org", "১২৩ 123 ৳৫০",
    "  স্পেস   \t ট্যাব \n লাইন  ", "\ufeffবিওএম", "ক্ষমা", "জ্ঞান", "শ্রদ্ধা", "হ্যাঁ", "চাঁদ", "ৎ", "কৌতুক", "কৈ",
    "আমি ভালো না", "तुम कैसे हो", "hello world", "😂😂😂", "", " ", "x\r\ny", "ক\u0981", "\x07বেল",
]


def main(tmp):
    from toxiscan.model_b import data as D
    from toxiscan.model_b.phase2 import cfg as C
    from toxiscan.model_b.phase2 import official_norm as O
    from toxiscan.model_b import unicode_prep as U
    tmp = Path(tmp); tmp.mkdir(parents=True, exist_ok=True)
    d = D.load_all()
    train = d["train"][C.TEXT].astype(str).tolist()
    texts = train + EDGE
    (tmp / "in.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    (tmp / "runner.py").write_text(RUNNER, encoding="utf-8")
    py = ROOT / ".venv_normalizer" / "Scripts" / "python.exe"
    t0 = time.time()
    subprocess.run([str(py), str(tmp / "runner.py"), str(tmp / "in.json"), str(tmp / "out.json")], check=True)
    off = json.loads((tmp / "out.json").read_text(encoding="utf-8"))
    t1 = time.time()
    ad = [O.normalize(t) for t in texts]
    t2 = time.time()
    mism = [i for i, (a, b) in enumerate(zip(off, ad)) if a != b]
    p2 = [U.p2(t) for t in train]
    rows = {"official_commit": O.COMMIT, "n_train_texts": len(train), "n_edge_cases": len(EDGE),
            "train_mismatches": sum(i < len(train) for i in mism), "edge_mismatches": sum(i >= len(train) for i in mism),
            "mismatch_examples": [{"input": texts[i], "official": off[i], "adapter": ad[i], "kind": "train" if i < len(train) else "edge"}
                                  for i in mism[:25]],
            "official_seconds": round(t1 - t0, 2), "adapter_seconds": round(t2 - t1, 2),
            "official_idempotent_train": sum(O.normalize(o) == o for o in ad[:len(train)]) / len(train),
            "official_changes_train_share": sum(o != t for o, t in zip(off[:len(train)], train)) / len(train),
            "official_vs_P2_differs_train_share": sum(o.strip() != p for o, p in zip(off[:len(train)], p2)) / len(train),
            "official_vs_P2_examples": [{"input": train[i], "official": off[i].strip(), "P2": p2[i]}
                                        for i in [j for j in range(len(train)) if off[j].strip() != p2[j]][:20]],
            "edge_table": [{"input": t, "official": o, "adapter": a, "P1": U.p1(t), "P2": U.p2(t)} for t, o, a in zip(EDGE, off[len(train):], ad[len(train):])],
            "env": subprocess.run([str(py), "-m", "pip", "freeze"], capture_output=True, text=True).stdout.split()}
    rows["exact_parity"] = not mism
    (C.PREPROCESSING / "official_parity.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in rows.items() if k not in ("edge_table", "official_vs_P2_examples")}, indent=1, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main(sys.argv[1])
