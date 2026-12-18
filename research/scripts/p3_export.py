"""Builds the Django-compatible Model A export bundle (spec section 24).

    .venv\\Scripts\\python.exe scripts\\p3_export.py

artifacts/phase3/export/modelA_v1/
    model/                      frozen classical_B4cal files (copied byte-for-byte, hashes verified)
    normaliser/dictionary.json  training-only spelling dictionary (N2 informational path)
    manifest.json               SHA-256 of every file + versions; its own hash is pinned in inference.py
    output_schema.json          JSON schema of one prediction
    example_usage.py            minimal standalone example (offline)
    README.md
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.phase3 import normalise as N, p3config as C  # noqa: E402
from toxiscan.utils import sha256_file  # noqa: E402

OUT = C.EXPORT / "modelA_v1"
SRC = C.P2_MODELS / "classical_B4cal"

SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema", "title": "ToxiScan Model A prediction",
    "type": "object",
    "required": ["input_status", "warnings", "original_text", "normalised_text", "applied_changes", "raw",
                 "normalised_path", "delta_due_to_normalisation", "disagreement_flag", "decision_change_flag",
                 "human_review", "versions", "thresholds", "policy"],
    "properties": {
        "input_status": {"enum": ["ok", "empty", "invalid_type", "too_long"]},
        "warnings": {"type": "array", "items": {"type": "string"}},
        "original_text": {"type": ["string", "null"]}, "normalised_text": {"type": ["string", "null"]},
        "applied_changes": {"type": "array", "items": {"type": "object", "required": ["start", "end", "from", "to", "evidence"]}},
        "raw": {"$ref": "#/$defs/path"}, "normalised_path": {"$ref": "#/$defs/path"},
        "delta_due_to_normalisation": {"type": ["object", "null"]},
        "disagreement_flag": {"type": ["boolean", "null"]}, "decision_change_flag": {"type": ["boolean", "null"]},
        "human_review": {"type": "object", "required": ["recommended", "reasons"]},
        "versions": {"type": "object"}, "thresholds": {"type": "object"}, "policy": {"type": "string"}},
    "$defs": {"path": {"type": ["object", "null"],
                       "required": ["probability_toxic", "is_toxic", "category_probabilities", "category_decisions"],
                       "properties": {"probability_toxic": {"type": "number", "minimum": 0, "maximum": 1},
                                      "is_toxic": {"enum": [0, 1]},
                                      "category_probabilities": {"type": "object", "minProperties": 9, "maxProperties": 9},
                                      "category_decisions": {"type": "object", "minProperties": 9, "maxProperties": 9}}}},
}

EXAMPLE = '''"""Minimal standalone example: no network, no GPU, no Django needed.
    .venv\\\\Scripts\\\\python.exe artifacts\\\\phase3\\\\export\\\\modelA_v1\\\\example_usage.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from toxiscan.phase3.inference import ToxiScanA  # noqa: E402

model = ToxiScanA()
for text in ["apnar kotha ta valo laglo", "", 42]:
    print(json.dumps(model.predict(text), ensure_ascii=False)[:400], "...")
'''

README = """# ToxiScan Model A export (v1)

* Decision model: `classical_B4cal` (word 1-2 + char_wb 2-5 TF-IDF, linear SVM, Platt calibration,
  tuned thresholds), frozen in Phase 2 and selected by the pre-declared Phase 3 rule on development data.
* Informational path: spelling normaliser N2 (training-only dictionary) + the same model.
* Interface: `toxiscan.phase3.inference.ToxiScanA` -> `predict(text)`, `predict_batch(texts)`; JSON output
  described by `output_schema.json`. CPU only, no network.
* Advisory only. Never use the output to remove content, ban or sanction anyone automatically.
* Trusted loading: files are verified against `manifest.json`; the manifest hash is pinned in code.
  Do not point the loader at files from users or the internet.
* See reports/MODEL_A_MODEL_CARD.md for intended use, limitations and evaluation.
"""


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; export versions are immutable - bump the version instead")
    (OUT / "model").mkdir(parents=True)
    (OUT / "normaliser").mkdir()
    frozen = json.loads((C.CONFIGS / "frozen_candidates.json").read_text())["candidates"]["B4cal"]["files"]
    for p in SRC.iterdir():
        shutil.copy2(p, OUT / "model" / p.name)
        key = str(p.relative_to(ROOT)).replace("\\", "/")
        assert sha256_file(OUT / "model" / p.name) == frozen[key], f"copy of {p.name} differs from frozen file"
    shutil.copy2(C.DICTIONARIES / "dict_full_train.json", OUT / "normaliser" / "dictionary.json")
    (OUT / "output_schema.json").write_text(json.dumps(SCHEMA, indent=1), encoding="utf-8")
    (OUT / "example_usage.py").write_text(EXAMPLE, encoding="utf-8")
    (OUT / "README.md").write_text(README, encoding="utf-8")
    cfg = json.loads((SRC / "model_config.json").read_text())
    files = {str(p.relative_to(OUT)).replace("\\", "/"): sha256_file(p)
             for p in sorted(OUT.rglob("*")) if p.is_file()}
    manifest = {"export_version": "modelA-export-1.0", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "candidate": "classical_B4cal", "model_version": cfg["model_version"], "labels": cfg["labels"],
                "binary_definition": cfg["binary_definition"], "text_input": "romanised Banglish comment",
                "normaliser": {"mode": "N2", "version": N.VERSION, "role": "informational second path"},
                "split_fingerprint": cfg["split_fingerprint"], "python_packages": "see requirements-phase2-lock.txt",
                "files": files}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    pin = sha256_file(OUT / "manifest.json")
    inf = ROOT / "src" / "toxiscan" / "phase3" / "inference.py"
    s = inf.read_text(encoding="utf-8")
    s = re.sub(r'PINNED_MANIFEST_SHA256 = "[^"]*"', f'PINNED_MANIFEST_SHA256 = "{pin}"', s, count=1)
    inf.write_text(s, encoding="utf-8")
    (C.EXPORT / "checksums_modelA_v1.txt").write_text(
        "\n".join(f"{h}  modelA_v1/{k}" for k, h in files.items()) + f"\n{pin}  modelA_v1/manifest.json\n", encoding="utf-8")
    print("export written:", OUT, "| manifest sha256:", pin, "| files:", len(files))


if __name__ == "__main__":
    main()
