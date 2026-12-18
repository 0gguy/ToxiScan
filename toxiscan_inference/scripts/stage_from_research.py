"""Assemble / re-stage the ToxiScan inference package from an existing research directory.

READ-ONLY with respect to the research directory: it only reads files there and writes into this package.
It never edits, renames or deletes anything in the research directory and uses no network.

    python scripts/stage_from_research.py --research-root <research-workspace>            # source + all three bundles
    python scripts/stage_from_research.py --research-root <research-workspace> --models A C   # skip Model B (440 MB)

What is copied (byte-for-byte; the frozen runtime modules are NOT edited):
  * the frozen runtime source modules listed in SOURCE_FILES (the transitive import closure of the three runtimes);
  * artifacts/data/label_definitions.json (read at import by Model B's config module);
  * the selected export bundles: modelA_v1 (B4cal), modelB_v1 (R9c), modelC_v1 (C3aug), at the SAME relative paths
    the frozen runtimes expect (artifacts/<...>/export/<bundle>), because the runtimes resolve their export root from
    their own file location and refuse bundles outside it.
Every copied bundle is verified against its own manifest.json checksums, and every copied file against its source.
"""
import argparse, hashlib, json, shutil, sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
BUNDLES = {
    "A": "artifacts/phase3/export/modelA_v1",
    "B": "artifacts/model_b/phase2/export/modelB_v1",
    "C": "artifacts/model_c/phase2/export/modelC_v1",
}
# Non-code files that the frozen runtimes read at import time (found by the isolated smoke test):
# label_definitions.json holds only the nine category names and the binary definition (no data).
EXTRA_FILES = ["artifacts/data/label_definitions.json"]
SOURCE_FILES = [
    "toxiscan/baselines.py",
    "toxiscan/config.py",
    "toxiscan/evaluation.py",
    "toxiscan/model_b/__init__.py",
    "toxiscan/model_b/classical.py",
    "toxiscan/model_b/data.py",
    "toxiscan/model_b/diagnostics.py",
    "toxiscan/model_b/mb_config.py",
    "toxiscan/model_b/neural.py",
    "toxiscan/model_b/phase2/__init__.py",
    "toxiscan/model_b/phase2/cfg.py",
    "toxiscan/model_b/phase2/export_runtime.py",
    "toxiscan/model_b/phase2/official_norm.py",
    "toxiscan/model_b/phase2/pert_bn.py",
    "toxiscan/model_b/phase2/prep2.py",
    "toxiscan/model_b/phase2/spelldict.py",
    "toxiscan/model_b/training.py",
    "toxiscan/model_b/unicode_prep.py",
    "toxiscan/model_c/__init__.py",
    "toxiscan/model_c/cfg.py",
    "toxiscan/model_c/data.py",
    "toxiscan/model_c/phase2/__init__.py",
    "toxiscan/model_c/phase2/cfg.py",
    "toxiscan/model_c/phase2/export_runtime.py",
    "toxiscan/model_c/phase2/io.py",
    "toxiscan/model_c/phase2/norm.py",
    "toxiscan/model_c/predictor.py",
    "toxiscan/model_c/scoring.py",
    "toxiscan/model_c/textprep.py",
    "toxiscan/phase2/__init__.py",
    "toxiscan/phase2/analysis.py",
    "toxiscan/phase2/calibration.py",
    "toxiscan/phase2/classical.py",
    "toxiscan/phase2/diagnostics.py",
    "toxiscan/phase2/inference.py",
    "toxiscan/phase2/models.py",
    "toxiscan/phase2/p2config.py",
    "toxiscan/phase2/postproc.py",
    "toxiscan/phase2/textprep.py",
    "toxiscan/phase2/thresholds.py",
    "toxiscan/phase2/train.py",
    "toxiscan/phase3/__init__.py",
    "toxiscan/phase3/dictionary.py",
    "toxiscan/phase3/inference.py",
    "toxiscan/phase3/normalise.py",
    "toxiscan/phase3/textspan.py",
    "toxiscan/splitting.py",
    "toxiscan/utils.py"
]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and sha(dst) == sha(src):
        return "unchanged"
    shutil.copyfile(src, dst)
    if sha(dst) != sha(src):
        raise SystemExit(f"copy verification failed: {dst}")
    return "copied"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--research-root", required=True)
    ap.add_argument("--models", nargs="*", default=["A", "B", "C"], choices=list(BUNDLES))
    a = ap.parse_args()
    rr = Path(a.research_root).resolve()
    if not (rr / "src" / "toxiscan").is_dir():
        raise SystemExit("research root does not look right (src/toxiscan missing)")
    log = {"source_files": {}, "bundles": {}}
    for rel in SOURCE_FILES:
        s = rr / "src" / rel
        if not s.is_file():
            raise SystemExit(f"missing source file: {s}")
        log["source_files"][rel] = copy(s, PKG / "src" / rel)
    for rel in EXTRA_FILES:
        log["source_files"][rel] = copy(rr / rel, PKG / rel)
    for m in a.models:
        sb, db = rr / BUNDLES[m], PKG / BUNDLES[m]
        man = json.loads((sb / "manifest.json").read_text(encoding="utf-8"))
        res = {"manifest.json": copy(sb / "manifest.json", db / "manifest.json")}
        for rel, h in man["files"].items():
            if sha(sb / rel) != h:
                raise SystemExit(f"SOURCE bundle file does not match its manifest: {m}/{rel}")
            res[rel] = copy(sb / rel, db / rel)
            if sha(db / rel) != h:
                raise SystemExit(f"staged file does not match manifest: {m}/{rel}")
        log["bundles"][m] = {"files": len(res), "status": "verified against manifest"}
        print(f"Model {m}: {len(res)} files staged and verified")
    print(f"source modules: {len(log['source_files'])}")
    print("done. Now run: python tests/smoke_test.py")


if __name__ == "__main__":
    main()
