"""Long-input contract audit (section 8). Development texts are used ONLY for token-length counts (no scoring of the
partition); score comparisons use SYNTHETIC texts. Nothing is recalibrated or retrained.

Frozen behaviour (verified from code):
* Model B R9c BENCHMARK (validation) scorer = model_b/phase2/dev.py::NeuralScorer -> training.Encoder.encode(truncation=True,
  max_length=128): long texts are TRUNCATED to the first 126 body tokens; temperature calibration on that single logit.
* Model B R9c EXPORT (ToxiScanB) = 126-token windows, stride 64; calibrator applied PER WINDOW, then probabilities max-pooled.
* Model C R9 benchmark AND export = model_c/scoring.py windows (body = max_len - specials, step = body // 2), MAX LOGIT over
  windows, then calibration (identical code path in benchmark and export).
* Classical models (Model A B4cal, Model B B2b_aug, Model C C3aug / C4): whole text up to 2,000 characters; no windowing.
"""
from __future__ import annotations

import json

import numpy as np

from . import cfg as F
from .contracts import SYNTH

LONG_SYNTH = {
    "short_bangla": "তুমি একটা ফালতু মানুষ",
    "short_bangla_2": "আপনার কথাটা ভালো লাগলো",
    "long_neutral_then_insult": "আপনার কথাটা ভালো লাগলো " * 30 + "তুমি একটা ফালতু মানুষ",
    "long_insult_then_neutral": "তুমি একটা ফালতু মানুষ " + "আপনার কথাটা ভালো লাগলো " * 30,
    "long_neutral": "আপনার কথাটা ভালো লাগলো " * 35,
    "long_mixed_scripts": "ভাই তুমি ki bolcho re " * 30,
    "insult_after_token_126": "আপনার কথাটা ভালো লাগলো " * 45 + "তুমি একটা ফালতু মানুষ, তুই একটা ফালতু",
    "insult_before_token_126": "তুমি একটা ফালতু মানুষ, তুই একটা ফালতু " + "আপনার কথাটা ভালো লাগলো " * 45,
}


def _token_lengths(tok, texts, prep_fn):
    pre = prep_fn(texts)
    return np.array([len(x) for x in tok(pre, add_special_tokens=False, truncation=False)["input_ids"]])


def stage_long_input() -> dict:
    import torch  # noqa: F401
    from transformers import AutoTokenizer

    from ..model_b.phase2 import devstages as DS
    from ..model_b.phase2 import prep2
    from ..model_b.phase2.export_runtime import ToxiScanB
    from ..model_c import data as D
    from ..model_c import textprep as TP
    from ..model_c.phase2.export_runtime import ToxiScanC
    from ..model_c.scoring import load_bundle_scorer
    F.ensure_dirs()
    out = {}
    # ---- development token-length coverage (train + validation; NO test)
    d = D.load()
    dev = {"train": d["train"], "validation": d["val"]}
    b_dir = F.B_P2 / "export/modelB_v1/model"
    tok_b = AutoTokenizer.from_pretrained(b_dir / "tokenizer", local_files_only=True)
    r9c_cfg = json.loads((F.ROOT / "artifacts/model_b/phase2/models/R9c/model_config.json").read_text(encoding="utf-8"))
    src_cfg = json.loads((F.ROOT / r9c_cfg["source_bundle"] / "model_config.json").read_text(encoding="utf-8"))
    tc = src_cfg["train_config"]
    c_dir = F.ROOT / "artifacts/model_c/phase2/models/mc2_xlmr_T3_ep16_s42"
    ccfg = json.loads((c_dir / "model_config.json").read_text(encoding="utf-8"))
    tok_c = AutoTokenizer.from_pretrained(c_dir / "tokenizer", local_files_only=True)
    cov = {}
    for part, df in dev.items():
        bn = df[df.script == "bangla"].text.tolist()
        lb = _token_lengths(tok_b, bn, lambda xs: prep2.preprocess_many(xs, tc["prep"], tc["emoji"]))
        lc = _token_lengths(tok_c, df.text.tolist(), lambda xs: TP.preprocess_many(xs, ccfg["prep"], ccfg["emoji"]))
        cov[part] = {"bangla_instances": len(bn), "banglabert_body_tokens_gt_126": int((lb > 126).sum()),
                     "banglabert_max_body_tokens": int(lb.max()), "banglabert_p99": float(np.percentile(lb, 99)),
                     "all_instances": len(df), "xlmr_body_tokens_gt_126": int((lc > 126).sum()),
                     "xlmr_gt_126_by_script": {s: int(((lc > 126) & (df.script.values == s)).sum()) for s in ("banglish", "bangla")},
                     "xlmr_max_body_tokens": int(lc.max()), "chars_gt_2000": int((df.text.str.len() > 2000).sum())}
    out["development_coverage"] = cov
    texts = list(LONG_SYNTH.values())
    # ---- Model B: export vs frozen benchmark recipe (CPU fp32) on synthetic texts
    sc, post = DS.load_neural("R9c", "cpu", "fp32")
    pb_bench, _, db_bench, _ = post.apply(*sc.logits(texts))
    mB = ToxiScanB()
    single = [mB.predict(t) for t in texts]
    batch = mB.predict(texts)
    pe = np.array([r["binary"]["probability_toxic"] for r in single])
    pbat = np.array([r["binary"]["probability_toxic"] for r in batch])
    chunked = ["chunked_input" in " ".join(r["warnings"]) for r in single]
    out["model_b_export_vs_benchmark"] = [
        {"text": k, "chunked_in_export": c, "p_benchmark_truncation": float(a), "p_export_windows": float(b),
         "abs_diff": float(abs(a - b)), "decision_benchmark": int(x), "decision_export": int(r["binary"]["is_toxic"])}
        for k, c, a, b, x, r in zip(LONG_SYNTH, chunked, pb_bench, pe, db_bench, single)]
    short = [r for r in out["model_b_export_vs_benchmark"] if not r["chunked_in_export"]]
    out["model_b_short_inputs_max_abs_diff_export_vs_benchmark"] = max(r["abs_diff"] for r in short)
    allb = [t for t in SYNTH.values() if isinstance(t, str)]
    s2 = [mB.predict(t) for t in allb]
    b2 = mB.predict(allb)
    diffs = [abs(a["binary"]["probability_toxic"] - b["binary"]["probability_toxic"]) for a, b in zip(s2, b2)
             if a.get("binary") and b.get("binary") and a["binary"].get("probability_toxic") is not None]
    flips = sum(a["binary"]["is_toxic"] != b["binary"]["is_toxic"] for a, b in zip(s2, b2)
                if a.get("binary") and a["binary"].get("is_toxic") is not None)
    out["model_b_export_batch_vs_single"] = {"n_scored": len(diffs), "max_abs_prob_diff": float(max(diffs) if diffs else 0.0),
                                             "decision_flips": int(flips),
                                             "cause": "[Interpretation] batch padding changes fp32 accumulation order"}
    del sc, mB
    # ---- Model C R9: export vs benchmark scorer (same code path expected)
    scc, postc, _ = load_bundle_scorer(c_dir, "cpu", "fp32")
    sb, sm, nw = scc.logits(texts)
    pbc = postc.apply(sb, sm)[0]
    mC = ToxiScanC(F.C_P2 / "export/modelC_v1_alt_R9")
    rc = mC.predict(texts)
    out["model_c_R9_export_vs_benchmark"] = [
        {"text": k, "n_windows": int(n), "p_benchmark": float(a), "p_export": float(r["binary"]["probability"]),
         "abs_diff": float(abs(a - r["binary"]["probability"])), "export_status": r["input_status"],
         "export_warning_mentions_windows": any("windows" in w for w in r["input_warnings"])}
        for k, n, a, r in zip(LONG_SYNTH, nw, pbc, rc)]
    out["model_c_R9_max_abs_diff_export_vs_benchmark"] = max(r["abs_diff"] for r in out["model_c_R9_export_vs_benchmark"])
    out["frozen_recipes"] = {
        "Model_A_B4cal": "classical, whole text <= 2,000 chars; saved test predictions are reused (no rescoring)",
        "Model_B_R9c": "BENCHMARK = first 126 BanglaBERT body tokens (truncation=True, max_length=128) -> temperature calibration; "
                       "EXPORT = 126-token windows stride 64, per-window calibration, max-pooled probability",
        "Model_B_B2b_aug": "classical whole text", "Model_B_F5c": "XLM-R benchmark: truncation at 128 tokens (same NeuralScorer)",
        "Model_C_C3aug_C4": "classical whole text <= 2,000 chars",
        "Model_C_R9": "windows (body = 126, step 63), max LOGIT over windows, then calibration; benchmark == export"}
    out["final_evaluation_policy"] = {
        "scientific_recipe": "each frozen candidate is scored on the held-out partition with EXACTLY the recipe used for its "
                             "validation scoring (above); no candidate's long-input behaviour is changed retrospectively",
        "no_silent_drop": "no held-out instance is dropped for length; inputs > 2,000 characters (none in development data) are "
                          "scored by the frozen recipe and counted",
        "coverage_reporting": "for every candidate the evaluator records per-instance body-token counts and whether the frozen "
                              "recipe truncated (B neural) or windowed (C R9) it; metrics are reported on (i) the full cohort and "
                              "(ii) the common within-limit cohort (<= 126 body tokens for every neural tokenizer) as a sensitivity "
                              "analysis; primary comparisons use the full cohort",
        "deployment_limitation": "Model B's export windows long inputs while its benchmark truncated them, so export probabilities "
                                 "for > 126-token Bangla inputs are not covered by the validated calibration; max-pooled window "
                                 "probabilities are not calibrated comment-level probabilities (both B and C neural exports flag "
                                 "such inputs for human review)"}
    (F.EVIDENCE / "long_input_audit.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return out
