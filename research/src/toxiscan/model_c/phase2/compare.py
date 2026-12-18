"""Preliminary A/B/C comparison (protocol section 22) from saved DEVELOPMENT artifacts only (validation partition).

Model A B4cal (Banglish) and Model B R9c (Bangla) saved validation predictions on the SAME pairs and the same variant files;
resources from each model's own export verification. Distinguishes best-available-system comparisons from the matched-recipe
transfer controls of Prompt 1. Final ranking deferred to the coordinated held-out evaluation (not run)."""
from __future__ import annotations

import pandas as pd

from . import cfg as C
from .io import csv, load_json, read_csv, save_json

LIC = {"Model A B4cal": "scikit-learn (BSD-3); data CC BY 4.0", "Model B R9c": "BanglaBERT CC BY-NC-SA 4.0 (non-commercial)",
       "C3": "scikit-learn (BSD-3)", "C4": "scikit-learn (BSD-3)", "C3aug": "scikit-learn (BSD-3)",
       "R2": "XLM-R base (MIT)", "R9": "XLM-R base (MIT)"}


def stage_compare_abc():
    sp = read_csv(C.METRICS / "validation_specialist_matched_comparison.csv")
    cm = read_csv(C.METRICS / "validation_clean_metrics.csv").set_index("model")
    rows = []
    # clean (full validation) per script
    a = sp[(sp.system == "Model A B4cal") & (sp.condition == "SYN-S2")].iloc[0]
    b = sp[(sp.system == "Model B R9c") & (sp.condition == "SYN-S2")].iloc[0]
    spec = {"banglish": float(a.ml_f1_clean), "bangla": float(b.ml_f1_clean)}
    rows.append({"system": "A+B specialist system (analytical reference)", "kind": "best-available specialists",
                 "ml_banglish": spec["banglish"], "ml_bangla": spec["bangla"], "ml_balanced": sum(spec.values()) / 2,
                 "bin_banglish": float(a.bin_f1_clean), "bin_bangla": float(b.bin_f1_clean)})
    for k in ("C3", "C4", "C3aug", "R2", "R9"):
        x = cm.loc[k]
        rows.append({"system": f"Model C {k}", "kind": "unified (one model, both scripts)", "ml_banglish": float(x["banglish__ml_macro_f1"]),
                     "ml_bangla": float(x["bangla__ml_macro_f1"]), "ml_balanced": float(x["balanced__ml_macro_f1"]),
                     "bin_banglish": float(x["banglish__binary_macro_f1"]), "bin_bangla": float(x["bangla__binary_macro_f1"])})
    clean = pd.DataFrame(rows)
    # robustness (matched cohorts, same variant files)
    rob = sp[sp.condition.isin(["SYN-S2", "TYP-S2"])].copy()
    rob = rob[((rob.system == "Model A B4cal") & (rob.script == "banglish")) | ((rob.system == "Model B R9c") & (rob.script == "bangla"))
              | rob.system.isin(["C3", "C4", "C3aug", "R2", "R9"])]
    # consistency (both scripts of a pair)
    cons = read_csv(C.METRICS / "validation_consistency_under_noise.csv")
    cons = cons[cons.noise.isin(["SYN-S2", "TYP-S2"])][["system", "noise", "condition", "binary_agreement", "jaccard_empty_is_1", "both_correct", "both_wrong"]]
    # resources (each model's own export verification; peak working set and additional RSS are NOT mixed)
    lat = {r["candidate"]: r for r in load_json(C.METRICS / "latency_preselection.json")}
    ra = read_csv(C.ROOT / "artifacts/phase3/export/verification/resources.csv").set_index("bundle").loc["modelA_v1"]
    rb = load_json(C.ROOT / "artifacts/model_b/phase2/metrics/export_verification.json")["modelB_v1"]
    res = [{"system": "Model A modelA_v1 (B4cal)", "scripts": "Banglish only", "single_call_median_ms": float(ra.single_ms_median),
            "load_increase_mib (additional RSS)": float(ra.load_increase_mib), "peak_working_set_mib": float(ra.peak_working_set_mib),
            "source": "artifacts/phase3/export/verification/resources.csv", "licence": LIC["Model A B4cal"]},
           {"system": "Model B modelB_v1 (R9c)", "scripts": "Bangla only", "single_call_median_ms": float(rb["median_ms"]),
            "load_increase_mib (additional RSS)": float(rb["rss_delta_mib"]), "peak_working_set_mib": None,
            "source": "artifacts/model_b/phase2/metrics/export_verification.json", "licence": LIC["Model B R9c"]},
           {"system": "A+B specialist system", "scripts": "both (router + two models loaded)",
            "single_call_median_ms": None, "load_increase_mib (additional RSS)": float(ra.load_increase_mib) + float(rb["rss_delta_mib"]),
            "peak_working_set_mib": None, "source": "sum of the two loads; one call per comment (only one specialist is needed per script)",
            "licence": "most restrictive: CC BY-NC-SA 4.0"}]
    for k in ("C3", "C4", "C3aug", "R2", "R9"):
        r = lat[k]
        res.append({"system": f"Model C {k}", "scripts": "both (one model)", "single_call_median_ms": float(r["complete_single_median_ms"]),
                    "load_increase_mib (additional RSS)": float(r["additional_rss_on_load_mib"]), "peak_working_set_mib": float(r["peak_working_set_mib"]),
                    "bundle_mib": float(r["bundle_mib_incl_weights"]), "source": "artifacts/model_c/phase2/metrics/latency_preselection.json",
                    "licence": LIC[k]})
    res = pd.DataFrame(res)
    csv(clean, C.METRICS / "abc_clean_comparison.csv")
    csv(rob, C.METRICS / "abc_robustness_comparison.csv")
    csv(cons, C.METRICS / "abc_consistency_comparison.csv")
    csv(res, C.METRICS / "abc_resources.csv")
    out = {"clean": clean.round(4).to_dict("records"),
           "notes": ["validation is reused development data for every system (selection optimism of unknown differential size)",
                     "measurement conditions differ between the A, B and C latency runs (separate sessions); compare orders of magnitude only",
                     "matched-recipe transfer comparisons are the Prompt 1 T1-T4 controls; R9 (16 epochs) is NOT a matched comparison",
                     "no evidence about naturally mixed-script comments for any system"]}
    save_json(out, C.METRICS / "abc_summary.json")
    return out
