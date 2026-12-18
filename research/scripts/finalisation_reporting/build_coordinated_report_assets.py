"""Build report tables and figures for the coordinated held-out evaluation (Finalisation Prompt 2, rev2).

READS SAVED AGGREGATE OUTPUTS ONLY (CSV/JSON in artifacts/finalisation/coordinated_final/ plus documented
development/resource tables from earlier phases). No model is loaded, no inference is run, no prediction file
is opened, and nothing under coordinated_final/ is written.

Outputs: artifacts/finalisation/coordinated_reporting/{tables/*.csv, tables/*.md, figures/*.png, assets_manifest.json}

Usage: .venv/Scripts/python.exe scripts/finalisation_reporting/build_coordinated_report_assets.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "artifacts/finalisation/coordinated_final"
OUT = ROOT / "artifacts/finalisation/coordinated_reporting"
T, F = OUT / "tables", OUT / "figures"

# Fixed entity colours (identity never follows rank). Text stays in neutral ink.
COL = {"B4cal": "#2F6BBF", "R9c": "#D9822B", "C3aug": "#1F9E89", "SPEC(A+B)": "#6B6B6B",
       "C4": "#7FC8B8", "R9": "#0B5C4F", "B2b_aug": "#F2B77A", "F5c": "#9C5A17"}
INK, GRID = "#222222", "#DDDDDD"
LABELS = ["Vulgar-based", "Religious-Hostility", "Troll-based", "Insult-based", "Loathe-based",
          "Threat-based", "Race-based", "Sexual-based", "Political-Chaos"]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888888", "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 110})


def md(df: pd.DataFrame, nd: int = 4) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{nd}f}")
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False))


def save(df: pd.DataFrame, name: str, nd: int = 4) -> None:
    df.to_csv(T / f"{name}.csv", index=False)
    (T / f"{name}.md").write_text(md(df, nd), encoding="utf-8")


def savefig(fig, name: str) -> None:
    fig.savefig(F / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    T.mkdir(parents=True, exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)
    clean = pd.read_csv(D / "clean_metrics.csv")
    rob = pd.read_csv(D / "robustness_metrics.csv")
    cons = pd.read_csv(D / "consistency_metrics.csv")
    lng = pd.read_csv(D / "long_input_metrics.csv")
    prim = pd.read_csv(D / "comparisons_primary.csv")
    sec = pd.read_csv(D / "comparisons_secondary.csv")
    desc = pd.read_csv(D / "comparisons_descriptive.csv")
    ext = pd.read_csv(D / "external_results.csv")
    exts = json.loads((D / "external_summary.json").read_text(encoding="utf-8"))

    per = clean[clean.script.isin(["banglish", "bangla"])].copy()
    summ = clean[clean.script.str.startswith("SUMMARY_")].copy()

    # T1 clean performance, all scored/reused systems
    model_of = {"B4cal": "A (selected)", "B3o": "A ref", "B2a": "A ref", "B3_matched": "A ref", "XLMR": "A ref",
                "B3n": "A ref", "B3aug": "A ref", "ENS": "A ref (rejected ensemble)", "R9c": "B (selected)",
                "B2b_aug": "B alt", "F5c": "B alt", "C3aug": "C (selected)", "C4": "C alt", "R9": "C alt (failed dev eligibility)"}
    status = {k: ("previously known (Model A test, reused)" if k.startswith("A") else "first-time held-out")
              for k in set(model_of.values())}
    t1 = per[["system", "script", "n", "binary_macro_f1", "binary_accuracy", "binary_precision", "binary_recall",
              "binary_fpr", "binary_fnr", "ml_macro_f1", "ml_micro_f1", "ml_samples_f1", "ml_subset_accuracy",
              "binary_ece", "binary_brier", "ml_macro_ece", "ml_macro_brier", "binary_roc_auc",
              "binary_category_disagreement"]].copy()
    t1.insert(1, "role", t1.system.map(model_of))
    t1.insert(2, "evidence", t1.role.map(status))
    order = list(model_of)
    t1["o"] = t1.system.map(order.index)
    t1 = t1.sort_values(["o", "script"], ascending=[True, False]).drop(columns="o")
    t1["n"] = t1["n"].astype(int)
    save(t1, "T01_clean_performance_all")

    # T2 selected comparison incl. SPEC and script summaries
    s = summ.pivot_table(index="system", columns="script", values=["banglish", "bangla", "balanced", "worst", "gap"])
    rows = []
    for sysn in ["C3aug", "C4", "R9", "SPEC(A+B)"]:
        r = {"system": sysn}
        for m in ["ml_macro_f1", "binary_macro_f1"]:
            for k in ["banglish", "bangla", "balanced", "worst", "gap"]:
                r[f"{m}:{k}"] = s.loc[sysn, (k, f"SUMMARY_{m}")]
        rows.append(r)
    t2 = pd.DataFrame(rows)
    save(t2, "T02_script_summary_balanced_worst_gap")

    sel = per[((per.system == "B4cal") & (per.script == "banglish")) | ((per.system == "R9c") & (per.script == "bangla"))
              | (per.system == "C3aug")]
    t3 = sel[["system", "script", "binary_macro_f1", "ml_macro_f1", "ml_micro_f1", "binary_precision", "binary_recall",
              "binary_fpr", "binary_fnr", "binary_ece", "binary_brier", "ml_macro_ece", "binary_category_disagreement"]]
    save(t3, "T03_selected_systems_clean")

    # T4 per-category F1 (selected + alternatives)
    fc = [f"f1_{l}" for l in LABELS]
    t4 = per[per.system.isin(["B4cal", "R9c", "C3aug", "C4", "R9", "B2b_aug", "F5c", "ENS"])][["system", "script"] + fc]
    t4.columns = ["system", "script"] + LABELS
    save(t4, "T04_per_category_f1", 3)
    sup = per[per.system == "B4cal"][[f"support_{l}" for l in LABELS]].iloc[0].astype(int)
    save(pd.DataFrame({"category": LABELS, "test_support": sup.values}), "T04b_category_support", 0)

    # T5 robustness (core frozen conditions) for selected + alternatives
    core = ["SYN-S1", "SYN-S2", "SYN-S3", "TYP-S1", "TYP-S2", "TYP-S3", "NAT-S1", "NAT-S2", "NAT-S3"]
    r0 = rob[rob.normaliser.isna() | (rob.normaliser == "N1")]
    t5 = r0[r0.condition.isin(core) & r0.system.isin(["B4cal", "R9c", "C3aug", "C4", "R9", "B2b_aug", "F5c"])][
        ["system", "script", "condition", "n_pairs", "insufficient_support", "ml_f1_clean", "ml_f1_pert",
         "ml_abs_degradation", "ml_rel_degradation", "bin_f1_clean", "bin_f1_pert", "bin_abs_degradation",
         "binary_flip_rate", "category_change_rate"]]
    save(t5, "T05_robustness_core")

    # T6 normalisation (N1 advisory everywhere; N2 = Model A's adopted fuzzy normaliser, Model A only)
    nr = []
    for _, x in rob[rob.condition.isin(["SYN-S2", "TYP-S2", "NAT-S2"])].iterrows():
        if x.system not in ["B4cal", "R9c", "C3aug", "C4", "R9", "B2b_aug", "F5c"]:
            continue
        if x.normaliser == "N2":
            nr.append({"system": x.system, "script": x.script, "condition": x.condition, "normaliser": "N2",
                       "n_pairs": x.n_pairs, "ml_f1_pert": x.ml_f1_pert, "ml_f1_norm_pert": x.ml_f1_N2_pert,
                       "ml_recovery": x.ml_N2_recovery, "ml_clean_text_cost": x.ml_N2_clean_text_cost,
                       "bin_recovery": x.bin_N2_recovery})
        elif pd.notna(x.ml_N1_recovery):
            nr.append({"system": x.system, "script": x.script, "condition": x.condition, "normaliser": "N1",
                       "n_pairs": x.n_pairs, "ml_f1_pert": x.ml_f1_pert, "ml_f1_norm_pert": x.ml_f1_N1_pert,
                       "ml_recovery": x.ml_N1_recovery, "ml_clean_text_cost": x.ml_N1_clean_text_cost,
                       "bin_recovery": x.bin_N1_recovery})
    t6 = pd.DataFrame(nr)
    save(t6, "T06_normalisation_recovery")

    # T7 Unicode / formatting diagnostics (Bangla)
    t7 = rob[rob.condition.str.startswith(("U-", "FMT-")) & rob.system.isin(["R9c", "C3aug", "C4", "R9", "B2b_aug", "F5c"])][
        ["system", "condition", "n_pairs", "ml_f1_clean", "ml_f1_pert", "ml_abs_degradation", "binary_flip_rate"]]
    save(t7, "T07_unicode_formatting_diagnostics")

    # T8 family breakdown S2
    t8 = r0[r0.condition.str.startswith("FAM-") & r0.system.isin(["B4cal", "R9c", "C3aug"])][
        ["system", "script", "condition", "n_pairs", "insufficient_support", "ml_abs_degradation", "bin_abs_degradation",
         "binary_flip_rate"]]
    save(t8, "T08_perturbation_family_s2")

    # T9 R_bal per system (mean perturbed ML F1 over scripts x {SYN-S2, TYP-S2}); SPEC = B4cal Banglish + R9c Bangla
    def pert(sysn, sc, c):
        v = r0[(r0.system == sysn) & (r0.script == sc) & (r0.condition == c)].ml_f1_pert
        return float(v.iloc[0])
    rb = []
    for name, m in [("C3aug", ("C3aug", "C3aug")), ("C4", ("C4", "C4")), ("R9", ("R9", "R9")),
                    ("SPEC(A+B)", ("B4cal", "R9c"))]:
        vals = {f"{sc}:{c}": pert(m[i], sc, c) for i, sc in enumerate(["banglish", "bangla"]) for c in ["SYN-S2", "TYP-S2"]}
        rb.append({"system": name, **vals, "R_bal": np.mean(list(vals.values()))})
    t9 = pd.DataFrame(rb)
    save(t9, "T09_R_bal_point_estimates")

    # T10-12 comparisons
    pc = ["id", "description", "estimate", "group_ci_low", "group_ci_high", "block_ci_low", "block_ci_high",
          "p_two_sided_boot", "p_holm", "n_group_clusters", "n_block_clusters", "n_boot"]
    save(prim[pc], "T10_primary_family_holm")
    save(sec[pc], "T11_secondary_family_holm")
    save(desc[[c for c in pc if c not in ("p_two_sided_boot", "p_holm")]], "T12_descriptive_intervals_only")

    save(cons, "T13_cross_script_consistency")
    save(lng, "T14_long_input_sensitivity")

    e = ext.copy()
    save(e, "T15_external_results")
    ov = pd.DataFrame([{"dataset": k, **v} for k, v in exts["overlap"].items()])
    save(ov, "T15b_external_overlap", 0)
    bp = exts["boc_paired_C3aug_minus_R9c"]
    save(pd.DataFrame([{"comparison": "BOC binary macro-F1, C3aug minus R9c (paired row bootstrap, common B/C cohort)",
                        **bp}]), "T15c_boc_paired")

    # T16 development (validation, n=1,532) vs held-out (test, n=1,534) - documented dev numbers
    dev_b = pd.read_csv(ROOT / "artifacts/model_b/phase2/metrics/validation_clean_metrics.csv").set_index("model")
    dev_c = pd.read_csv(ROOT / "artifacts/model_c/phase2/metrics/validation_clean_metrics.csv").set_index("model")
    dev_a = pd.read_csv(ROOT / "artifacts/phase3/figures/data/f14_validation_vs_test.csv", encoding="utf-8-sig")
    dev_a = dev_a[dev_a.split == "validation"].set_index("model")
    tp = per.set_index(["system", "script"])
    dv = []
    for sysn in ["B4cal", "B3o", "B3aug", "B3n", "ENS", "XLMR"]:
        if sysn in dev_a.index:
            dv.append({"system": sysn, "script": "banglish", "dev_ml_macro_f1": dev_a.loc[sysn, "clean"],
                       "test_ml_macro_f1": tp.loc[(sysn, "banglish"), "ml_macro_f1"],
                       "dev_binary_macro_f1": np.nan, "test_binary_macro_f1": tp.loc[(sysn, "banglish"), "binary_macro_f1"],
                       "dev_source": "artifacts/phase3/figures/data/f14_validation_vs_test.csv"})
    for sysn in ["R9c", "B2b_aug", "F5c"]:
        dv.append({"system": sysn, "script": "bangla", "dev_ml_macro_f1": dev_b.loc[sysn, "ml_macro_f1"],
                   "test_ml_macro_f1": tp.loc[(sysn, "bangla"), "ml_macro_f1"],
                   "dev_binary_macro_f1": dev_b.loc[sysn, "binary_macro_f1"],
                   "test_binary_macro_f1": tp.loc[(sysn, "bangla"), "binary_macro_f1"],
                   "dev_source": "artifacts/model_b/phase2/metrics/validation_clean_metrics.csv"})
    for sysn in ["C3aug", "C4", "R9"]:
        for sc in ["banglish", "bangla"]:
            dv.append({"system": sysn, "script": sc, "dev_ml_macro_f1": dev_c.loc[sysn, f"{sc}__ml_macro_f1"],
                       "test_ml_macro_f1": tp.loc[(sysn, sc), "ml_macro_f1"],
                       "dev_binary_macro_f1": dev_c.loc[sysn, f"{sc}__binary_macro_f1"],
                       "test_binary_macro_f1": tp.loc[(sysn, sc), "binary_macro_f1"],
                       "dev_source": "artifacts/model_c/phase2/metrics/validation_clean_metrics.csv"})
    t16 = pd.DataFrame(dv)
    t16["ml_gap_test_minus_dev"] = t16.test_ml_macro_f1 - t16.dev_ml_macro_f1
    t16["bin_gap_test_minus_dev"] = t16.test_binary_macro_f1 - t16.dev_binary_macro_f1
    save(t16, "T16_dev_vs_test")

    # ---------------- figures ----------------
    # F01 clean ML / binary F1 by script for selected + SPEC
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={"wspace": 0.55})
    items = [("B4cal", "banglish"), ("C3aug", "banglish"), ("R9c", "bangla"), ("C3aug", "bangla")]
    for ax, m, lo in zip(axes, ["ml_macro_f1", "binary_macro_f1"], [0.60, 0.92]):
        ys = np.arange(len(items))[::-1]
        for y, (sysn, sc) in zip(ys, items):
            v = tp.loc[(sysn, sc), m]
            ax.hlines(y, lo, v, color=COL[sysn], lw=2)
            ax.plot(v, y, "o", ms=8, color=COL[sysn], mec="white", mew=1.5)
            ax.text(v + (0.002 if m == "ml_macro_f1" else 0.0008), y, f"{v:.3f}", va="center", color=INK)
        ax.set_yticks(ys, [f"{a} · {b}" for a, b in items])
        ax.set_xlim(lo, (0.72 if m == "ml_macro_f1" else 0.97))
        ax.set_title(("Multi-label macro-F1" if m == "ml_macro_f1" else "Binary macro-F1") + f" (axis starts at {lo})",
                     loc="left", color=INK)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Clean held-out performance of the selected systems by script (n = 1,534 source pairs; internal test)",
                 x=0.01, ha="left", color=INK)
    savefig(fig, "F01_selected_clean_by_script")

    # F02 dev vs test (ML F1) as a dumbbell per system/script
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sub = t16[t16.system.isin(["B4cal", "R9c", "C3aug", "C4", "R9", "B2b_aug", "F5c"])].reset_index(drop=True)
    ys = np.arange(len(sub))[::-1]
    for y, r in zip(ys, sub.itertuples()):
        c = COL.get(r.system, "#999999")
        ax.hlines(y, r.dev_ml_macro_f1, r.test_ml_macro_f1, color=c, lw=2, alpha=0.6)
        ax.plot(r.dev_ml_macro_f1, y, "o", ms=7, mfc="white", mec=c, mew=1.8)
        ax.plot(r.test_ml_macro_f1, y, "o", ms=7, color=c, mec="white", mew=1)
        ax.text(max(r.dev_ml_macro_f1, r.test_ml_macro_f1) + 0.002, y,
                f"{r.test_ml_macro_f1 - r.dev_ml_macro_f1:+.3f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(ys, [f"{r.system} · {r.script}" for r in sub.itertuples()])
    ax.set_xlabel("multi-label macro-F1   (open = validation, n = 1,532;  filled = internal test, n = 1,534)")
    ax.set_title("Development to held-out change in multi-label macro-F1 (label = test minus validation)", loc="left")
    ax.grid(axis="y", visible=False)
    savefig(fig, "F02_dev_vs_test")

    # F03 severity curves (perturbed ML F1), small multiples per script x family
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharey=True, gridspec_kw={"hspace": 0.4})
    for (i, sc), (j, fam) in [((i, sc), (j, fam)) for i, sc in enumerate(["banglish", "bangla"]) for j, fam in enumerate(["SYN", "TYP"])]:
        ax = axes[i, j]
        syss = ["B4cal", "C3aug", "C4", "R9"] if sc == "banglish" else ["R9c", "C3aug", "B2b_aug", "F5c", "C4", "R9"]
        for sysn in syss:
            ys = [tp.loc[(sysn, sc), "ml_macro_f1"]] + [pert(sysn, sc, f"{fam}-S{k}") for k in (1, 2, 3)]
            ax.plot([0, 1, 2, 3], ys, "-o", color=COL[sysn], lw=2 if sysn in ("B4cal", "R9c", "C3aug") else 1,
                    ms=4, label=sysn, alpha=1 if sysn in ("B4cal", "R9c", "C3aug") else 0.75)
        ax.set_xticks([0, 1, 2, 3], ["clean", "S1", "S2", "S3"])
        ax.set_title(f"{sc.capitalize()} · {fam} (synthetic)", loc="left")
        ax.legend(fontsize=7, frameon=False, loc="lower left")
    axes[0, 0].set_ylabel("multi-label macro-F1")
    axes[1, 0].set_ylabel("multi-label macro-F1")
    fig.suptitle("Perturbed multi-label macro-F1 by severity (synthetic, linguistically unverified; clean = full cohort)",
                 x=0.01, ha="left")
    savefig(fig, "F03_robustness_by_severity")

    # F04 absolute perturbed F1 vs degradation (S2)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, c in zip(axes, ["SYN-S2", "TYP-S2"]):
        for sysn, sc in [("B4cal", "banglish"), ("C3aug", "banglish"), ("C4", "banglish"), ("R9", "banglish"),
                         ("R9c", "bangla"), ("C3aug", "bangla"), ("C4", "bangla"), ("R9", "bangla"),
                         ("B2b_aug", "bangla"), ("F5c", "bangla")]:
            x = r0[(r0.system == sysn) & (r0.script == sc) & (r0.condition == c)].iloc[0]
            ax.plot(x.ml_abs_degradation, x.ml_f1_pert, "o" if sc == "banglish" else "s", ms=8, color=COL[sysn],
                    mec="white", mew=1.2)
            ax.annotate(f"{sysn}·{'BL' if sc == 'banglish' else 'BN'}", (x.ml_abs_degradation, x.ml_f1_pert),
                        textcoords="offset points", xytext=(5, 3), fontsize=7, color=INK)
        ax.set_xlabel("absolute ML-F1 degradation (clean - perturbed)")
        ax.set_title(c + "  (circle = Banglish, square = Bangla)", loc="left")
    axes[0].set_ylabel("perturbed multi-label macro-F1")
    fig.suptitle("Lower degradation does not imply higher perturbed performance", x=0.01, y=1.04, ha="left")
    savefig(fig, "F04_perturbed_vs_degradation")

    # F05 per-category heatmap (selected)
    hm = []
    names = []
    for sysn, sc in [("B4cal", "banglish"), ("C3aug", "banglish"), ("R9c", "bangla"), ("C3aug", "bangla")]:
        hm.append([tp.loc[(sysn, sc), f"f1_{l}"] for l in LABELS])
        names.append(f"{sysn} · {sc}")
    hm = np.array(hm)
    fig, ax = plt.subplots(figsize=(9.5, 2.8))
    im = ax.imshow(hm, cmap="Blues", vmin=0.4, vmax=0.9, aspect="auto")
    ax.set_xticks(range(len(LABELS)), [f"{l}\n(n={sup.iloc[k]})" for k, l in enumerate(LABELS)], fontsize=7)
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            ax.text(j, i, f"{hm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if hm[i, j] > 0.72 else INK)
    fig.colorbar(im, ax=ax, fraction=0.025, label="F1")
    ax.set_title("Per-category F1, selected systems (internal test; n = category support)", loc="left")
    savefig(fig, "F05_per_category_f1")

    # F06 cross-script consistency
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"wspace": 0.45})
    cc = cons[cons.condition == "CLEAN"].set_index("system")
    syss = ["C3aug", "C4", "R9", "SPEC(A+B)"]
    for ax, m, ttl in [(axes[0], "binary_agreement", "Clean binary agreement (Banglish vs Bangla)"),
                       (axes[1], "exact_category_agreement", "Clean exact category-set agreement")]:
        v = [cc.loc[s, m] for s in syss]
        ax.barh(range(len(syss))[::-1], v, color=[COL[s] for s in syss], height=0.6, edgecolor="white", linewidth=2)
        for k, (s, x) in enumerate(zip(syss, v)):
            ax.text(x + 0.005, len(syss) - 1 - k, f"{x:.3f}", va="center", fontsize=8)
        ax.set_yticks(range(len(syss))[::-1], syss)
        ax.set_xlim(0, 1.08)
        ax.set_title(ttl, loc="left")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Cross-script consistency (agreement is not accuracy; shared errors count as agreement)", x=0.01, y=1.06, ha="left")
    savefig(fig, "F06_cross_script_consistency")

    # F07 calibration
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"wspace": 0.5})
    items2 = [("B4cal", "banglish"), ("C3aug", "banglish"), ("R9c", "bangla"), ("C3aug", "bangla"), ("R9", "banglish"),
              ("R9", "bangla")]
    for ax, m in zip(axes, ["binary_ece", "ml_macro_ece"]):
        v = [tp.loc[k, m] for k in items2]
        ax.barh(range(len(items2))[::-1], v, color=[COL[k[0]] for k in items2], height=0.6, edgecolor="white", linewidth=2)
        for k, x in enumerate(v):
            ax.text(x + 0.0005, len(items2) - 1 - k, f"{x:.4f}", va="center", fontsize=8)
        ax.set_yticks(range(len(items2))[::-1], [f"{a} · {b}" for a, b in items2])
        ax.set_title(("Binary ECE" if m == "binary_ece" else "Multi-label macro ECE") + " (lower is better)", loc="left")
        ax.grid(axis="y", visible=False)
    savefig(fig, "F07_calibration_ece")

    # F08 forest plot of comparisons
    allc = pd.concat([prim.assign(fam="primary"), sec.assign(fam="secondary"), desc.assign(fam="descriptive")])
    allc = allc.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    famc = {"primary": "#1F9E89", "secondary": "#2F6BBF", "descriptive": "#888888"}
    for i, r in allc.iterrows():
        ax.hlines(i, r.block_ci_low, r.block_ci_high, color=famc[r.fam], lw=1, alpha=0.45)
        ax.hlines(i, r.group_ci_low, r.group_ci_high, color=famc[r.fam], lw=2.5)
        ax.plot(r.estimate, i, "o", color=famc[r.fam], ms=6, mec="white")
        lab = f"{r.id}  p_Holm={r.p_holm:.3f}" if pd.notna(r.get("p_holm")) else f"{r.id}  (interval only)"
        ax.text(0.062, i, lab, va="center", fontsize=7.5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(allc)), [str(d)[:78] for d in allc.description], fontsize=7)
    ax.set_xlim(-0.08, 0.1)
    ax.set_xlabel("estimate (thick = 95% pair-cluster CI; thin = source-row-block sensitivity CI)")
    ax.set_title("Frozen comparison plan: estimates and 95% intervals (2,000 bootstrap replicates, seed 42)", loc="left")
    ax.grid(axis="y", visible=False)
    savefig(fig, "F08_comparisons_forest")

    # F09 external
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"wspace": 0.35})
    for ax, ds, ttl in zip(axes, ["tb_olid", "mendeley_58sff5bdxd", "boc"],
                           ["TB-OLID (Banglish; unpaired vs Model A aggregate)", "Mendeley (Banglish; exploratory)",
                            "BOC (Bangla; common B/C cohort)"]):
        x = ext[ext.dataset == ds]
        ys = np.arange(len(x))[::-1]
        ax.barh(ys, x.binary_macro_f1, color=[COL.get(m, "#999999") for m in x.model], height=0.6,
                edgecolor="white", linewidth=2)
        for y, (_, r) in zip(ys, x.iterrows()):
            fpr = "" if pd.isna(r.fpr) else f"  FPR {r.fpr:.2f}"
            ax.text(r.binary_macro_f1 + 0.005, y, f"{r.binary_macro_f1:.3f}{fpr}", va="center", fontsize=7.5)
        ax.set_yticks(ys, x.model)
        ax.set_xlim(0, 1.15)
        ax.set_title(ttl + f"\nn = {int(x.n.iloc[0]):,}", loc="left", fontsize=8.5)
        ax.set_xlabel("binary macro-F1")
        ax.grid(axis="y", visible=False)
    fig.suptitle("External evaluation (binary only; label definitions differ from ToxiScan)", x=0.01, y=1.08, ha="left")
    savefig(fig, "F09_external_binary")

    # F10 performance vs documented single-call CPU latency (export measurements, different sessions)
    res = pd.DataFrame([
        {"system": "B4cal", "script": "banglish", "latency_ms": 6.4, "src": "MODEL_C_PHASE_2_REPORT.md cross-model table (Model A export single call)"},
        {"system": "R9c", "script": "bangla", "latency_ms": 20.8, "src": "MODEL_B_PHASE_2_REPORT.md (export median)"},
        {"system": "B2b_aug", "script": "bangla", "latency_ms": 1.8, "src": "MODEL_B_PHASE_2_REPORT.md (export median)"},
        {"system": "F5c", "script": "bangla", "latency_ms": 22.6, "src": "MODEL_B_PHASE_2_REPORT.md (export median)"},
        {"system": "C3aug", "script": "banglish", "latency_ms": 3.0, "src": "MODEL_C_PHASE_2_REPORT.md (export median)"},
        {"system": "C3aug", "script": "bangla", "latency_ms": 3.0, "src": "MODEL_C_PHASE_2_REPORT.md (export median)"},
        {"system": "C4", "script": "banglish", "latency_ms": 3.0, "src": "MODEL_C_PHASE_2_REPORT.md (export median)"},
        {"system": "C4", "script": "bangla", "latency_ms": 3.0, "src": "MODEL_C_PHASE_2_REPORT.md (export median)"},
        {"system": "R9", "script": "banglish", "latency_ms": 23.0, "src": "MODEL_C_PHASE_2_REPORT.md (export median)"},
        {"system": "R9", "script": "bangla", "latency_ms": 23.0, "src": "MODEL_C_PHASE_2_REPORT.md (export median)"}])
    res["ml_macro_f1_test"] = [tp.loc[(r.system, r.script), "ml_macro_f1"] for r in res.itertuples()]
    save(res, "T17_performance_vs_documented_latency")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for r in res.itertuples():
        ax.plot(r.latency_ms, r.ml_macro_f1_test, "o" if r.script == "banglish" else "s", ms=8, color=COL[r.system],
                mec="white", mew=1.2)
        off = {("C3aug", "banglish"): (6, -9), ("C4", "banglish"): (-34, 3), ("C3aug", "bangla"): (6, -2)}.get(
            (r.system, r.script), (5, 2))
        ax.annotate(f"{r.system}·{'BL' if r.script == 'banglish' else 'BN'}", (r.latency_ms, r.ml_macro_f1_test),
                    textcoords="offset points", xytext=off, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 5, 10, 20, 30], ["2", "3", "5", "10", "20", "30"])
    ax.minorticks_off()
    ax.set_xlabel("documented median single-comment CPU latency of each export bundle, ms (log; separate sessions)")
    ax.set_ylabel("held-out ML macro-F1")
    ax.set_title("Performance vs documented latency (order-of-magnitude comparison only)", loc="left")
    savefig(fig, "F10_performance_vs_latency")

    man = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted(list(T.glob("*")) + list(F.glob("*")))}
    (OUT / "assets_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"tables: {len(list(T.glob('*.csv')))}, figures: {len(list(F.glob('*.png')))}")


if __name__ == "__main__":
    main()
