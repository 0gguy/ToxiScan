"""Model C Prompt 2 figures from saved results only: static PNG (matplotlib) + three offline interactive HTML (Plotly).
Each figure's numbers are saved beside it as ``<name>_data.csv``. No raw harmful comment is drawn. Style and colours follow the
Prompt 1 figures (blue/orange = Banglish/Bangla; one fixed colour per model; recessive grid)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from .. import figs as F1  # noqa: E402
from . import cfg as C  # noqa: E402
from .io import load_json, read_csv  # noqa: E402

F = C.FIGURES
SCOL, INK2 = F1.SCOL, F1.INK2
MC = {"C3": "#00a383", "C4": "#7c5cd6", "C3aug": "#f2a600", "R2": "#c2255c", "R9": "#2e3a59", "R10": "#ee7fac", "R8": "#8a6d3b",
      "Model A B4cal": "#6b7a8f", "Model B R9c": "#b8a1e3", "A+B specialists (B4cal + R9c)": "#9a9a9a"}
CANDS = ["C3", "C4", "C3aug", "R2", "R9"]


def _style(ax, t, x, y):
    F1._style(ax, t, x, y)


def _save(fig, name, data):
    fig.tight_layout()
    fig.savefig(F / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    data.to_csv(F / f"{name}_data.csv", index=False, encoding="utf-8")
    return name


def _html(fig, name, data):
    fig.write_html(F / f"{name}.html", include_plotlyjs="directory", full_html=True)
    data.to_csv(F / f"{name}_data.csv", index=False, encoding="utf-8")
    return name


def _ece(y, p, n=10):
    b = np.minimum((p * n).astype(int), n - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(n) if (b == i).any()))


def stage_figures2():
    F.mkdir(parents=True, exist_ok=True)
    M, D = C.METRICS, C.DIAGNOSTICS
    made = []
    # g01 learning curves + seed
    rows = []
    for k, p in (("R2", C.P1 / "metrics/history__mc_xlmr_T3_s42.csv"), ("R8", C.P1 / "metrics/history__mc_xlmr_T3_s17.csv"),
                 ("R9", M / "history__mc2_xlmr_T3_ep16_s42.csv"), ("R10", M / "history__mc2_xlmr_T3_ep16_s17.csv")):
        if p.exists():
            h = pd.read_csv(p)
            rows += [{"run": k, "epoch": int(e), "dev_sel_balanced_bestglobal": float(v)} for e, v in zip(h.epoch, h.dev_sel_ml_balanced_bestglobal)]
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for k, g in t.groupby("run"):
        ax.plot(g.epoch, g.dev_sel_balanced_bestglobal, marker="o", ms=3, lw=2, color=MC[k], ls="--" if k in ("R8", "R10") else "-",
                label=f"{k}{' (seed 17, non-selectable)' if k in ('R8', 'R10') else ''}")
    _style(ax, "XLM-R unified: DEV_SEL balanced ML F1 by epoch (R2/R8: 10-epoch cap; R9/R10: 16)", "epoch", "balanced ML macro-F1")
    ax.set_ylim(0.3, 0.72)
    ax.legend(frameon=False, fontsize=8)
    made.append(_save(fig, "g01_learning_curves_seed", t))
    # g02 precision
    np_ = load_json(M / "neural_postproc_prompt2.json")
    p1 = load_json(C.P1 / "metrics/neural_postproc_summary.json")
    rows = []
    for k, src in (("R2", p1["R2"]["precision"]), ("R9", np_["R9"]["precision"])):
        for prec in ("gpu_fp32", "gpu_bf16"):
            if prec in src:
                rows.append({"model": k, "precision": prec, "max_abs_dp": src[prec]["max_abs_dp"],
                             "category_decision_changes": src[prec]["category_decision_changes_at_0.5"]})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(t))
    ax.bar(x, t.max_abs_dp, color=["#3d4a5c" if p == "gpu_fp32" else "#a7b1bf" for p in t.precision], width=.6)
    ax.set_yscale("log")
    ax.axhline(1e-3, color="#c2255c", lw=1, ls="--")
    ax.text(len(t) - .5, 1.2e-3, "allowed limit 1e-3", fontsize=8, color="#c2255c", ha="right")
    ax.set_xticks(x, [f"{m}\n{p}" for m, p in zip(t.model, t.precision)], fontsize=8)
    _style(ax, "GPU vs CPU-fp32 reference on DEV_CAL: max |Δp| (log)", "", "max |Δ probability|")
    made.append(_save(fig, "g02_precision", t))
    # g03 mixed-script repair
    old = read_csv(C.P1 / "diagnostics/mixed_script_summary.csv")
    old = old[old.rule == "ALL"]
    fit = read_csv(D / "mixed_script_p1_items_fit_only_C3.csv")
    new = read_csv(D / "mixed_script_v2_summary.csv")
    new = new[new.scope == "ALL"]
    rows = [{"source": "P1 items, classical refit on FIT+DEV (INVALID: in-sample)", "model": "C3 (P1)",
             "bin_acc_mixed": float(old[old.model == "modelC_union_lr"].binary_acc_mixed.iloc[0])},
            {"source": "P1 items, FIT-only C3 refit (secondary)", "model": "C3 FIT-only", "bin_acc_mixed": float(fit[fit.scope == "ALL"].bin_acc_mixed.iloc[0])}]
    rows += [{"source": "v2 items from validation pairs (out-of-fitting-sample)", "model": m, "bin_acc_mixed": float(a)}
             for m, a in zip(new.model, new.bin_acc_mixed)]
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    y = np.arange(len(t))
    ax.barh(y, t.bin_acc_mixed, color=[("#c9c9c9" if "INVALID" in s else MC.get(m, "#555555")) for s, m in zip(t.source, t.model)], height=.6)
    ax.set_yticks(y, [f"{m}  [{s.split(' (')[0]}]" for m, s in zip(t.model, t.source)], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0.7, 1.0)
    for i, v in enumerate(t.bin_acc_mixed):
        ax.text(v + .002, i, f"{v:.3f}", va="center", fontsize=7, color=INK2)
    _style(ax, "Mixed-script binary accuracy: Prompt 1 (light grey = INVALID) vs corrected v2 (n=110)", "binary accuracy (x from 0.7)", "")
    made.append(_save(fig, "g03_mixed_script_repair", t))
    rob = read_csv(M / "validation_robustness.csv")
    # g04/g05 severity per script
    for nm_, s in (("g04_banglish_severity", "banglish"), ("g05_bangla_severity", "bangla")):
        x = rob[(rob.script == s) & rob.condition.isin([f"{g}-{v}" for g in ("SYN", "TYP", "NAT") for v in ("S1", "S2", "S3")])]
        x = x[x.n_pairs >= 50][["model", "group", "severity", "n_pairs", "ml_f1_a", "ml_f1_b", "ml_abs_degradation"]]
        groups = [g for g in ("SYN", "TYP", "NAT") if g in set(x.group)]
        fig, axs = plt.subplots(1, len(groups), figsize=(3.4 * len(groups), 3.6), sharey=True)
        axs = np.atleast_1d(axs)
        for ax, g in zip(axs, groups):
            for m in CANDS:
                z = x[(x.model == m) & (x.group == g)].sort_values("severity")
                ax.plot(z.severity, z.ml_abs_degradation, marker="o", ms=4, lw=2, color=MC[m], label=m)
            _style(ax, f"{s.capitalize()} {g}", "severity", "ML F1 degradation" if g == groups[0] else "")
        axs[0].legend(frameon=False, fontsize=7)
        made.append(_save(fig, nm_, x))
    # g06 family
    x = rob[rob.condition.str.startswith("FAM") & rob.model.isin(["C3aug", "R9"])][["model", "script", "condition", "n_pairs", "ml_abs_degradation"]]
    x = x[x.n_pairs >= 50]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, s in zip(axs, C.SCRIPTS):
        z = x[x.script == s].pivot_table(index="condition", columns="model", values="ml_abs_degradation").sort_values("C3aug")
        yy = np.arange(len(z))
        for j, m in enumerate(["C3aug", "R9"]):
            ax.barh(yy + (j - .5) * .38, z[m], height=.36, color=MC[m], label=m)
        ax.set_yticks(yy, [c.replace("FAM-", "").replace("-S2", "") for c in z.index], fontsize=7)
        _style(ax, f"{s.capitalize()}: one-family S2 perturbations", "ML F1 degradation", "")
        ax.axvline(0, color="#bbbbbb", lw=.8)
    axs[0].legend(frameon=False, fontsize=8)
    made.append(_save(fig, "g06_family_degradation", x))
    # g07 unicode / formatting
    x = rob[(rob.condition.str.startswith("U-") | rob.condition.str.startswith("FMT")) & rob.model.isin(CANDS)][
        ["model", "script", "condition", "n_pairs", "ml_abs_degradation", "bin_abs_degradation"]]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    conds = sorted(x.condition.unique())
    yy = np.arange(len(conds))
    for j, m in enumerate(CANDS):
        z = x[x.model == m].set_index("condition").reindex(conds)
        ax.barh(yy + (j - 2) * .16, z.ml_abs_degradation.fillna(0), height=.15, color=MC[m], label=m)
    ax.set_yticks(yy, conds, fontsize=8)
    ax.axvline(0, color="#bbbbbb", lw=.8)
    _style(ax, "Bangla Unicode/formatting variants: ML F1 change (canonical forms should be ~0)", "ML F1 degradation", "")
    ax.legend(frameon=False, fontsize=7, ncol=5, loc="lower right")
    made.append(_save(fig, "g07_unicode_formatting", x))
    # g08 coverage
    cov = read_csv(C.PERTURBATIONS / "coverage.csv")
    x = cov[(cov.split == "validation") & cov.condition.isin(["SYN-S1", "SYN-S2", "SYN-S3", "TYP-S1", "TYP-S2", "TYP-S3", "NAT-S1", "NAT-S2", "NAT-S3"])]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    conds = sorted(x.condition.unique())
    xx = np.arange(len(conds))
    for j, s in enumerate(C.SCRIPTS):
        z = x[x.script == s].set_index("condition").reindex(conds)
        ax.bar(xx + (j - .5) * .38, z.share_changed.fillna(0), width=.36, color=SCOL[s], label=s.capitalize())
    ax.set_xticks(xx, conds, fontsize=8)
    _style(ax, "Validation perturbation coverage (share of pairs changed); Bangla NAT has almost no evidence", "", "share changed")
    ax.legend(frameon=False, fontsize=8)
    made.append(_save(fig, "g08_coverage", x))
    # g09 agreement under noise / g10 both-correct
    cons = read_csv(M / "validation_consistency_under_noise.csv")
    x = cons[cons.noise == "SYN-S2"]
    systems = [s for s in ["C3", "C4", "C3aug", "R2", "R9", "A+B specialists (B4cal + R9c)"] if s in set(x.system)]
    conds = ["A_both_original", "B_pert_banglish_orig_bangla", "C_orig_banglish_pert_bangla", "D_both_perturbed", "E_both_perturbed_N1"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for s in systems:
        z = x[x.system == s].set_index("condition").reindex(conds)
        ax.plot(range(5), z.binary_agreement, marker="o", ms=4, lw=2, color=MC.get(s, "#555"), label=s)
    ax.set_xticks(range(5), ["A orig/orig", "B pert/orig", "C orig/pert", "D pert/pert", "E pert+N1"], fontsize=8)
    _style(ax, "Cross-script binary agreement under SYN-S2 noise (same pairs)", "", "binary decision agreement")
    ax.legend(frameon=False, fontsize=7)
    made.append(_save(fig, "g09_agreement_under_noise", x))
    z = x[x.condition == "D_both_perturbed"].set_index("system").loc[systems]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    left = np.zeros(len(z))
    for col, c_ in (("both_correct", "#00a383"), ("only_banglish_correct", SCOL["banglish"]), ("only_bangla_correct", SCOL["bangla"]),
                    ("both_wrong", "#3d4a5c")):
        ax.barh(range(len(z)), z[col], left=left, color=c_, label=col.replace("_", " "), height=.6, edgecolor="white", lw=1)
        left += z[col].values
    ax.set_yticks(range(len(z)), z.index, fontsize=8)
    ax.set_xlim(0.8, 1.0)
    _style(ax, "Both scripts perturbed (SYN-S2): binary correctness of the two renderings (x from 0.8)", "share of pairs", "")
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.42))
    made.append(_save(fig, "g10_both_correct_wrong", z.reset_index()))
    # g11 recovery / g12 clean cost
    x = rob[rob.condition.isin(["SYN-S2", "TYP-S2", "NAT-S2"]) & (rob.n_pairs >= 50) & rob.model.isin(CANDS)]
    x = x[["model", "script", "condition", "ml_abs_degradation", "N1_ml_recovery", "N2_ml_recovery", "N1_ml_clean_cost", "N2_ml_clean_cost"]]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, s in zip(axs, C.SCRIPTS):
        z = x[x.script == s]
        lab = [f"{m}\n{c}" for m, c in zip(z.model, z.condition)]
        xx = np.arange(len(z))
        ax.bar(xx - .2, z.N1_ml_recovery, .38, color="#3d4a5c", label="N1 recovery")
        ax.bar(xx + .2, z.N2_ml_recovery.fillna(0), .38, color="#a7b1bf", label="N2 recovery (classical, exploratory)")
        ax.set_xticks(xx, lab, fontsize=6, rotation=90)
        ax.axhline(0, color="#bbbbbb", lw=.8)
        _style(ax, f"{s.capitalize()}: ML F1 recovered by normalising perturbed text", "", "F1(norm pert) - F1(pert)")
    axs[0].legend(frameon=False, fontsize=7)
    made.append(_save(fig, "g11_normalisation_recovery", x))
    z = rob[(rob.condition == "SYN-S2") & rob.model.isin(CANDS)][["model", "script", "N1_ml_clean_cost", "N2_ml_clean_cost"]]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for j, s in enumerate(C.SCRIPTS):
        q = z[z.script == s].set_index("model").reindex(CANDS)
        ax.bar(np.arange(5) + (j - .5) * .38, q.N1_ml_clean_cost, .36, color=SCOL[s], label=s.capitalize())
    ax.set_xticks(range(5), CANDS)
    ax.axhline(0, color="#bbbbbb", lw=.8)
    _style(ax, "Clean-text cost of N1 normalisation (positive = clean F1 lost)", "", "F1(clean) - F1(N1 clean)")
    ax.legend(frameon=False, fontsize=8)
    made.append(_save(fig, "g12_clean_text_cost", z))
    # g13 augmentation & exposure
    ef = load_json(M / "dev_sel_EF_summary.json")
    rows = [{"config": k, **{m: v.get(m) for m in ("clean_balanced", "R_bal", "D_bal")}} for k, v in ef["summaries"].items()
            if isinstance(v, dict) and "R_bal" in v]
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    xx = np.arange(len(t))
    ax.bar(xx - .2, t.clean_balanced, .38, color="#3d4a5c", label="clean balanced ML F1")
    ax.bar(xx + .2, t.R_bal, .38, color="#f2a600", label="R_bal (perturbed, balanced)")
    ax.set_ylim(0.6, 0.68)
    ax.set_xticks(xx, t.config)
    _style(ax, "DEV_SEL: normalisation-aware (E), augmentation (F), duplicate-exposure control (F_dup)", "", "ML macro-F1 (y from 0.6)")
    ax.legend(frameon=False, fontsize=8)
    made.append(_save(fig, "g13_augmentation_exposure", t))
    # g14 per-category
    cat = read_csv(M / "validation_robustness_per_category.csv")
    x = cat[cat.condition.isin(["SYN-S2", "TYP-S2"]) & cat.model.isin(["C3aug", "R9"])]
    z = x.groupby(["model", "script", "label"]).f1_drop.mean().reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, m in zip(axs, ["C3aug", "R9"]):
        q = z[z.model == m].pivot(index="label", columns="script", values="f1_drop").reindex(C.LABELS)
        yy = np.arange(len(q))
        for j, s in enumerate(C.SCRIPTS):
            ax.barh(yy + (j - .5) * .38, q[s], .36, color=SCOL[s], label=s.capitalize())
        ax.set_yticks(yy, q.index, fontsize=8)
        ax.axvline(0, color="#bbbbbb", lw=.8)
        _style(ax, f"{m}: per-category F1 drop (mean of SYN-S2, TYP-S2)", "F1 drop", "")
    axs[0].legend(frameon=False, fontsize=8)
    made.append(_save(fig, "g14_per_category_robustness", z))
    # g15 calibration under noise (binary ECE, clean vs SYN-S2 / TYP-S2), from saved pool predictions
    from .. import data as DD
    from .pert import load as load_pert
    from .val import pool_preds, tid
    val = DD.load()["val"].set_index("instance_id")
    pert = load_pert("validation")
    pert = pert[pert.changed & pert.condition.isin(["SYN-S2", "TYP-S2"])]
    rows = []
    for m in CANDS:
        z_ = pool_preds(m)
        idx = {t_: i for i, t_ in enumerate(z_["text_id"])}
        pb = np.asarray(z_["p_toxic"])
        for s in C.SCRIPTS:
            v = val[val.script == s]
            y = v[C.BINARY].values
            rows.append({"model": m, "script": s, "condition": "clean", "ece": _ece(y, pb[[idx[tid(t_)] for t_ in v.text]])})
            for cond in ("SYN-S2", "TYP-S2"):
                g = pert[(pert.script == s) & (pert.condition == cond)]
                yy_ = val.loc[g.instance_id, C.BINARY].values
                rows.append({"model": m, "script": s, "condition": cond, "ece": _ece(yy_, pb[[idx[tid(t_)] for t_ in g.perturbed]])})
    t = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, s in zip(axs, C.SCRIPTS):
        q = t[t.script == s].pivot(index="model", columns="condition", values="ece").reindex(CANDS)
        xx = np.arange(5)
        for j, (c_, col) in enumerate((("clean", "#3d4a5c"), ("SYN-S2", "#a7b1bf"), ("TYP-S2", "#dcdfe4"))):
            ax.bar(xx + (j - 1) * .27, q[c_], .25, color=col, label=c_, edgecolor="#888" if c_ == "TYP-S2" else None, lw=.5)
        ax.axhline(0.03, color="#c2255c", lw=1, ls="--")
        ax.text(4.4, 0.0305, "0.03", color="#c2255c", fontsize=7, ha="right", va="bottom")
        ax.set_xticks(xx, CANDS)
        _style(ax, f"{s.capitalize()}: binary ECE, clean vs S2 noise", "", "ECE (10 equal-width bins)")
    axs[0].legend(frameon=False, fontsize=8)
    made.append(_save(fig, "g15_calibration_under_noise", t))
    # g16 subgroups + block
    sg = read_csv(D / "validation_subgroups_prompt2.csv")
    x = sg[sg.model.isin(["C3aug", "R9"]) & (sg.subgroup != "all")]
    blk = read_csv(D / "block_vs_random_C3aug.csv")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    q = x.pivot_table(index="subgroup", columns=["model", "script"], values="ml_macro_f1")
    yy = np.arange(len(q))
    for j, (m, s) in enumerate([(m, s) for m in ("C3aug", "R9") for s in C.SCRIPTS]):
        axs[0].scatter(q[(m, s)], yy, color=SCOL[s], marker="o" if m == "C3aug" else "s", s=28, label=f"{m} {s}", zorder=3)
    axs[0].set_yticks(yy, q.index, fontsize=8)
    _style(axs[0], "Validation subgroups: ML macro-F1 (circle C3aug, square R9)", "ML macro-F1", "")
    axs[0].legend(frameon=False, fontsize=7)
    b = blk[blk.region == "ALL (pooled)"]
    lab = [f"{'C3aug' if m == 'modelC_union_lr_aug' else 'C3 (P1)'}\n{s_.replace('_', ' ')}" for m, s_ in zip(b.model, b.scheme)]
    axs[1].bar(range(len(b)), b.ml_balanced, color=["#a7b1bf" if "block" in s_ else "#3d4a5c" for s_ in b.scheme], width=.6)
    axs[1].set_xticks(range(len(b)), lab, fontsize=7)
    _style(axs[1], "Source-row blocks: random CV vs block-held-out", "", "balanced ML macro-F1")
    made.append(_save(fig, "g16_subgroups_source_shift", pd.concat([x.assign(panel="subgroups"), b.assign(panel="block")], ignore_index=True)))
    # g17 external
    ep = C.EXTERNAL / "external_binary_results.csv"
    if ep.exists():
        e = read_csv(ep)
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ds = list(e.dataset.unique())
        models = [m for m in CANDS if m in set(e.model)]
        for j, m in enumerate(models):
            z = e[e.model == m].set_index("dataset").reindex(ds)
            ax.bar(np.arange(len(ds)) + (j - (len(models) - 1) / 2) * .18, z.binary_macro_f1, .17, color=MC[m], label=m)
        ax.set_xticks(range(len(ds)), ds)
        _style(ax, "External binary macro-F1 (label-mapped; overlap-excluded; no tuning)", "", "binary macro-F1")
        ax.legend(frameon=False, fontsize=7, ncol=4)
        made.append(_save(fig, "g17_external", e))
    # g18 specialist vs unified
    ab = read_csv(M / "abc_clean_comparison.csv")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    yy = np.arange(len(ab))
    for j, s in enumerate(C.SCRIPTS):
        ax.barh(yy + (j - .5) * .38, ab[f"ml_{s}"], .36, color=SCOL[s], label=s.capitalize())
    ax.scatter(ab.ml_balanced, yy, color="#191919", s=18, zorder=3, label="balanced")
    ax.set_yticks(yy, ab.system, fontsize=8)
    ax.set_xlim(0.6, 0.72)
    ax.invert_yaxis()
    _style(ax, "Validation ML macro-F1: A+B specialists vs unified Model C (x from 0.6; preliminary)", "ML macro-F1", "")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    made.append(_save(fig, "g18_specialist_vs_unified", ab))
    # g19 performance vs latency/size
    res = read_csv(M / "abc_resources.csv")
    cm = read_csv(M / "validation_clean_metrics.csv").set_index("model")
    t = res[res.system.str.startswith("Model C")].copy()
    t["key"] = t.system.str.replace("Model C ", "")
    t["balanced_ml_f1"] = t.key.map(cm["balanced__ml_macro_f1"])
    t["R_bal"] = t.key.map(read_csv(M / "validation_R_bal.csv").set_index("model").R_bal)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, col, xl in ((axs[0], "single_call_median_ms", "CPU single-comment median (ms, log)"), (axs[1], "peak_working_set_mib", "peak working set (MiB, log)")):
        for _, r in t.iterrows():
            ax.scatter(r[col], r.balanced_ml_f1, color=MC[r.key], s=50, zorder=3)
            ax.annotate(r.key, (r[col], r.balanced_ml_f1), xytext=(5, 3), textcoords="offset points", fontsize=8)
        ax.set_xscale("log")
        _style(ax, "Clean balanced ML F1 vs cost", xl, "balanced ML macro-F1")
    made.append(_save(fig, "g19_performance_vs_cost", t))
    # ---------------------------------------------------------------- interactive
    x = rob[rob.model.isin(CANDS) & (rob.n_pairs >= 20)][["model", "script", "condition", "group", "severity", "n_pairs", "ml_f1_a", "ml_f1_b",
                                                          "ml_abs_degradation", "bin_abs_degradation"]]
    fig = go.Figure()
    for m in CANDS:
        for s in C.SCRIPTS:
            z = x[(x.model == m) & (x.script == s)]
            fig.add_trace(go.Scatter(x=z.condition, y=z.ml_abs_degradation, mode="markers", name=f"{m} · {s}",
                                     marker=dict(color=MC[m], symbol="circle" if s == "banglish" else "diamond", size=9,
                                                 line=dict(color="white", width=1)),
                                     customdata=np.stack([z.n_pairs, z.ml_f1_a, z.ml_f1_b, z.bin_abs_degradation], 1),
                                     hovertemplate="%{x}<br>ML F1 drop %{y:.4f}<br>n pairs %{customdata[0]}<br>clean %{customdata[1]:.4f} → "
                                                   "perturbed %{customdata[2]:.4f}<br>binary drop %{customdata[3]:.4f}<extra>%{fullData.name}</extra>"))
    F1._layout(fig, "Robustness explorer: ML macro-F1 degradation by model, script (circle Banglish / diamond Bangla) and condition",
               "condition", "ML macro-F1 degradation")
    made.append(_html(fig, "p1_robustness_explorer", x))
    x = cons[cons.noise.isin(["SYN-S2", "TYP-S2", "SYN-S3", "TYP-S3"])]
    fig = go.Figure()
    for s in sorted(x.system.unique()):
        z = x[x.system == s]
        fig.add_trace(go.Scatter(x=z.noise + " | " + z.condition, y=z.binary_agreement, mode="markers+lines", name=s,
                                 marker=dict(color=MC.get(s, "#555"), size=8), line=dict(color=MC.get(s, "#555"), width=2),
                                 customdata=np.stack([z.jaccard_empty_is_1, z.both_correct, z.both_wrong, z.n_pairs], 1),
                                 hovertemplate="%{x}<br>binary agreement %{y:.4f}<br>category Jaccard %{customdata[0]:.4f}<br>both correct "
                                               "%{customdata[1]:.4f}<br>both wrong %{customdata[2]:.4f}<br>n %{customdata[3]}<extra>%{fullData.name}</extra>"))
    F1._layout(fig, "Cross-script consistency explorer (A orig/orig, B pert/orig, C orig/pert, D pert/pert, E pert+N1)", "noise | condition",
               "binary decision agreement")
    made.append(_html(fig, "p2_consistency_explorer", x))
    r2 = res.copy()
    r2["balanced_ml_f1"] = r2.system.map(dict(zip(ab.system.str.replace("A+B specialist system (analytical reference)", "A+B specialist system"),
                                                    ab.ml_balanced)))
    r2 = r2.dropna(subset=["balanced_ml_f1", "load_increase_mib (additional RSS)"])
    fig = go.Figure()
    for _, r in r2.iterrows():
        k = r.system.replace("Model C ", "")
        fig.add_trace(go.Scatter(x=[r["load_increase_mib (additional RSS)"]], y=[r.balanced_ml_f1], mode="markers+text", text=[r.system],
                                 textposition="top center", name=r.system,
                                 marker=dict(size=14, color=MC.get(k, "#9a9a9a"), line=dict(color="white", width=2)),
                                 hovertemplate=f"{r.system}<br>additional RSS on load %{{x:.0f}} MiB<br>balanced ML F1 %{{y:.4f}}<br>"
                                               f"single call median {r.single_call_median_ms if pd.notna(r.single_call_median_ms) else 'n/a'} ms"
                                               f"<br>licence {r.licence}<extra></extra>"))
    F1._layout(fig, "Unified Model C vs A+B specialists: validation balanced ML F1 vs memory added on load (preliminary)",
               "additional RSS on load (MiB, log)", "balanced ML macro-F1")
    fig.update_xaxes(type="log")
    made.append(_html(fig, "p3_unified_vs_specialist_efficiency", r2))
    return {"figures": made, "n": len(made)}
