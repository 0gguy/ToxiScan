"""Prompt 2 figures: static PNG (matplotlib) + interactive offline HTML (Plotly, plotly.js written once beside them).
Every figure also writes its plotted data as CSV. Colours follow the entity (fixed model order), never rank."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from . import cfg as C  # noqa: E402

ORDER = ["R9c", "F4c", "F5c", "F1_B2bcal", "B2b_aug"]
COL = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
LABEL = {"R9c": "R9c BanglaBERT (recommended)", "F4c": "F4c BanglaBERT (P1)", "F5c": "F5c XLM-R",
         "F1_B2bcal": "F1 B2b classical", "B2b_aug": "B2b_aug classical"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
F = C.FIGURES


def _style(ax, title, xl, yl):
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xl, color=INK2)
    ax.set_ylabel(yl, color=INK2)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def _layout(fig, title, xt, yt):
    fig.update_layout(title=dict(text=title, x=0.01), template="plotly_white", font=dict(color=INK, size=13),
                      xaxis_title=xt, yaxis_title=yt, legend=dict(orientation="h", y=-0.2), hovermode="closest",
                      margin=dict(l=60, r=20, t=60, b=80))
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    return fig


def _html(fig, name):
    fig.write_html(F / f"{name}.html", include_plotlyjs="directory", full_html=True)


def f01_curves():
    runs = {"R9 P2/E0 s42 (candidate)": ("mb2_banglabert_P2E0_pw-none_s42_ep16", "#257de0", "-"),
            "R10 PO/E0 s42": ("mb2_banglabert_POE0_pw-none_s42_ep16", "#6a4ce2", "-"),
            "R11a P2/E0 s17 (stability)": ("mb2_banglabert_P2E0_pw-none_s17_ep16", "#257de0", "--")}
    rows = []
    for lab, (r, _, _) in runs.items():
        h = pd.read_csv(C.METRICS / f"history__{r}.csv")
        rows += [{"run": lab, "epoch": e, "dev_sel_ml_macro_f1_bestglobal": v, "dev_sel_loss": l}
                 for e, v, l in zip(h.epoch, h.dev_sel_ml_macro_f1_bestglobal, h.dev_sel_loss)]
    d = pd.DataFrame(rows)
    d.to_csv(F / "f01_learning_curves.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for lab, (_, c, ls) in runs.items():
        s = d[d.run == lab]
        ax.plot(s.epoch, s.dev_sel_ml_macro_f1_bestglobal, color=c, ls=ls, lw=2, marker="o", ms=4, label=lab)
    ax.axhline(0.7149, color=INK2, lw=1, ls=":")
    ax.text(1.1, 0.7149 - 0.014, "F4 (Prompt 1) 0.715", color=INK2, fontsize=8)
    ax.axhline(0.7249, color="#bbbbbb", lw=1, ls=":")
    ax.text(1.1, 0.7249 + 0.005, "adoption bar F4 + 0.010", color=INK2, fontsize=8)
    _style(ax, "BanglaBERT Prompt 2 runs: DEV_SEL multi-label macro-F1 (best global threshold)", "epoch", "ML macro-F1")
    ax.set_ylim(0.3, 0.76)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(F / "f01_learning_curves.png", dpi=150)
    plt.close(fig)
    pf = go.Figure()
    for lab, (_, c, ls) in runs.items():
        s = d[d.run == lab]
        pf.add_trace(go.Scatter(x=s.epoch, y=s.dev_sel_ml_macro_f1_bestglobal, name=lab, mode="lines+markers",
                                line=dict(color=c, width=2, dash="dash" if ls == "--" else "solid"),
                                hovertemplate="epoch %{x}<br>ML F1 %{y:.4f}<extra>" + lab + "</extra>"))
    pf.add_hline(y=0.7149, line_dash="dot", line_color=INK2, annotation_text="F4 reference 0.715")
    _html(_layout(pf, "BanglaBERT runs - DEV_SEL ML macro-F1 by epoch", "epoch", "ML macro-F1"), "f01_learning_curves")


def f02_severity():
    r = pd.read_csv(C.METRICS / "validation_robustness.csv")
    c = pd.read_csv(C.METRICS / "validation_clean_metrics.csv").set_index("model")
    rows = []
    for m in ORDER:
        for g in ("SYN", "TYP"):
            rows.append({"model": m, "group": g, "severity": "S0 clean", "ml_macro_f1": c.loc[m, "ml_macro_f1"]})
            for s in ("S1", "S2", "S3"):
                x = r[(r.model == m) & (r.condition == f"{g}-{s}")].iloc[0]
                rows.append({"model": m, "group": g, "severity": s, "ml_macro_f1": x.B_ml_macro_f1})
    d = pd.DataFrame(rows)
    d.to_csv(F / "f02_severity_curves.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, g in zip(axs, ("SYN", "TYP")):
        for m in ORDER:
            s = d[(d.model == m) & (d.group == g)]
            ax.plot(range(4), s.ml_macro_f1, color=COL[m], lw=2, marker="o", ms=5, label=LABEL[m])
        ax.set_xticks(range(4), ["clean", "S1", "S2", "S3"])
        _style(ax, f"{g} perturbations (validation)", "severity", "ML macro-F1" if g == "SYN" else "")
    axs[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(F / "f02_severity_curves.png", dpi=150)
    plt.close(fig)
    pf = go.Figure()
    for g, dash in (("SYN", "solid"), ("TYP", "dot")):
        for m in ORDER:
            s = d[(d.model == m) & (d.group == g)]
            pf.add_trace(go.Scatter(x=["clean", "S1", "S2", "S3"], y=s.ml_macro_f1, name=f"{LABEL[m]} - {g}", mode="lines+markers",
                                    line=dict(color=COL[m], dash=dash, width=2), legendgroup=m,
                                    hovertemplate="%{x}: %{y:.4f}<extra>" + f"{m} {g}" + "</extra>"))
    _html(_layout(pf, "Validation ML macro-F1 by perturbation severity (solid SYN, dotted TYP)", "severity", "ML macro-F1"),
          "f02_severity_curves")


def f03_forest():
    p = pd.read_csv(C.METRICS / "validation_primary_comparisons.csv")
    desc = {"P1": "P1 rel. SYN-S2 degradation R9c - B2b", "P2": "P2 rel. SYN-S2 degradation R9c - XLM-R",
            "P3": "P3 R9c N1 recovery SYN-S2", "P4": "P4 B2b N1 recovery SYN-S2",
            "P5": "P5 B2b_aug - B2b on SYN-S2", "P6": "P6 clean ML F1 R9c - F4c"}
    p["label"] = p.id.map(desc)
    p.to_csv(F / "f03_primary_comparisons.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    y = np.arange(len(p))[::-1]
    ax.errorbar(p.estimate, y, xerr=[p.estimate - p.ci_low, p.ci_high - p.estimate], fmt="o", color="#257de0", ms=7, capsize=3, lw=2)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [f"{l}  (Holm p={h:.2f})" for l, h in zip(p.label, p.p_holm)], fontsize=8)
    _style(ax, "Primary comparisons P1-P6 (validation)\n95% group-bootstrap CI, Holm-adjusted p", "difference", "")
    fig.tight_layout()
    fig.savefig(F / "f03_primary_comparisons.png", dpi=150)
    plt.close(fig)


def f04_heatmap():
    r = pd.read_csv(C.METRICS / "validation_robustness.csv")
    conds = [c for c in r.condition.unique() if not c.startswith("NAT") and c != "U-NFC"]
    r = r[r.model.isin(ORDER) & r.condition.isin(conds)]
    piv = r.pivot_table(index="model", columns="condition", values="ml_absolute_degradation").reindex(ORDER)
    piv.to_csv(F / "f04_degradation_heatmap.csv")
    v = float(np.nanmax(np.abs(piv.values)))
    pf = go.Figure(go.Heatmap(z=piv.values, x=list(piv.columns), y=[LABEL[m] for m in piv.index], zmin=-v, zmax=v,
                              colorscale=[[0, "#257de0"], [0.5, "#efefef"], [1, "#ec4647"]],
                              colorbar=dict(title="ML F1 drop"),
                              hovertemplate="%{y}<br>%{x}<br>degradation %{z:.4f}<extra></extra>"))
    _html(_layout(pf, "Validation multi-label degradation (clean - perturbed), matched cohorts", "condition", ""), "f04_degradation_heatmap")
    fig, ax = plt.subplots(figsize=(12, 3.6))
    im = ax.imshow(piv.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#257de0", "#efefef", "#ec4647"]),
                   vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(piv.index)), [LABEL[m] for m in piv.index], fontsize=8)
    ax.set_title("Validation ML degradation by condition (red = worse)", loc="left", fontsize=11, color=INK)
    fig.colorbar(im, ax=ax, fraction=0.02)
    fig.tight_layout()
    fig.savefig(F / "f04_degradation_heatmap.png", dpi=150)
    plt.close(fig)


def f05_external():
    b = pd.read_csv(C.METRICS / "external_boc_binary.csv")
    c = pd.read_csv(C.METRICS / "external_boc_category_recall.csv")
    b.to_csv(F / "f05_external_boc_binary.csv", index=False)
    c.to_csv(F / "f05_external_boc_category_recall.csv", index=False)
    ms = [m for m in ORDER if m in set(b.model)]
    pf = go.Figure()
    for m in ms:
        s = c[c.model == m]
        pf.add_trace(go.Bar(x=s.toxiscan_label, y=s.category_recall, name=LABEL[m], marker_color=COL[m],
                            hovertemplate="%{x}<br>recall %{y:.3f}<extra>" + m + "</extra>"))
    _html(_layout(pf, "External BOC (native Bangla): exploratory category recall", "mapped ToxiScan label", "recall"), "f05_external_category_recall")
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    bb = b.set_index("model").loc[ms]
    axs[0].bar(range(len(ms)), bb.binary_macro_f1, color=[COL[m] for m in ms], width=0.6)
    axs[0].errorbar(range(len(ms)), bb.binary_macro_f1, yerr=[bb.binary_macro_f1 - bb.ci_low, bb.ci_high - bb.binary_macro_f1],
                    fmt="none", ecolor=INK, capsize=3)
    for i, v in enumerate(bb.binary_macro_f1):
        axs[0].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8, color=INK)
    axs[0].set_xticks(range(len(ms)), ms)
    axs[0].set_ylim(0.6, 0.9)
    _style(axs[0], f"BOC binary macro-F1 (n={int(b.n.iloc[0]):,})", "", "macro-F1")
    w = 0.8 / len(ms)
    labs = list(c.toxiscan_label.unique())
    for k, m in enumerate(ms):
        s = c[c.model == m].set_index("toxiscan_label").loc[labs]
        axs[1].bar(np.arange(len(labs)) + k * w, s.category_recall, width=w * 0.92, color=COL[m], label=m)
    axs[1].set_xticks(np.arange(len(labs)) + 0.4 - w / 2, labs, fontsize=8)
    _style(axs[1], "Category recall (exploratory)", "", "recall")
    axs[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "f05_external_boc.png", dpi=150)
    plt.close(fig)


def f06_precision():
    rows = []
    for b in ("R9c", "F4c", "F5c"):
        j = json.loads((C.METRICS / f"precision_comparison_{b}.json").read_text(encoding="utf-8"))
        for k in ("cuda_fp32_vs_cpu_fp32", "cuda_bf16_vs_cpu_fp32"):
            rows.append({"bundle": b, "comparison": k, **j[k]})
    d = pd.DataFrame(rows)
    d.to_csv(F / "f06_precision.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(3)
    for k, (cmp_, c) in enumerate((("cuda_fp32_vs_cpu_fp32", "#257de0"), ("cuda_bf16_vs_cpu_fp32", "#f47230"))):
        s = d[d.comparison == cmp_]
        ax.bar(x + k * 0.38, s.max_abs_dp, width=0.36, color=c, label=cmp_.replace("_vs_cpu_fp32", "").replace("cuda_", "GPU "))
        for i, (v, n) in enumerate(zip(s.max_abs_dp, s.label_decision_changes)):
            ax.text(i + k * 0.38, v * 1.3, f"{n} label chg", ha="center", fontsize=7, color=INK)
    ax.set_yscale("log")
    ax.axhline(1e-4, color=INK2, ls=":", lw=1)
    ax.set_xticks(x + 0.19, ["R9c", "F4c", "F5c"])
    _style(ax, "Max |dp| vs CPU fp32 (DEV_SEL+DEV_CAL, 1,439 texts)", "", "max |dp| (log)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "f06_precision.png", dpi=150)
    plt.close(fig)


def f07_ab():
    d = pd.read_csv(C.DIAGNOSTICS / "model_a_vs_b_preliminary.csv")
    d.to_csv(F / "f07_model_a_vs_b.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    cols = ["#9c9c9c" if f.startswith("A") else COL.get(m, "#257de0") for f, m in zip(d.model_family, d.model)]
    names = [("A:" if f.startswith("A") else "B:") + m for f, m in zip(d.model_family, d.model)]
    axs[0].barh(names, d.ml_macro_f1, color=cols)
    _style(axs[0], "Clean validation ML macro-F1", "ML macro-F1", "")
    axs[0].set_xlim(0.5, 0.75)
    axs[1].barh(names, d.syn_s2_relative_degradation_ml, color=cols)
    _style(axs[1], "SYN-S2 relative ML degradation\n(generators differ by script)", "relative degradation", "")
    for ax in axs:
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(F / "f07_model_a_vs_b.png", dpi=150)
    plt.close(fig)


def f08_block():
    d = pd.read_csv(C.DIAGNOSTICS / "block_vs_random_B2b_aug.csv")
    d.to_csv(F / "f08_block_vs_random.csv", index=False)
    piv = d.pivot_table(index="region", columns="scheme", values="ml_macro_f1")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(piv))
    ax.bar(x - 0.19, piv["group_random_cv"], 0.36, color="#257de0", label="group-random CV")
    ax.bar(x + 0.19, piv["block_heldout"], 0.36, color="#f47230", label="block held-out")
    ax.set_xticks(x, piv.index, fontsize=8, rotation=15)
    _style(ax, "B2b_aug: block-held-out vs group-random (training partition)", "", "ML macro-F1")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "f08_block_vs_random.png", dpi=150)
    plt.close(fig)


def stage_figures():
    F.mkdir(parents=True, exist_ok=True)
    for f in (f01_curves, f02_severity, f03_forest, f04_heatmap, f05_external, f06_precision, f07_ab, f08_block):
        f()
    return sorted(p.name for p in F.iterdir())
