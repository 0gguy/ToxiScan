"""Phase 3 figures (spec section 26): static PNG + interactive Plotly HTML, built ONLY from saved
artifacts (no model is run, nothing is re-scored). The numbers behind every figure are written to
artifacts/phase3/figures/data/<figure>.csv.

    .venv\\Scripts\\python.exe scripts\\p3_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxiscan.phase3 import analysis as A, io, p3config as C  # noqa: E402

FIG, DATA = C.FIGURES, C.FIGURES / "data"
# fixed entity -> colour (validated 6-slot categorical order; colour never follows rank)
COL = {"B3o": "#257de0", "B4cal": "#f47230", "B3n": "#00b894", "B3aug": "#f2a600", "XLMR": "#ee7fac",
       "ENS": "#008a17", "B2a": "#9c9c9c", "B3_matched": "#bdbdbd"}
MAIN = ["B3o", "B4cal", "B3n", "B3aug", "XLMR", "ENS"]
SEQ = "Blues"
TEXT, TEXT2 = "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "axes.edgecolor": "#cccccc",
    "axes.labelcolor": TEXT, "axes.titlecolor": TEXT, "axes.titleweight": "bold", "axes.titlesize": 12,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": "#eeeeee",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "lines.linewidth": 2})
MADE: list[str] = []


def save(fig, name, data: pd.DataFrame):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    data.to_csv(DATA / f"{name}.csv", index=False, encoding="utf-8-sig")
    MADE.append(name)


def rd(p):
    return pd.read_csv(p, encoding="utf-8-sig", keep_default_na=False)


def bars_with_ci(ax, df, x_col, models, val, lo, hi, fmt="{:.3f}"):
    xs = list(dict.fromkeys(df[x_col]))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        d = df[df.model == m].set_index(x_col).reindex(xs)
        x = np.arange(len(xs)) + (i - (len(models) - 1) / 2) * w
        ax.bar(x, d[val], width=w - 0.02, color=COL[m], label=m)
        ax.errorbar(x, d[val], yerr=[d[val] - d[lo], d[hi] - d[val]], fmt="none", ecolor="#444444",
                    elinewidth=1, capsize=2)
    ax.set_xticks(range(len(xs)), xs)
    ax.axhline(0, color="#999999", lw=1)


# ======================================================================================================
def f_coverage():
    c = rd(C.PERTURBATIONS / "validation_perturbation_coverage.csv").sort_values("share_modified")
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#257de0" if x.startswith(("NAT", "SYN", "TYP")) else "#84b9f3" for x in c.condition]
    ax.barh(c.condition, c.share_modified, color=colors)
    for y, v in enumerate(c.share_modified):
        ax.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=8, color=TEXT2)
    ax.set_xlim(0, 1.12); ax.set_xlabel("Share of validation comments actually modified")
    ax.set_title("Perturbation coverage: abbreviation and NAT reach fewer comments")
    save(fig, "f01_perturbation_coverage_validation", c)


def f_dictionary():
    r = rd(C.DICTIONARIES / "dict_full_train_records.csv")
    c = r.reason.value_counts().rename_axis("reason").reset_index(name="n").sort_values("n")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(c.reason, c.n, color=["#00b894" if x == "accepted" else "#9c9c9c" for x in c.reason])
    for y, v in enumerate(c.n):
        ax.text(v, y, f" {v}", va="center", fontsize=8, color=TEXT2)
    ax.set_xlabel("Candidate spelling variants (training partition only)")
    ax.set_title("Dictionary: most candidates are rejected by conservative rules")
    save(fig, "f02_dictionary_decisions", c)


def f_degradation(split, rob, name):
    d = rob[(rob.task == "multilabel") & rob.condition.isin(["NAT-S2", "SYN-S2", "TYP-S2"]) & rob.model.isin(MAIN)]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars_with_ci(ax, d, "condition", [m for m in MAIN if m in set(d.model)], "degradation",
                 "degradation_ci_low", "degradation_ci_high")
    ax.set_ylabel("Multi-label macro-F1 lost (A − B)")
    ax.set_title(f"{split}: F1 lost to spelling noise at severity S2 (95% paired bootstrap CI)")
    ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    save(fig, name, d[["model", "condition", "n_cohort", "F1_A", "F1_B", "degradation", "degradation_ci_low",
                       "degradation_ci_high", "relative_degradation"]])


def f_severity(rob, task="multilabel", name="f05_severity_curves_test"):
    d = rob[(rob.task == task) & rob.condition.str.match(r"^(NAT|SYN|TYP)-S\d$") & rob.model.isin(MAIN)].copy()
    d["group"], d["sev"] = d.condition.str[:3], d.condition.str[-1].astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for ax, g in zip(axes, ["NAT", "SYN", "TYP"]):
        ends = []
        for m in MAIN:
            x = d[(d.group == g) & (d.model == m)].sort_values("sev")
            if len(x):
                ax.plot(x.sev, x.degradation, marker="o", ms=6, color=COL[m], label=m)
                ends.append([float(x.degradation.iloc[-1]), m])
        ends.sort()
        gap = 0.0032  # spread end labels so they never overlap (value stays at the marker)
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        for yv, m in ends:
            ax.text(3.08, yv, m, fontsize=7, color=TEXT2, va="center")
        ax.set_title(g); ax.set_xticks([1, 2, 3], ["S1", "S2", "S3"]); ax.axhline(0, color="#999", lw=1)
    kind = "Multi-label" if task == "multilabel" else "Binary"
    axes[0].set_ylabel(f"{kind} macro-F1 lost (A − B)")
    axes[1].legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"Test: {kind.lower()} F1 lost by severity S1–S3 (cohort n in data CSV)", fontweight="bold")
    save(fig, name, d[["model", "condition", "group", "sev", "n_cohort", "F1_A", "F1_B", "degradation",
                       "degradation_ci_low", "degradation_ci_high"]])


def heat(ax, M, rows, cols, fmt="{:.3f}", cmap=SEQ, vmin=None, vmax=None, center=None):
    if center is not None:
        lim = np.nanmax(np.abs(M))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    else:
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right"); ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = M[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                        color="white" if (center is None and v > np.nanmax(M) * 0.6) else TEXT)
    return im


def f_family(rob):
    d = rob[(rob.task == "multilabel") & rob.condition.str.startswith("FAM-") & rob.model.isin(MAIN)].copy()
    d["family"] = d.condition.str[4:-3]
    w = d.pivot_table(index="model", columns="family", values="degradation").reindex(MAIN)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = heat(ax, w.values, w.index.tolist(), w.columns.tolist(), center=0)
    fig.colorbar(im, ax=ax, label="ML macro-F1 lost (red = worse)")
    ax.set_title("Test: which spelling families hurt each model (S2)")
    save(fig, "f06_family_heatmap_test", w.reset_index())


def f_category(pc):
    d = pc[(pc.condition == "SYN-S2") & pc.model.isin(MAIN)]
    w = d.pivot_table(index="label", columns="model", values="degradation")[[m for m in MAIN if m in set(d.model)]]
    sup = d.groupby("label").support.first()
    w.index = [f"{l} (n={sup[l]})" for l in w.index]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    im = heat(ax, w.values, w.index.tolist(), w.columns.tolist(), center=0)
    fig.colorbar(im, ax=ax, label="F1 lost under SYN-S2 (red = worse)")
    ax.set_title("Test: per-category F1 lost to synthetic misspelling (SYN-S2)")
    save(fig, "f07_category_degradation_test", w.reset_index(names="label"))


def f_recovery(rob):
    d = rob[(rob.task == "multilabel") & rob.condition.isin(["NAT-S2", "SYN-S2", "TYP-S2"])
            & rob.model.isin(["B3o", "B4cal", "XLMR"])]
    rows = []
    for _, r in d.iterrows():
        for n in ("N1", "N2"):
            rows.append({"model": r.model, "condition": r.condition, "normaliser": n, "recovery": r[f"recovery_{n}"],
                         "lo": r[f"recovery_{n}_ci_low"], "hi": r[f"recovery_{n}_ci_high"],
                         "degradation": r.degradation})
    x = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, m in zip(axes, ["B3o", "B4cal", "XLMR"]):
        y = x[x.model == m]
        conds = ["NAT-S2", "SYN-S2", "TYP-S2"]
        for k, (n, col) in enumerate((("N1", "#84b9f3"), ("N2", COL[m]))):
            z = y[y.normaliser == n].set_index("condition").reindex(conds)
            xs = np.arange(3) + (k - 0.5) * 0.36
            ax.bar(xs, z.recovery, 0.34, color=col, label=n)
            ax.errorbar(xs, z.recovery, yerr=[z.recovery - z.lo, z.hi - z.recovery], fmt="none", ecolor="#444", capsize=2)
        dg = y[y.normaliser == "N1"].set_index("condition").reindex(conds).degradation
        ax.scatter(np.arange(3), dg, marker="_", s=600, color=TEXT, label="damage to undo", zorder=3)
        ax.set_xticks(range(3), conds); ax.set_title(m); ax.axhline(0, color="#999", lw=1)
        ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    axes[0].set_ylim(top=max(0.045, float(x.hi.max()) + 0.012))
    axes[0].set_ylabel("ML macro-F1 recovered (D − B)")
    fig.suptitle("Test: F1 recovered by normalisers N1 and N2 vs damage caused by S2 noise (95% CI)", fontweight="bold")
    save(fig, "f08_normalisation_recovery_test", x)


def f_cost_recovery(rob):
    d = rob[(rob.task == "multilabel") & rob.condition.isin(["NAT-S2", "SYN-S2", "TYP-S2"])
            & rob.model.isin(["B3o", "B4cal", "XLMR", "B3aug", "ENS"])]
    d = d[["model", "condition", "clean_cost_N2", "recovery_N2"]].dropna()
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    mk = {"NAT-S2": "o", "SYN-S2": "s", "TYP-S2": "^"}
    for _, r in d.iterrows():
        ax.scatter(r.clean_cost_N2, r.recovery_N2, s=70, color=COL[r.model], marker=mk[r.condition],
                   edgecolor="white", linewidth=1.5)
        ax.annotate(f"{r.model} {r.condition[:3]}", (r.clean_cost_N2, r.recovery_N2), fontsize=7, color=TEXT2,
                    xytext=(4, 3), textcoords="offset points")
    ax.axhline(0, color="#999", lw=1); ax.axvline(0, color="#999", lw=1)
    ax.set_xlabel("Clean-text cost of N2 (A − C, ML F1)"); ax.set_ylabel("Recovery by N2 (D − B, ML F1)")
    ax.set_title("Test: N2 trade-off — what it costs on clean text vs what it recovers")
    save(fig, "f09_clean_cost_vs_recovery_test", d)


def f_calibration(cal):
    d = cal[cal.condition.isin(["SYN-S2", "TYP-S2"]) & cal.model.isin(MAIN)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, cond in zip(axes, ["SYN-S2", "TYP-S2"]):
        z = d[d.condition == cond].set_index("model").reindex(MAIN).dropna(subset=["binary_ece_A"])
        y = np.arange(len(z))
        ax.hlines(y, z.binary_ece_A, z.binary_ece_B, color="#cccccc", lw=3)
        ax.scatter(z.binary_ece_A, y, color=[COL[m] for m in z.index], s=60, label="A original", zorder=3)
        ax.scatter(z.binary_ece_B, y, facecolor="white", edgecolor=[COL[m] for m in z.index], s=60, lw=2,
                   label="B perturbed", zorder=3)
        ax.set_yticks(y, z.index); ax.set_title(cond); ax.set_xlabel("Binary ECE (15 bins)")
        ax.axvline(0.03, color="#999", ls="--", lw=1)
        ax.text(0.0305, len(z) - 0.6, "ECE 0.03 constraint", fontsize=7, color=TEXT2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Test: calibration before (filled) and after (hollow) spelling noise", fontweight="bold")
    save(fig, "f10_calibration_shift_test", d)


def f_reliability(test, bench):
    P = A.load(C.TEST / "predictions", "B4cal", test, bench)
    rows = []
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--")
    for cond, col, ls in (("CLEAN", "#f47230", "-"), ("SYN-S2", "#257de0", "-"), ("TYP-S2", "#6a4ce2", "-")):
        if cond == "CLEAN":
            p, y = P["orig__pb"], test[C.BINARY].values
        else:
            r, ii = A.cohort(test, bench, cond)
            p, y = P["pert__pb"][r], test[C.BINARY].values[ii]
        bins = np.linspace(0, 1, 11)
        k = np.clip(np.digitize(p, bins) - 1, 0, 9)
        for b in range(10):
            if (k == b).sum() >= 10:
                rows.append({"condition": cond, "bin": b, "mean_pred": p[k == b].mean(), "frac_pos": y[k == b].mean(),
                             "n": int((k == b).sum())})
        z = pd.DataFrame([r for r in rows if r["condition"] == cond])
        ax.plot(z.mean_pred, z.frac_pos, marker="o", ms=7, color=col, ls=ls, label=cond,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xlabel("Predicted probability (toxic)"); ax.set_ylabel("Observed share toxic")
    ax.set_title("Test: B4cal reliability, clean vs misspelt"); ax.legend(frameon=False)
    save(fig, "f11_reliability_B4cal_test", pd.DataFrame(rows))


def f_flips(rob):
    d = rob[(rob.task == "binary") & rob.condition.str.match(r"^(NAT|SYN|TYP)-S\d$") & rob.model.isin(["B4cal", "XLMR", "B3n"])]
    d = d[["model", "condition", "n_cohort", "flip_toxic_to_nontoxic", "flip_nontoxic_to_toxic"]].copy()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, m in zip(axes, ["B4cal", "B3n", "XLMR"]):
        z = d[d.model == m]
        x = np.arange(len(z))
        ax.bar(x - 0.2, z.flip_toxic_to_nontoxic / z.n_cohort * 100, 0.38, color=COL[m], label="toxic → non-toxic")
        ax.bar(x + 0.2, z.flip_nontoxic_to_toxic / z.n_cohort * 100, 0.38, color="#bdbdbd", label="non-toxic → toxic")
        ax.set_xticks(x, z.condition, rotation=45); ax.set_title(m); ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("% of cohort whose binary decision flips")
    fig.suptitle("Test: decision flips caused by spelling noise, by direction", fontweight="bold")
    save(fig, "f12_flip_direction_test", d)


def f_selection():
    s = json.loads((C.CONFIGS / "provisional_model_selection.json").read_text())
    t = pd.DataFrame(s["table"])
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    bc, br = s["best_clean"], s["best_robust"]
    ax.add_patch(plt.Rectangle((bc - 0.01, br - 0.01), 0.012, 0.012, color="#cce3fd", alpha=0.6, lw=0))
    ax.text(bc - 0.0098, br + 0.0005, "practically comparable\n(within 0.01 of best on both)", fontsize=7, color=TEXT2,
            va="top")
    for _, r in t.iterrows():
        ax.scatter(r.clean_ml_macro_f1, r.robust_ml_macro_f1_meanS2, s=90, color=COL[r.model], edgecolor="white", lw=1.5)
        ax.annotate(r.model + (" ★ provisional" if r.model == s["provisional_winner"] else ""),
                    (r.clean_ml_macro_f1, r.robust_ml_macro_f1_meanS2), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Clean validation ML macro-F1"); ax.set_ylabel("Mean ML macro-F1 under S2 noise (NAT/SYN/TYP)")
    ax.set_title("Development selection: simplest comparable candidate wins")
    save(fig, "f13_selection_development", t)


def f_dev_vs_test(dev_long, test_long):
    def summ(L, split):
        c = L[(L.condition == "CLEAN_ALL") & (L.version == "orig")].set_index("model").ml_macro_f1
        r = L[L.condition.isin(["NAT-S2", "SYN-S2", "TYP-S2"]) & (L.version == "B")].groupby("model").ml_macro_f1.mean()
        return pd.DataFrame({"split": split, "clean": c, "robust_meanS2": r}).reset_index(names="model")
    d = pd.concat([summ(dev_long, "validation"), summ(test_long, "test")])
    d = d[d.model.isin(MAIN)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, col in zip(axes, ["clean", "robust_meanS2"]):
        w = d.pivot(index="model", columns="split", values=col).reindex(MAIN)
        y = np.arange(len(w))
        ax.hlines(y, w.validation, w.test, color="#cccccc", lw=3)
        ax.scatter(w.validation, y, color=[COL[m] for m in w.index], s=60, label="validation (development)", zorder=3)
        ax.scatter(w.test, y, facecolor="white", edgecolor=[COL[m] for m in w.index], lw=2, s=60, label="test (once)", zorder=3)
        for yy, v in zip(y, w.test):
            ax.text(v, yy + 0.28, f"{v:.3f}", fontsize=7, color=TEXT2, ha="center")
        ax.set_yticks(y, w.index); ax.set_title("Clean ML macro-F1" if col == "clean" else "Mean S2 ML macro-F1")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Validation (filled) vs the single test evaluation (hollow)", fontweight="bold")
    save(fig, "f14_validation_vs_test", d)


def f_subgroups(sg):
    d = sg[(sg.condition == "SYN-S2") & sg.model.isin(["B4cal", "XLMR", "B3n"]) & (sg.subgroup != "toxic")]
    d = d[~d.subgroup.isin(["non_toxic"])]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, m in zip(axes, ["B4cal", "B3n", "XLMR"]):
        z = d[d.model == m].reset_index(drop=True)
        y = np.arange(len(z))
        ax.hlines(y, z.binary_fpr_A, z.binary_fpr_B, color="#cccccc", lw=3)
        ax.scatter(z.binary_fpr_A, y, color=COL[m], s=45, zorder=3, label="original")
        ax.scatter(z.binary_fpr_B, y, facecolor="white", edgecolor=COL[m], lw=2, s=45, zorder=3, label="SYN-S2")
        ax.set_yticks(y, [s + (" *" if u else "") for s, u in zip(z.subgroup, z.unstable_lt30_positives)])
        ax.set_title(m); ax.set_xlabel("False-positive rate")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Test: false-positive rate by subgroup before/after misspelling (* = fewer than 30 in a class)",
                 fontweight="bold")
    save(fig, "f15_subgroup_fpr_test", d)


def f_counterfactual():
    c = rd(C.DIAGNOSTICS / "counterfactual_summary.csv")
    c = c[c.family == "ALL"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(c))
    ax.bar(x - 0.2, c.flip_rate.astype(float), 0.38, color="#257de0", label="decision flip rate")
    ax.bar(x + 0.2, c.benign_false_positive_rate.astype(float), 0.38, color="#f47230", label="benign false-positive rate")
    for xx, a, b in zip(x, c.flip_rate.astype(float), c.benign_false_positive_rate.astype(float)):
        ax.text(xx - 0.2, a, f"{a:.2f}", ha="center", va="bottom", fontsize=7); ax.text(xx + 0.2, b, f"{b:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, c.model, rotation=20); ax.legend(frameon=False)
    ax.set_title("Development: hand-written counterfactual pairs (identity / negation / emoji swaps)")
    save(fig, "f16_counterfactual_development", c)


def f_block():
    b = rd(C.DIAGNOSTICS / "p1_block_vs_random_B3n.csv")
    b = b[b.region == "ALL (pooled)"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, met in zip(axes, ["binary_macro_f1", "ml_macro_f1"]):
        w = b.pivot(index="scheme", columns="model", values=met).astype(float)
        x = np.arange(len(w))
        for i, (m, col) in enumerate((("B3_recipe_raw", "#257de0"), ("B3n_N2_fold_dictionaries", "#00b894"))):
            ax.bar(x + (i - 0.5) * 0.38, w[m], 0.36, color=col, label=m)
            for xx, v in zip(x, w[m]):
                ax.text(xx + (i - 0.5) * 0.38, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, w.index); ax.set_title(met)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Training OOF: block-held-out shift is NOT fixed by normalisation", fontweight="bold")
    save(fig, "f17_block_vs_random_B3n", b)


def f_alpha():
    cfg = json.loads((C.MODELS / "ensemble_B3m_xlmr" / "ensemble_config.json").read_text())
    d = pd.DataFrame([{"alpha": float(a), **v} for a, v in cfg["crossfit_scores"].items()]).sort_values("alpha")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(d.alpha, d.binary_macro_f1, marker="o", color="#257de0", label="binary macro-F1")
    ax.plot(d.alpha, d.ml_macro_f1, marker="s", color="#f47230", label="multi-label macro-F1")
    for k, col in (("alpha_binary", "#257de0"), ("alpha_multilabel", "#f47230")):
        ax.axvline(cfg[k], color=col, ls=":", lw=1.5)
    ax.set_xlabel("α (weight on classical B3_matched; 1 − α on XLM-R)"); ax.set_ylabel("4-part cross-fit on DEV_CAL")
    ax.set_title("Ensemble weight chosen on DEV_CAL (ties → more classical)"); ax.legend(frameon=False)
    save(fig, "f18_ensemble_alpha_devcal", d)


def f_external():
    p = C.EXTERNAL / "results" / "external_binary_results.csv"
    e = rd(p)
    for c in ("binary_macro_f1", "binary_macro_f1_ci_low", "binary_macro_f1_ci_high", "binary_fpr"):
        e[c] = e[c].astype(float)
    e["label"] = e.model + np.where(e.version == "N2", "+N2", "")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (src, g) in zip(axes, e.groupby("source")):
        g = g.reset_index(drop=True)
        x = np.arange(len(g))
        ax.bar(x, g.binary_macro_f1, color=[COL[m] for m in g.model], alpha=[1 if v == "raw" else 0.55 for v in g.version][0])
        for xx, r in zip(x, g.itertuples()):
            ax.bar(xx, r.binary_macro_f1, color=COL[r.model], alpha=1 if r.version == "raw" else 0.5,
                   hatch="" if r.version == "raw" else "//", edgecolor="white")
            ax.text(xx, r.binary_macro_f1_ci_high + 0.005, f"{r.binary_macro_f1:.2f}", ha="center", fontsize=7)
        ax.errorbar(x, g.binary_macro_f1, yerr=[g.binary_macro_f1 - g.binary_macro_f1_ci_low,
                                                g.binary_macro_f1_ci_high - g.binary_macro_f1], fmt="none", ecolor="#444", capsize=2)
        ax.set_xticks(x, g.label, rotation=35, ha="right"); ax.set_title(f"{src} (n={g.n.iloc[0]})")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Binary macro-F1 (exploratory; labels only partly compatible)")
    fig.suptitle("External Banglish datasets: large drop from in-distribution performance", fontweight="bold")
    save(fig, "f19_external_binary", e)


def f_efficiency():
    r = rd(C.AUDIT / "phase2_bundles_cpu_resources.csv")
    ex = C.EXPORT / "verification" / "resources.csv"
    if ex.exists():
        r = pd.concat([r, rd(ex)[lambda x: x.kind == "p3"]])
    for c in ("single_ms_median", "load_increase_mib"):
        r[c] = r[c].astype(float)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(r.load_increase_mib, r.single_ms_median, s=80, color="#257de0", edgecolor="white", lw=1.5)
    for _, z in r.iterrows():
        ax.annotate(z.bundle, (z.load_increase_mib, z.single_ms_median), xytext=(5, 3), textcoords="offset points", fontsize=7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Memory added on load (MiB, log)"); ax.set_ylabel("Median single-comment CPU latency (ms, log)")
    ax.set_title("Efficiency: XLM-R adds ~140× more memory on load and is ~9× slower per comment")
    save(fig, "f20_efficiency", r)


# ---- spec s25 items 8, 9, 15, 18 -------------------------------------------------------------------
def f_category_recovery(pc):
    from matplotlib.colors import TwoSlopeNorm
    conds = ["NAT-S2", "SYN-S2", "TYP-S2"]
    models = ["B3o", "B4cal", "XLMR"]
    d = pc[pc.model.isin(models) & pc.condition.isin(conds)].copy()
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    lim = float(np.nanmax(np.abs(d.recovery_N2.astype(float)))) or 0.01
    for ax, m in zip(axes, models):
        z = d[d.model == m].pivot(index="label", columns="condition", values="recovery_N2").reindex(index=C.LABELS,
                                                                                                    columns=conds)
        im = ax.imshow(z.values.astype(float), cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                ax.text(j, i, f"{z.values[i, j]:+.3f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(z.values[i, j]) > 0.6 * lim else TEXT)
        ax.set_xticks(range(3), conds); ax.set_yticks(range(len(C.LABELS)), C.LABELS); ax.set_title(m)
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="per-label F1 recovered by N2 (D − B)")
    fig.suptitle("Test: per-category recovery from N2 normalisation (blue = helped, red = hurt; unstable flags in CSV)",
                 fontweight="bold")
    save(fig, "f22_category_recovery_N2_test", d)


def f_dp_distribution(test, bench):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, cond in zip(axes, ["SYN-S2", "TYP-S2"]):
        for m in ["B4cal", "B3n", "B3aug", "XLMR"]:
            P = A.load(C.TEST / "predictions", m, test, bench)
            r, ii = A.cohort(test, bench, cond)
            dp = np.abs(P["pert__pb"][r] - P["orig__pb"][ii])
            xs = np.sort(dp)
            ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=COL[m], label=f"{m} (median {np.median(dp):.3f})")
            rows += [{"model": m, "condition": cond, "q": q, "abs_dp": float(np.quantile(dp, q)), "n": len(dp)}
                     for q in (0.5, 0.75, 0.9, 0.95, 0.99)]
        ax.set_xscale("symlog", linthresh=0.01); ax.set_xlim(0, 1)
        ax.set_title(f"{cond} (n = {len(dp)})"); ax.set_xlabel("|P(toxic | perturbed) − P(toxic | original)|")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel("Share of comments with change ≤ x")
    fig.suptitle("Test: distribution of binary probability change caused by spelling noise", fontweight="bold")
    save(fig, "f23_probability_change_test", pd.DataFrame(rows))


def f_size_vs_performance():
    def mib(d):
        return sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file()) / 2**20
    size = {m: mib(A.BUNDLES[m]) for m in ["B3o", "B4cal", "B3n", "B3aug", "XLMR"]}
    size["ENS"] = mib(A.BUNDLES["B3_matched"]) + size["XLMR"] + mib(A.BUNDLES["ENS"])
    t = rd(C.TEST / "test_metrics_long.csv")
    t = t[(t.condition == "CLEAN_ALL") & (t.version == "orig") & t.model.isin(MAIN)]
    t = t.assign(ml=t.ml_macro_f1.astype(float), size_mib=t.model.map(size))
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for _, r in t.iterrows():
        ax.scatter(r.size_mib, r.ml, s=90, color=COL[r.model], edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(r.model, (r.size_mib, r.ml), xytext=(6, 4), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xscale("log"); ax.set_xlabel("Bundle size on disk (MiB, log)"); ax.set_ylabel("Test clean multi-label macro-F1")
    ax.set_title("Test: model size vs clean multi-label performance (n = 1,534)")
    save(fig, "f24_size_vs_performance", t[["model", "size_mib", "ml", "binary_macro_f1"]])


def f_failures():
    """Representative failures, drawn from the VALIDATION (development) set so no test text is inspected."""
    from toxiscan.phase2 import data as d2
    val = d2.load_dev()[1].reset_index(drop=True)
    bench = rd(C.PERTURBATIONS / "validation_perturbations.csv")
    P = A.load(C.PREDICTIONS / "dev_validation", "B4cal", val, bench)
    tb = P["thr"][0]
    rows = []
    for cond in ("SYN-S2", "TYP-S2", "NAT-S2"):
        r, ii = A.cohort(val, bench, cond)
        po, pp = P["orig__pb"][ii], P["pert__pb"][r]
        y = val[C.BINARY].values[ii]
        for k in range(len(r)):
            fo, fp_ = int(po[k] >= tb), int(pp[k] >= tb)
            if fo != fp_ and fo == y[k]:
                rows.append({"condition": cond, "true": int(y[k]), "p_orig": po[k], "p_pert": pp[k],
                             "dp": pp[k] - po[k], "edits": bench.loc[r[k], "edits"],
                             "original": bench.loc[r[k], "original"], "perturbed": bench.loc[r[k], "perturbed"]})
    f = pd.DataFrame(rows)
    f["abs_dp"] = f.dp.abs()
    pick = pd.concat([f[f.true == 1].nlargest(5, "abs_dp"), f[f.true == 0].nlargest(3, "abs_dp")])
    cut = lambda t: (t[:58] + "…") if len(t) > 59 else t  # noqa: E731
    cells = [[r.condition, "toxic→missed" if r.true == 1 else "clean→false alarm", f"{r.p_orig:.2f}→{r.p_pert:.2f}",
              cut(str(r.original)), cut(str(r.perturbed))] for r in pick.itertuples()]
    fig, ax = plt.subplots(figsize=(15, 0.42 * len(cells) + 1.2))
    ax.axis("off")
    tab = ax.table(cellText=cells, colLabels=["noise", "failure", "P(toxic)", "original", "perturbed"],
                   colWidths=[0.06, 0.11, 0.07, 0.38, 0.38], loc="center", cellLoc="left")
    tab.auto_set_font_size(False); tab.set_fontsize(8); tab.scale(1, 1.45)
    for (i, j), c in tab.get_celld().items():
        c.set_edgecolor("#dddddd")
        if i == 0:
            c.set_text_props(weight="bold"); c.set_facecolor("#f3f3f3")
    ax.set_title(f"Validation (development): correct B4cal decisions flipped by noise "
                 f"(largest |ΔP| of {len(f)} such flips)", fontsize=11)
    save(fig, "f25_representative_failures_validation", pick.drop(columns="abs_dp"))


# ---------------------------------------------------------------------------------------------- Plotly
def interactive(rob_test, pc_test):
    import plotly.express as px
    d = rob_test[(rob_test.task == "multilabel") & rob_test.model.isin(MAIN)].copy()
    d["err_plus"] = d.degradation_ci_high - d.degradation
    d["err_minus"] = d.degradation - d.degradation_ci_low
    fig = px.bar(d, x="condition", y="degradation", color="model", barmode="group", error_y="err_plus",
                 error_y_minus="err_minus", color_discrete_map=COL, category_orders={"model": MAIN},
                 hover_data=["n_cohort", "F1_A", "F1_B", "relative_degradation"],
                 title="Test: multi-label macro-F1 lost per perturbation condition (hover for details)")
    fig.update_layout(template="simple_white", legend_title_text="")
    fig.write_html(FIG / "i1_test_robustness_explorer.html", include_plotlyjs=True)
    p = pc_test[pc_test.model.isin(MAIN)]
    fig2 = px.density_heatmap(p, x="model", y="label", z="degradation", facet_col="condition", histfunc="avg",
                              color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
                              title="Test: per-category F1 lost (red = worse); hover shows values")
    fig2.write_html(FIG / "i2_test_category_robustness.html", include_plotlyjs=True)
    s = json.loads((C.CONFIGS / "provisional_model_selection.json").read_text())
    t = pd.DataFrame(s["table"])
    fig3 = px.scatter(t, x="clean_ml_macro_f1", y="robust_ml_macro_f1_meanS2", color="model", text="model",
                      color_discrete_map=COL, hover_data=["clean_binary_macro_f1", "clean_binary_ece", "cpu_single_ms_median"],
                      title="Development selection table (hover for constraints)")
    fig3.update_traces(textposition="top center", marker_size=12)
    fig3.write_html(FIG / "i3_selection_development.html", include_plotlyjs=True)
    MADE.extend(["i1_test_robustness_explorer", "i2_test_category_robustness", "i3_selection_development"])


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    dev_rob = pd.concat([rd(C.METRICS / f"dev_validation_robustness__{k}.csv") for k in ("frozen", "new")])
    dev_long = pd.concat([rd(C.METRICS / f"dev_validation_metrics_long__{k}.csv") for k in ("frozen", "new")])
    def num(df):
        for c in df.columns:
            if not pd.api.types.is_numeric_dtype(df[c]):
                conv = pd.to_numeric(df[c], errors="coerce")
                bad = df[c][conv.isna() & df[c].notna()].astype(str).str.strip().str.lower()
                if conv.notna().any() and bad.isin(["", "n/a", "na", "nan", "none"]).all():
                    df[c] = conv  # "n/a" (undefined recovery fraction) -> NaN, never clipped
        return df
    dev_rob, dev_long = num(dev_rob), num(dev_long)
    test_rob, test_long = num(rd(C.TEST / "test_robustness.csv")), num(rd(C.TEST / "test_metrics_long.csv"))
    pc, cal = num(rd(C.TEST / "test_per_category_robustness.csv")), num(rd(C.TEST / "test_calibration_before_after.csv"))
    sg = num(rd(C.TEST / "test_subgroup_robustness.csv"))
    # test frame for reliability: ids/labels read from saved outputs + manifest (no re-scoring)
    from toxiscan import config as cfg1
    test = pd.read_csv(cfg1.DATA_DIR / "paired_dataset_clean.csv", encoding="utf-8-sig",
                             keep_default_na=False, dtype={"text_banglish": str, "text_bangla": str})
    test = test[test.partition == "test"].reset_index(drop=True)
    bench = rd(C.TEST / "test_perturbations.csv")
    f_coverage(); f_dictionary()
    f_degradation("Validation (development)", dev_rob, "f03_degradation_S2_validation")
    f_degradation("Test (single evaluation)", test_rob, "f04_degradation_S2_test")
    f_severity(test_rob); f_family(test_rob); f_category(pc); f_recovery(test_rob); f_cost_recovery(test_rob)
    f_calibration(cal); f_reliability(test, bench); f_flips(test_rob); f_selection(); f_dev_vs_test(dev_long, test_long)
    f_subgroups(sg); f_counterfactual(); f_block(); f_alpha(); f_external(); f_efficiency()
    f_severity(test_rob, task="binary", name="f21_binary_severity_curves_test")
    f_category_recovery(pc); f_dp_distribution(test, bench); f_size_vs_performance(); f_failures()
    interactive(test_rob, pc)
    (FIG / "figure_index.json").write_text(json.dumps(MADE, indent=1), encoding="utf-8")
    print(len([m for m in MADE if m.startswith("f")]), "static,", len([m for m in MADE if m.startswith("i")]), "interactive")


if __name__ == "__main__":
    main()
