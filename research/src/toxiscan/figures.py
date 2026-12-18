"""Static evaluation figures (PNG). Underlying numbers are always saved separately as CSV/JSON.

Colour roles: categorical slots 1-3 (blue, orange, aqua) in fixed order; a single
blue sequential ramp for heatmaps/confusion matrices; text in neutral inks.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY = "#9c9c9c"
TEXT, TEXT2 = "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
    "axes.titleweight": "bold", "axes.titlesize": 12, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
})


def _save(fig, name: str):
    path = config.FIGURES_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def split_distribution(dist: pd.DataFrame):
    d = dist[dist["label"] != "N (pairs)"].set_index("label")
    labels = d.index.tolist()
    y = np.arange(len(labels))
    h = 0.26
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (part, col) in enumerate([("train", BLUE), ("validation", ORANGE), ("test", AQUA)]):
        ax.barh(y + (i - 1) * h, d[f"{part}_%"], height=h - 0.03, color=col, label=part)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Prevalence within partition (%)")
    ax.set_title("Label prevalence is near-identical across partitions")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return _save(fig, "split_label_prevalence.png")


def shortcut_comparison(res: pd.DataFrame):
    v = res[res["evaluated_on"] == "validation"].copy()
    metrics = [("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro-F1"), ("roc_auc", "ROC-AUC")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    order = v["experiment"].tolist()
    y = np.arange(len(order))
    for ax, (m, title) in zip(axes, metrics):
        vals = v[m].values
        colors = [GREY if e.startswith("A_") or e.startswith("S_") else BLUE for e in order]
        ax.barh(y, vals, color=colors, height=0.6)
        ax.axvline(0.5, color=TEXT2, lw=1, ls="--")
        for yi, val in zip(y, vals):
            ax.text(val + 0.01, yi, f"{val:.3f}", va="center", fontsize=8, color=TEXT)
        ax.set_xlim(0, 1.0)
        ax.set_title(title)
    axes[0].set_yticks(y, order)
    axes[0].invert_yaxis()
    fig.suptitle("Shortcut diagnostics (binary toxicity, validation): grey = reference / provenance check",
                 fontsize=11, color=TEXT2)
    return _save(fig, "shortcut_diagnostics.png")


def coefficient_bars(df: pd.DataFrame, title: str, fname: str, value_col: str = "standardised_coefficient"):
    d = df.sort_values(value_col)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(d) + 1.2))
    colors = [ORANGE if v > 0 else BLUE for v in d[value_col]]
    ax.barh(d["feature"], d[value_col], color=colors, height=0.6)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_xlabel("Coefficient (positive = pushes toward toxic)")
    ax.set_title(title)
    return _save(fig, fname)


def baseline_comparison(binary: pd.DataFrame, ml: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    names = binary["model"].tolist()
    y = np.arange(len(names))
    panels = [(binary.set_index("model")["macro_f1"], "Binary macro-F1"),
              (binary.set_index("model")["roc_auc"], "Binary ROC-AUC"),
              (ml.set_index("model")["macro_f1"], "Multi-label macro-F1 (9 labels)")]
    for ax, (series, title) in zip(axes, panels):
        vals = series.reindex(names).values
        colors = [GREY if n.startswith("B0") else BLUE for n in names]
        ax.barh(y, vals, color=colors, height=0.6)
        for yi, val in zip(y, vals):
            if not np.isnan(val):
                ax.text(val + 0.01, yi, f"{val:.3f}", va="center", fontsize=8)
        ax.set_xlim(0, 1.05)
        ax.set_title(title)
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    fig.suptitle("Baseline comparison on the VALIDATION partition (grey = dummy reference)",
                 fontsize=11, color=TEXT2)
    return _save(fig, "baseline_comparison.png")


def per_label_f1_heatmap(per_label: pd.DataFrame):
    piv = per_label.pivot(index="model", columns="label", values="f1")[config.TOXIC_LABELS]
    fig, ax = plt.subplots(figsize=(12, 0.55 * len(piv) + 1.8))
    im = ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(piv.index)), piv.index)
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 else TEXT)
    fig.colorbar(im, ax=ax, fraction=0.025, label="F1")
    ax.set_title("Per-label F1 on validation")
    return _save(fig, "per_label_f1_heatmap.png")


def per_label_precision_recall(per: pd.DataFrame, model_name: str):
    d = per.set_index("label").loc[config.TOXIC_LABELS]
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(y - 0.2, d["precision"], height=0.38, color=BLUE, label="Precision")
    ax.barh(y + 0.2, d["recall"], height=0.38, color=ORANGE, label="Recall")
    ax.set_yticks(y, [f"{l} (n={s})" for l, s in zip(d.index, d["support"])])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"Per-label precision and recall, validation\n{model_name}")
    return _save(fig, f"per_label_precision_recall_{model_name}.png")


def binary_confusions(items: list[tuple[str, dict]]):
    fig, axes = plt.subplots(1, len(items), figsize=(3.6 * len(items), 3.4))
    axes = np.atleast_1d(axes)
    for ax, (name, m) in zip(axes, items):
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0)
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * 0.6 else TEXT, fontsize=11)
        ax.set_xticks([0, 1], ["Non-toxic", "Toxic"])
        ax.set_yticks([0, 1], ["Non-toxic", "Toxic"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(name, fontsize=9)
    fig.suptitle("Binary confusion matrices (validation)", color=TEXT2)
    return _save(fig, "binary_confusion_matrices.png")


def multilabel_confusions(per: pd.DataFrame, model_name: str):
    d = per.set_index("label").loc[config.TOXIC_LABELS]
    fig, axes = plt.subplots(3, 3, figsize=(10, 9.5))
    for ax, (lab, r) in zip(axes.ravel(), d.iterrows()):
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0)
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * 0.6 else TEXT)
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["true 0", "true 1"])
        ax.set_title(f"{lab}\nF1={r['f1']:.2f}", fontsize=9)
    fig.suptitle(f"Per-label confusion matrices (validation) - {model_name}", color=TEXT2)
    fig.tight_layout()
    return _save(fig, f"multilabel_confusion_{model_name}.png")


def row_order_plot(blocks: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 4))
    x = blocks["row_block"]
    ax.plot(x, blocks["toxic_rate"], color=BLUE, lw=2, marker="o", ms=4, label="Toxic rate")
    ax.plot(x, blocks["english_marker_rate"], color=ORANGE, lw=2, marker="o", ms=4, label="English-marker rate")
    ax.plot(x, blocks["emoji_rate"], color=AQUA, lw=2, marker="o", ms=4, label="Emoji rate")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Original row position (block start, 500 rows per block)")
    ax.set_ylabel("Share of comments in block")
    ax.set_title("Label and style rates vary strongly with original row order (train+validation)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    return _save(fig, "row_order_provenance.png")
