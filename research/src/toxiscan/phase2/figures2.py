"""Phase 2 figures (PNG). Underlying numbers are saved as CSV/JSON elsewhere.

Categorical slots in fixed order (validated with the dataviz palette checker: CVD and normal-vision
separation pass; contrast < 3:1 for slots 2-5, so bars carry value labels and every figure has a table).
Each title names the data partition used.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn import metrics as skm  # noqa: E402

from .. import figures as f1  # noqa: E402,F401  (applies the shared rcParams)
from . import calibration as cal  # noqa: E402
from . import p2config as C  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
GREY, TEXT2 = "#9c9c9c", "#666666"
SEQ = "Blues"


def _save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    p = C.FIGURES / name
    fig.savefig(p)
    plt.close(fig)
    return p


def learning_curves(histories: dict, fname="learning_curves.png"):
    n = len(histories)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 6), squeeze=False)
    for k, (name, h) in enumerate(histories.items()):
        ax = axes[0, k]
        ax.plot(h.epoch, h.fit_loss, color=SLOTS[0], lw=2, label="FIT (training)")
        ax.plot(h.epoch, h.dev_sel_loss, color=SLOTS[1], lw=2, label="DEV_SEL")
        ax.set_title(name, fontsize=9); ax.set_xlabel("epoch"); ax.set_ylabel("BCE loss (binary + labels)")
        ax = axes[1, k]
        ax.plot(h.epoch, h.fit_ml_macro_f1_bestglobal, color=SLOTS[0], lw=2, label="FIT (training)")
        ax.plot(h.epoch, h.dev_sel_ml_macro_f1_bestglobal, color=SLOTS[1], lw=2, label="DEV_SEL")
        best = h.dev_sel_ml_macro_f1_bestglobal.idxmax()
        ax.scatter([h.epoch[best]], [h.dev_sel_ml_macro_f1_bestglobal[best]], s=60, color=SLOTS[1], zorder=3,
                   edgecolor="white", linewidth=2)
        ax.set_xlabel("epoch"); ax.set_ylabel("multi-label macro-F1 (best global thr.)"); ax.set_ylim(0, 1)
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle("Training curves - FIT vs DEV_SEL (inner splits of the official training partition)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, fname)


def model_comparison(summary: pd.DataFrame, ci: pd.DataFrame, fname="validation_model_comparison.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, metric, title in ((axes[0], "binary_macro_f1", "Binary macro-F1"), (axes[1], "ml_macro_f1", "Multi-label macro-F1 (9 labels)")):
        models = summary["model"].tolist()
        vals = summary[f"tuned_{metric}"].values
        c = ci[ci.metric == metric].set_index("model")
        lo = vals - c.loc[models, "ci_low"].values
        hi = c.loc[models, "ci_high"].values - vals
        y = np.arange(len(models))
        ax.barh(y, vals, color=[SLOTS[i % 5] for i in range(len(models))], height=0.6,
                xerr=[lo, hi], error_kw={"ecolor": TEXT2, "capsize": 3, "lw": 1})
        for yi, v in zip(y, vals):
            ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=9, color="#191919")
        ax.set_yticks(y, models); ax.invert_yaxis(); ax.set_xlim(0, 1.08); ax.set_title(title)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Frozen finalists on the OFFICIAL VALIDATION partition (tuned thresholds; 95% group-bootstrap CI)",
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, fname)


def binary_confusions(preds: dict, yb, fname="validation_binary_confusion.png"):
    n = len(preds)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.3), squeeze=False)
    for ax, (name, p) in zip(axes[0], preds.items()):
        cm = skm.confusion_matrix(yb, p["db"], labels=[0, 1])
        ax.imshow(cm, cmap=SEQ, vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > cm.max() * 0.6 else "#191919")
        ax.set_xticks([0, 1], ["non-toxic", "toxic"]); ax.set_yticks([0, 1], ["non-toxic", "toxic"])
        ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(name, fontsize=9); ax.grid(False)
    fig.suptitle("Binary confusion matrices - official validation (tuned threshold)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, fname)


def per_label_confusions(Y, D, model, fname):
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.8))
    for k, ax in enumerate(axes.ravel()):
        if k >= len(C.LABELS):
            ax.axis("off"); continue
        cm = skm.confusion_matrix(Y[:, k], D[:, k], labels=[0, 1])
        ax.imshow(cm, cmap=SEQ, vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=10,
                        color="white" if cm[i, j] > cm.max() * 0.6 else "#191919")
        ax.set_xticks([0, 1], ["pred 0", "pred 1"]); ax.set_yticks([0, 1], ["true 0", "true 1"])
        ax.set_title(C.LABELS[k], fontsize=9); ax.grid(False)
    fig.suptitle(f"Per-label confusion matrices - {model} - official validation (tuned thresholds)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, fname)


def per_label_heatmap(per: pd.DataFrame, value="f1", fname="validation_per_label_f1_heatmap.png", title=None):
    piv = per.pivot(index="model", columns="label", values=value)[C.LABELS]
    fig, ax = plt.subplots(figsize=(12, 0.55 * len(piv) + 1.8))
    ax.imshow(piv.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white" if v > 0.6 else "#191919")
    ax.set_xticks(range(len(C.LABELS)), C.LABELS, rotation=30, ha="right"); ax.set_yticks(range(len(piv)), piv.index)
    ax.grid(False)
    ax.set_title(title or "Per-label F1 - official validation (tuned thresholds)")
    return _save(fig, fname)


def precision_recall_bars(per: pd.DataFrame, fname="validation_per_label_precision_recall.png"):
    models = per["model"].unique().tolist()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    x = np.arange(len(C.LABELS))
    w = 0.8 / len(models)
    for ax, metric in zip(axes, ("precision", "recall")):
        for i, m in enumerate(models):
            v = per[per.model == m].set_index("label").loc[C.LABELS, metric].values
            ax.bar(x + i * w - 0.4 + w / 2, v, width=w * 0.92, color=SLOTS[i % 5], label=m)
        ax.set_xticks(x, C.LABELS, rotation=30, ha="right"); ax.set_title(f"Per-label {metric}"); ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Precision and recall per label - official validation (tuned thresholds)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, fname)


def roc_pr(preds: dict, yb, fname="validation_roc_pr.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for i, (name, p) in enumerate(preds.items()):
        fpr, tpr, _ = skm.roc_curve(yb, p["pb"])
        pr, rc, _ = skm.precision_recall_curve(yb, p["pb"])
        axes[0].plot(fpr, tpr, color=SLOTS[i % 5], lw=2, label=f"{name} (AUC {skm.roc_auc_score(yb, p['pb']):.3f})")
        axes[1].plot(rc, pr, color=SLOTS[i % 5], lw=2, label=f"{name} (AP {skm.average_precision_score(yb, p['pb']):.3f})")
    axes[0].plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
    axes[0].set_xlabel("false positive rate"); axes[0].set_ylabel("true positive rate"); axes[0].set_title("ROC - binary toxicity")
    axes[1].set_xlabel("recall"); axes[1].set_ylabel("precision"); axes[1].set_title("Precision-recall - binary toxicity")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8, loc="lower right" if ax is axes[0] else "lower left")
    fig.suptitle("Official validation partition", fontweight="bold")
    fig.tight_layout()
    return _save(fig, fname)


def reliability(preds: dict, yb, Y, fname="validation_reliability.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, kind in zip(axes, ("binary", "multilabel")):
        ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="perfect calibration")
        for i, (name, p) in enumerate(preds.items()):
            if kind == "binary":
                yv, pv = yb, p["pb"]
            else:
                yv, pv = Y.ravel(), p["Pm"].ravel()
            t = pd.DataFrame(cal.reliability_table(yv, pv))
            t = t[t.n >= 10]
            ax.plot(t.mean_pred, t.frac_pos, marker="o", ms=4, lw=2, color=SLOTS[i % 5],
                    label=f"{name} (ECE {cal.ece(yv, pv):.3f})")
        ax.set_xlabel("predicted probability (calibrated)"); ax.set_ylabel("observed frequency")
        ax.set_title("Binary toxicity" if kind == "binary" else "Nine labels pooled (one-vs-rest)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Reliability diagrams - official validation (15 equal-width bins; bins with n < 10 hidden)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, fname)


def grouped_bars(df: pd.DataFrame, group_col, series_col, value_col, title, ylabel, fname, ylim=(0, 1)):
    groups = df[group_col].unique().tolist()
    series = df[series_col].unique().tolist()
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(groups) * len(series) / 2), 4.4))
    x = np.arange(len(groups))
    w = 0.8 / len(series)
    for i, s in enumerate(series):
        v = [df[(df[group_col] == g) & (df[series_col] == s)][value_col].mean() for g in groups]
        bars = ax.bar(x + i * w - 0.4 + w / 2, v, width=w * 0.92, color=SLOTS[i % 5], label=str(s))
        for b, val in zip(bars, v):
            if np.isfinite(val):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.01 * (ylim[1] - ylim[0]), f"{val:.2f}",
                        ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, groups, rotation=15, ha="right"); ax.set_ylim(*ylim); ax.set_ylabel(ylabel)
    ax.set_title(title); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=min(len(series), 4), loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    return _save(fig, fname)


def cardinality_plot(card: pd.DataFrame, model, fname="validation_label_cardinality.png"):
    d = card[(card.subset == "toxic_only") & (card.n_labels != "mean")]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = np.arange(len(d))
    ax.bar(x - 0.2, d.actual, width=0.38, color=SLOTS[0], label="actual")
    ax.bar(x + 0.2, d.predicted, width=0.38, color=SLOTS[1], label="predicted")
    ax.set_xticks(x, d.n_labels); ax.set_xlabel("number of active toxic labels"); ax.set_ylabel("toxic comments")
    ax.legend(frameon=False); ax.grid(axis="x", visible=False)
    ax.set_title(f"Label cardinality on toxic comments - {model} - official validation")
    return _save(fig, fname)


def token_lengths(lengths: pd.DataFrame, fname="tokenizer_length_distribution.png"):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bins = np.arange(0, 200, 4)
    for i, col in enumerate(["xlmr", "muril", "mbert"]):
        ax.hist(lengths[col].clip(upper=196), bins=bins, histtype="step", lw=2, color=SLOTS[i], label=col)
    for L in (64, 128, 192):
        ax.axvline(L, color=GREY, ls="--", lw=1)
        ax.text(L + 1, ax.get_ylim()[1] * 0.9, f"{L}", color=TEXT2, fontsize=8)
    ax.set_xlabel("tokens per comment incl. special tokens (clipped at 196)"); ax.set_ylabel("comments")
    ax.set_title("Token length distribution - official TRAINING partition")
    ax.legend(frameon=False)
    return _save(fig, fname)
