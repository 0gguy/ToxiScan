"""Model B figures. Every figure is written with the CSV of the exact values it plots (same stem).

Static: matplotlib PNG (Nirmala UI font for Bangla; shaping visually verified with matplotlib 3.11 -
vowel-sign reordering, conjuncts and ZWJ forms render correctly). Interactive: Plotly HTML (browser shaping).
Functions skip silently (returning None) when their input artifact does not yet exist, so the module can
be called after any stage; ``make_all`` returns the list of produced files.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import mb_config as C

# Reference categorical order (validated palette, fixed order, never cycled) + one sequential blue ramp.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STATUS = {"good": "#0aac23", "critical": "#dc3c3d"}


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Nirmala UI", "DejaVu Sans"], "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "axes.titlesize": 11, "axes.titleweight": "bold", "font.size": 9, "figure.dpi": 110,
                         "savefig.bbox": "tight", "legend.frameon": False})
    return plt


def _seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("mbseq", SEQ)


def _save(fig, stem: str, data: pd.DataFrame, out: list):
    p = C.FIGURES / f"{stem}.png"
    fig.savefig(p)
    data.to_csv(C.FIGURES / f"{stem}.csv", index=False, encoding="utf-8-sig")
    import matplotlib.pyplot as plt
    plt.close(fig)
    out.append(p.name)


def _read(path):
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else None


# ---------------------------------------------------------------------------------------- static
def f01_labels(out):
    df = _read(C.EDA / "label_distribution.csv")
    if df is None:
        return
    plt = _mpl()
    df = df.sort_values("count")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.barh(df.label, df["count"], color=SERIES[0], height=0.6)
    for y, v, r in zip(df.label, df["count"], df.rate_all):
        ax.text(v + 15, y, f"{v:,} ({r:.1%})", va="center", color=INK2, fontsize=8)
    ax.set_xlabel("training comments with label (n = 7,092)")
    ax.set_title("Category prevalence, training partition")
    ax.grid(axis="y", visible=False)
    _save(fig, "01_label_prevalence", df, out)


def f02_cooc(out):
    df = _read(C.EDA / "label_cooccurrence_conditional.csv")
    if df is None:
        return
    plt = _mpl()
    df = df.rename(columns={df.columns[0]: "given"}).set_index("given")
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    im = ax.imshow(df.values, cmap=_seq_cmap(), vmin=0, vmax=1)
    ax.set_xticks(range(len(df.columns)), [c.replace("-based", "") for c in df.columns], rotation=45, ha="right")
    ax.set_yticks(range(len(df.index)), [c.replace("-based", "") for c in df.index])
    for i in range(len(df)):
        for j in range(len(df.columns)):
            v = df.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="#ffffff" if v > 0.55 else INK)
    ax.grid(False)
    ax.set_title("P(column label | row label), training")
    fig.colorbar(im, ax=ax, shrink=0.75)
    _save(fig, "02_label_cooccurrence_conditional", df.reset_index(), out)


def f03_blocks(out):
    df = _read(C.EDA / "row_block_label_structure.csv")
    if df is None:
        return
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.bar(df.block, df.toxic_rate, color=SERIES[0], width=0.75)
    ax.axhline((df.toxic_rate * df.n).sum() / df.n.sum(), color=INK2, lw=1, ls="--")
    ax.set_xlabel("500-row source block (row order of Bangla.xlsx)")
    ax.set_ylabel("toxic rate (train)")
    ax.set_title("Toxic rate by source-row block: strong block structure")
    ax.set_xticks(df.block)
    ax.grid(axis="x", visible=False)
    _save(fig, "03_row_block_toxic_rate", df[["block", "n", "toxic_rate", "first_source_row", "last_source_row"]], out)


def f04_lengths(out):
    df = _read(C.EDA / "per_comment_features_train.csv")
    if df is None:
        return
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bins = np.arange(0, 61, 2)
    rows = []
    for k, (lab, col) in enumerate(((0, SERIES[0]), (1, SERIES[1]))):
        w = df.loc[df.is_toxic == lab, "n_words"].clip(upper=60)
        h, _ = np.histogram(w, bins=bins, density=True)
        ax.step(bins[:-1], h, where="post", color=col, lw=2, label="toxic" if lab else "non-toxic")
        rows += [{"is_toxic": lab, "bin_left": b, "density": v} for b, v in zip(bins[:-1], h)]
    ax.set_xlabel("Bangla words per comment (Bangla-aware pattern, clipped at 60)")
    ax.set_ylabel("density")
    ax.set_title("Comment length by toxicity, training")
    ax.legend()
    _save(fig, "04_word_length_by_toxicity", pd.DataFrame(rows), out)


def f05_charclass(out):
    df = _read(C.EDA / "character_classes.csv")
    if df is None:
        return
    plt = _mpl()
    df = df.sort_values("share")
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.barh(df.char_class, df.share, color=SERIES[0], height=0.6)
    for y, v in zip(df.char_class, df.share):
        ax.text(v + 0.005, y, f"{v:.1%}", va="center", color=INK2, fontsize=8)
    ax.set_xlabel("share of all characters (train)")
    ax.set_title("Character classes in text_bangla")
    ax.grid(axis="y", visible=False)
    _save(fig, "05_character_classes", df, out)


def f06_prep(out):
    df = _read(C.PREP / "preprocessing_effects_train.csv")
    if df is None:
        return
    plt = _mpl()
    df = df.assign(step=df["from"] + "→" + df["to"])
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.barh(df.step, df.share, color=SERIES[0], height=0.55)
    for y, v, n in zip(df.step, df.share, df.comments_changed):
        ax.text(v + 0.01, y, f"{v:.1%} ({n:,})", va="center", color=INK2, fontsize=8)
    ax.set_xlabel("share of training comments changed")
    ax.set_title("Unicode preprocessing effects (P1 change is mostly য়/ড়/ঢ় decomposition)")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    _save(fig, "06_preprocessing_effects", df.drop(columns="step"), out)


def f07_seqlen(out):
    df = _read(C.TOKENIZATION / "train_sequence_lengths.csv")
    if df is None:
        return
    plt = _mpl()
    cols = [("xlmr", "XLM-R (Bangla)"), ("xlmr_banglish", "XLM-R (paired Banglish)"), ("banglabert", "BanglaBERT")]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    rows = []
    for k, (c, lab) in enumerate(cols):
        v = np.sort(df[c].values)
        y = np.arange(1, len(v) + 1) / len(v)
        ax.plot(v, y, color=SERIES[k], lw=2, label=lab)
        for q in (0.5, 0.9, 0.95, 0.99):
            rows.append({"tokenizer": c, "quantile": q, "tokens": float(np.quantile(v, q))})
    ax.axvline(128, color=INK2, lw=1, ls="--")
    ax.text(130, 0.1, "max_len 128", color=INK2, fontsize=8)
    ax.set_xlim(0, 160)
    ax.set_xlabel("sequence length incl. special tokens (train)")
    ax.set_ylabel("cumulative share")
    ax.set_title("Tokenised length: BanglaBERT is ~30% shorter than XLM-R")
    ax.legend(loc="lower right")
    _save(fig, "07_tokenizer_length_ecdf", pd.DataFrame(rows), out)


def f08_tok(out):
    df = _read(C.TOKENIZATION / "tokenizer_summary.csv")
    if df is None:
        return
    plt = _mpl()
    metrics = [("tokens_per_word", "tokens per word"), ("words_split_into_multiple_pieces", "words split >1 piece"),
               ("emoji_unk_rate", "emoji → [UNK] rate")]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.8))
    for ax, (m, lab) in zip(axes, metrics):
        ax.bar(df.tokenizer, df[m], color=[SERIES[k] for k in range(len(df))], width=0.6)
        for x, v in zip(df.tokenizer, df[m]):
            ax.text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_title(lab, fontsize=9)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Tokenizer fragmentation and emoji coverage (train, model-specific preprocessing)", fontsize=10, fontweight="bold", y=1.06)
    _save(fig, "08_tokenizer_fragmentation", df[["tokenizer"] + [m for m, _ in metrics]], out)


def f09_emoji(out):
    df = _read(C.EDA / "emoji_top25.csv")
    if df is None:
        return
    plt = _mpl()
    df = df.sort_values("docs_total").tail(20)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.barh(df.name, df.docs_toxic, color=SERIES[1], height=0.6, label="toxic")
    ax.barh(df.name, df.docs_non_toxic, left=df.docs_toxic + 2, color=SERIES[0], height=0.6, label="non-toxic")
    ax.set_xlabel("training comments containing emoji")
    ax.set_title("Top-20 emoji by comment frequency, split by toxicity")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    _save(fig, "09_emoji_by_toxicity", df, out)


def f10_ablation(out):
    df = _read(C.METRICS / "classical_prep_ablation_cv_summary.csv")
    if df is None:
        return
    plt = _mpl()
    df = df[df.task == "multilabel"].copy()
    df["variant"] = df.family + " " + df.prep + df.emoji
    df = df.sort_values("cv_macro_f1_mean")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    col = [SERIES[0] if f == "B3" else SERIES[2] for f in df.family]
    ax.barh(df.variant, df.cv_macro_f1_mean, xerr=df.cv_macro_f1_std, color=col, height=0.6, error_kw={"ecolor": INK2, "lw": 1})
    lo = df.cv_macro_f1_mean.min() - 0.03
    ax.set_xlim(lo, df.cv_macro_f1_mean.max() + 0.02)
    ax.set_xlabel("5-fold group CV multilabel macro-F1 (mean ± sd), C=4 balanced")
    ax.set_title("Preprocessing / emoji / tokenisation ablation (classical)")
    ax.grid(axis="y", visible=False)
    _save(fig, "10_classical_prep_emoji_ablation", df, out)


def f11_classical(out):
    df = _read(C.METRICS / "classical_oof_calibrated_summary.csv")
    if df is None:
        return
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    for ax, (m, lab, lo) in zip(axes, (("cv_binary_macro_f1", "binary macro-F1 (CV)", 0.9),
                                       ("oof_cf_tuned_ml_macro_f1", "multilabel macro-F1 (OOF, calibrated + tuned)", 0.6))):
        ax.bar(df.family, df[m], color=SERIES[0], width=0.6)
        for x, v in zip(df.family, df[m]):
            ax.text(x, v + 0.001, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_ylim(lo, df[m].max() + 0.015)
        ax.set_title(lab, fontsize=9)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Classical families B1–B4 (official training partition, group CV)", fontsize=10, fontweight="bold", y=1.04)
    _save(fig, "11_classical_families", df, out)


def _neural_table():
    return _read(C.METRICS / "neural_development_comparison.csv")


def f12_curves(out):
    nt = _neural_table()
    if nt is None:
        return
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    rows = []
    for k, run in enumerate(nt.run):
        h = _read(C.METRICS / f"history__{run}.csv")
        if h is None:
            continue
        ax.plot(h.epoch, h.dev_sel_ml_macro_f1_bestglobal, color=SERIES[k % 8], lw=2, marker="o", ms=3, label=run.replace("mb_", ""))
        rows += [{"run": run, "epoch": e, "dev_sel_ml_macro_f1_bestglobal": v} for e, v in zip(h.epoch, h.dev_sel_ml_macro_f1_bestglobal)]
    ax.set_xscale("log")
    ax.set_xlabel("epoch (log scale)")
    ax.set_ylabel("DEV_SEL ML macro-F1 @ best global thr.")
    ax.set_title("Neural training curves (selection metric)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    _save(fig, "12_neural_training_curves", pd.DataFrame(rows), out)


def f13_dev(out):
    nt = _neural_table()
    if nt is None:
        return
    plt = _mpl()
    df = nt[["run", "dev_sel_tuned_ml_macro_f1", "dev_sel_ml_macro_ap", "train_seconds"]].copy()
    m = json.loads((C.METRICS / "classical_stage_summary.json").read_text(encoding="utf-8")).get("matched", {})
    if m:
        df = pd.concat([df, pd.DataFrame([{"run": "modelB_B3_matched (FIT only)",
                                           "dev_sel_tuned_ml_macro_f1": m.get("dev_sel_tuned_ml_macro_f1", np.nan),
                                           "dev_sel_ml_macro_ap": m["dev_sel_raw"]["ml_macro_ap"], "train_seconds": np.nan}])])
    df = df.sort_values("dev_sel_ml_macro_ap")
    fig, ax = plt.subplots(figsize=(6.8, 0.42 * len(df) + 1.2))
    ax.barh(df.run.str.replace("mb_", ""), df.dev_sel_ml_macro_ap, color=SERIES[0], height=0.6)
    for y, v in zip(df.run.str.replace("mb_", ""), df.dev_sel_ml_macro_ap):
        ax.text(v + 0.003, y, f"{v:.3f}", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("DEV_SEL multilabel macro AP (threshold-free)")
    ax.set_title("Development comparison on DEV_SEL (same FIT data for all rows)")
    ax.grid(axis="y", visible=False)
    _save(fig, "13_dev_sel_model_comparison", df, out)


SHORT = {"F1": "B2b LR", "F2": "B4 SVM", "F3": "CharCNN", "F4": "BanglaBERT", "F5": "XLM-R", "F6": "B3 matched"}


def f14_validation(out):
    df = _read(C.METRICS / "validation_bootstrap_ci.csv")
    if df is None:
        return
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    for ax, metric in zip(axes, ("binary_macro_f1", "ml_macro_f1")):
        d = df[df.metric == metric].reset_index(drop=True)
        y = np.arange(len(d))
        ax.errorbar(d.estimate, y, xerr=[d.estimate - d.ci_low, d.ci_high - d.estimate], fmt="o", color=SERIES[0],
                    ecolor=SERIES[0], elinewidth=2, capsize=0, ms=6)
        ax.set_yticks(y, [f"{m} {SHORT.get(m, '')}".strip() for m in d.model])
        ax.set_title(metric.replace("_", " ") + " (95% group bootstrap)", fontsize=9)
    fig.suptitle("Frozen finalists on official validation (tuned thresholds)", fontsize=10, fontweight="bold")
    _save(fig, "14_validation_finalists_ci", df, out)


def f15_perlabel(out):
    df = _read(C.METRICS / "validation_per_label.csv")
    if df is None:
        return
    plt = _mpl()
    d = df[df.kind == "tuned_threshold"].pivot(index="model", columns="label", values="f1")[C.LABELS]
    fig, ax = plt.subplots(figsize=(8.0, 0.45 * len(d) + 1.6))
    im = ax.imshow(d.values, cmap=_seq_cmap(), vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(C.LABELS)), [l.replace("-based", "") for l in C.LABELS], rotation=40, ha="right")
    ax.set_yticks(range(len(d)), d.index)
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v = d.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="#ffffff" if v > 0.55 else INK)
    ax.grid(False)
    ax.set_title("Per-category F1 on validation (tuned thresholds)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    _save(fig, "15_validation_per_label_f1", d.reset_index(), out)


def f16_reliability(out):
    import glob
    files = sorted(glob.glob(str(C.PREDICTIONS / "validation__*.npz")))
    if not files:
        return
    from .data import load_dev
    _, val, _ = load_dev()
    y = val[C.BINARY].values
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    rows, bins = [], np.linspace(0, 1, 11)
    for k, f in enumerate(files):
        z = np.load(f, allow_pickle=False)
        assert list(z["pair_id"]) == list(val.pair_id)
        p = z["p_toxic"]
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        xs, ys = [], []
        for b in range(10):
            m = idx == b
            if m.sum() >= 10:
                xs.append(p[m].mean()); ys.append(y[m].mean())
                rows.append({"model": f.split("validation__")[1][:-4], "bin": b, "n": int(m.sum()), "mean_p": xs[-1], "observed": ys[-1]})
        ax.plot(xs, ys, marker="o", ms=4, lw=1.8, color=SERIES[k % 8], label=f.split("validation__")[1][:-4])
    ax.set_xlabel("mean calibrated P(toxic)")
    ax.set_ylabel("observed toxic rate")
    ax.set_title("Binary reliability on validation")
    ax.legend(fontsize=7)
    _save(fig, "16_validation_binary_reliability", pd.DataFrame(rows), out)


def f17_block(out):
    df = _read(C.DIAGNOSTICS / "block_vs_random_cv.csv")
    if df is None:
        return
    plt = _mpl()
    d = df[df.metric.isin(["binary_macro_f1", "ml_macro_f1"])] if "metric" in df else df
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    labels = (d.model + " · " + d.metric.str.replace("_macro_f1", "")).tolist()
    y = np.arange(len(d))
    ax.scatter(d.group_random, y, color=SERIES[0], s=36, label="group-random CV", zorder=3)
    ax.scatter(d.block_held_out, y, color=SERIES[1], s=36, label="block-held-out", zorder=3)
    for yy, a, b in zip(y, d.group_random, d.block_held_out):
        ax.plot([a, b], [yy, yy], color=GRID, lw=2, zorder=1)
    ax.set_yticks(y, labels)
    ax.set_xlabel("macro-F1 (training partition, OOF)")
    ax.set_title("Source-shift diagnostic: block-held-out vs group-random")
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False)
    _save(fig, "17_block_vs_random", d, out)


def f18_counterfactual(out):
    df = _read(C.DIAGNOSTICS / "counterfactual_summary.csv")
    if df is None:
        return
    plt = _mpl()
    d = df[df.family != "ALL"]
    fams = sorted(d.family.unique())
    models = list(dict.fromkeys(d.model))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        dm = d[d.model == m].set_index("family").reindex(fams)
        ax.bar(np.arange(len(fams)) + k * w, dm.flip_rate, width=w * 0.92, color=SERIES[k % 8], label=m)
    ax.set_xticks(np.arange(len(fams)) + 0.4 - w / 2, fams, rotation=25, ha="right")
    ax.set_ylabel("binary decision flip rate vs reference")
    ax.set_title("Constructed Bangla counterfactuals (not human-validated)")
    ax.legend(fontsize=7)
    ax.grid(axis="x", visible=False)
    _save(fig, "18_counterfactual_flip_rates", d, out)


# ---------------------------------------------------------------------------------------- plotly
def _plotly_save(fig, stem, data, out):
    p = C.FIGURES / f"{stem}.html"
    fig.update_layout(font_family="Nirmala UI, sans-serif", plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
                      font_color=INK)
    fig.write_html(p, include_plotlyjs="cdn")
    data.to_csv(C.FIGURES / f"{stem}.csv", index=False, encoding="utf-8-sig")
    out.append(p.name)


def p1_tokens(out):
    df = _read(C.EDA / "category_associated_tokens.csv")
    if df is None:
        return
    import plotly.graph_objects as go
    d = df[df["rank"] <= 15]
    fig = go.Figure()
    for k, lab in enumerate(C.LABELS):
        s = d[d.label == lab].sort_values("z_log_odds")
        fig.add_trace(go.Bar(x=s.z_log_odds, y=s.token, orientation="h", name=lab, visible=(k == 0),
                             marker_color=SERIES[0],
                             hovertemplate="%{y}<br>z = %{x:.2f}<br>docs with label: %{customdata[0]}<br>non-toxic docs: %{customdata[1]}<extra></extra>",
                             customdata=s[["docs_with_label", "docs_non_toxic"]].values))
    buttons = [dict(label=lab, method="update", args=[{"visible": [i == k for i in range(len(C.LABELS))]},
                                                      {"title": f"Tokens most associated with {lab} (weighted log-odds z)"}])
               for k, lab in enumerate(C.LABELS)]
    fig.update_layout(updatemenus=[dict(buttons=buttons, x=0, y=1.15, xanchor="left")], height=560,
                      title=f"Tokens most associated with {C.LABELS[0]} (weighted log-odds z)",
                      xaxis_title="z (informative Dirichlet prior)", showlegend=False)
    _plotly_save(fig, "P1_category_tokens_interactive", d, out)


def p2_cooc(out):
    df = _read(C.EDA / "label_cooccurrence_conditional.csv")
    if df is None:
        return
    import plotly.graph_objects as go
    df = df.rename(columns={df.columns[0]: "given"}).set_index("given")
    fig = go.Figure(go.Heatmap(z=df.values, x=df.columns, y=df.index, zmin=0, zmax=1,
                               colorscale=[[i / (len(SEQ) - 1), c] for i, c in enumerate(SEQ)],
                               hovertemplate="P(%{x} | %{y}) = %{z:.3f}<extra></extra>"))
    fig.update_layout(title="Conditional label co-occurrence (training)", height=560, yaxis_autorange="reversed")
    _plotly_save(fig, "P2_label_cooccurrence_interactive", df.reset_index(), out)


def p3_lengths(out):
    df = _read(C.TOKENIZATION / "train_sequence_lengths.csv")
    if df is None:
        return
    import plotly.graph_objects as go
    fig = go.Figure()
    rows = []
    for k, c in enumerate(["xlmr", "xlmr_banglish", "banglabert", "l3cube_bengali_bert", "sagor_bangla_bert"]):
        v = np.sort(df[c].values)
        qs = np.linspace(0, 1, 201)
        xv = np.quantile(v, qs)
        fig.add_trace(go.Scatter(x=xv, y=qs, mode="lines", name=c, line=dict(color=SERIES[k], width=2),
                                 hovertemplate=c + ": %{y:.0%} of comments ≤ %{x:.0f} tokens<extra></extra>"))
        rows += [{"tokenizer": c, "quantile": q, "tokens": x} for q, x in zip(qs, xv)]
    fig.add_vline(x=128, line_dash="dash", line_color=INK2)
    fig.update_layout(title="Tokenised length ECDF (train); dashed = max_len 128", xaxis_title="tokens", yaxis_title="cumulative share",
                      xaxis_range=[0, 180], height=460, hovermode="x unified")
    _plotly_save(fig, "P3_tokenizer_length_interactive", pd.DataFrame(rows), out)


def p4_validation(out):
    df = _read(C.METRICS / "validation_finalists_summary.csv")
    if df is None:
        return
    import plotly.graph_objects as go
    fig = go.Figure(go.Scatter(x=df.tuned_binary_macro_f1, y=df.tuned_ml_macro_f1, mode="markers+text", text=df.model,
                               textposition="top center", marker=dict(size=12, color=SERIES[0], line=dict(color="#ffffff", width=2)),
                               hovertemplate="%{text}<br>binary macro-F1 %{x:.4f}<br>ML macro-F1 %{y:.4f}<extra></extra>"))
    fig.update_layout(title="Frozen finalists on validation: binary vs multilabel macro-F1 (tuned)", xaxis_title="binary macro-F1",
                      yaxis_title="multilabel macro-F1", height=480)
    _plotly_save(fig, "P4_validation_finalists_interactive", df[["model", "tuned_binary_macro_f1", "tuned_ml_macro_f1"]], out)


STATIC = [f01_labels, f02_cooc, f03_blocks, f04_lengths, f05_charclass, f06_prep, f07_seqlen, f08_tok, f09_emoji,
          f10_ablation, f11_classical, f12_curves, f13_dev, f14_validation, f15_perlabel, f16_reliability, f17_block,
          f18_counterfactual]
PLOTLY = [p1_tokens, p2_cooc, p3_lengths, p4_validation]


def make_all() -> dict:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    out_s, out_p, failed = [], [], []
    for f in STATIC:
        try:
            f(out_s)
        except Exception as e:  # recorded, never hidden
            failed.append({"figure": f.__name__, "error": repr(e)})
    for f in PLOTLY:
        try:
            f(out_p)
        except Exception as e:
            failed.append({"figure": f.__name__, "error": repr(e)})
    rec = {"static": out_s, "plotly": out_p, "failed": failed,
           "bangla_font": "Nirmala UI (matplotlib 3.11 shaping visually verified on কি/তুমি/ক্ষমা/র‍্যাব)"}
    (C.FIGURES / "figure_manifest.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    return rec
