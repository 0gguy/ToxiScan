"""Model C figures from saved results only: static PNG (matplotlib) + offline interactive HTML (Plotly; plotly.js written
once beside them). Each figure's numbers are also saved as CSV (``<name>_data.csv``). No raw harmful comment is drawn.
Palette and style follow the Model B figures (same validated categorical colours, recessive grid).
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from ..phase2 import calibration as cal  # noqa: E402
from . import cfg as C  # noqa: E402

F = C.FIGURES
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SCOL = {"banglish": "#257de0", "bangla": "#f47230"}
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#7c5cd6", "#3fb6c8", "#9a9a9a"]
# blue/orange (PAL[0], PAL[1]) mean Banglish/Bangla in every figure; model identities use MPAL, other contrasts use neutrals
MPAL = ["#00b894", "#7c5cd6", "#f2a600", "#ee7fac", "#3fb6c8", "#8a6d3b", "#2e3a59", "#9a9a9a"]
NEU_DARK, NEU_LIGHT = "#3d4a5c", "#a7b1bf"
NAMES = {"modelC_union_lr": "C3 union LR (unified)", "modelC_union_svm": "C4 union SVM (unified)",
         "modelC_union_lr_T1_banglish_only": "C3 Banglish-only", "modelC_union_lr_T2_bangla_only": "C3 Bangla-only",
         "mc_charcnn_T3_pw-sqrt_s42": "R1 CharCNN (unified)", "mc_xlmr_T3_s42": "R2 XLM-R (unified)",
         "mc_xlmr_T1_s42": "R4 XLM-R Banglish-only", "mc_xlmr_T2_s42": "R5 XLM-R Bangla-only",
         "mc_xlmr_T4_s42": "R6 XLM-R one-rep/pair", "mc_xlmr_T3_cons0.5_s42": "R7 XLM-R + consistency",
         "mc_xlmr_T3_pw-sqrt_s42": "R7 XLM-R pos_weight sqrt", "mc_xlmr_T3_s17": "R8 XLM-R seed 17"}
nm = lambda m: NAMES.get(m, m)
# colour follows the model in every figure (never its plotting order); no script hue (blue/orange) is used for a model
MCOL = {"modelC_union_lr": "#00a383", "modelC_union_svm": "#7c5cd6", "mc_charcnn_T3_pw-sqrt_s42": "#f2a600",
        "mc_xlmr_T3_s42": "#c2255c", "mc_xlmr_T4_s42": "#2e3a59", "mc_xlmr_T3_cons0.5_s42": "#3fb6c8",
        "mc_xlmr_T3_pw-sqrt_s42": "#3fb6c8", "mc_xlmr_T3_s17": "#8a6d3b", "mc_xlmr_T1_s42": "#6b7a8f",
        "mc_xlmr_T2_s42": "#b8a1e3", "modelC_union_lr_T1_banglish_only": "#9a9a9a", "modelC_union_lr_T2_bangla_only": "#c9c9c9"}
mcol = lambda m: MCOL.get(m, "#555555")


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


def _save(fig, name, data: pd.DataFrame):
    fig.tight_layout()
    fig.savefig(F / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    data.to_csv(F / f"{name}_data.csv", index=False, encoding="utf-8")


def _layout(fig, title, xt, yt):
    fig.update_layout(title=dict(text=title, x=0.01), template="plotly_white", font=dict(color=INK, size=13),
                      xaxis_title=xt, yaxis_title=yt, legend=dict(orientation="h", y=-0.2), hovermode="closest",
                      margin=dict(l=60, r=20, t=60, b=80))
    return fig


def _html(fig, name):
    fig.write_html(F / f"{name}.html", include_plotlyjs="directory", full_html=True)


def _r(p):
    return pd.read_csv(p, encoding="utf-8-sig")


def _barh_scripts(ax, df, title):
    y = np.arange(len(df))
    for k, s in enumerate(C.SCRIPTS):
        ax.barh(y + (k - .5) * .38, df[s], height=.36, color=SCOL[s], label=s.capitalize())
    ax.set_yticks(y, df["label"], fontsize=8)
    ax.invert_yaxis()
    _style(ax, title, "ML macro-F1", "")
    ax.legend(frameon=False, fontsize=8, loc="lower right")


# =============================================================================================
def stage_figures():
    F.mkdir(parents=True, exist_ok=True)
    made = []
    M, D_ = C.METRICS, C.DIAGNOSTICS
    # f01 pairs vs instances
    s = _r(C.EDA / "structure_pairs_vs_instances.csv")
    s = s[~s.role.str.startswith("test")]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(s))
    ax.bar(x - .2, s.pairs, .38, color="#9a9a9a", label="independent source pairs")
    ax.bar(x + .2, s.instances, .38, color=NEU_DARK, label="text instances (2 per pair)")
    for i, (a, b) in enumerate(zip(s.pairs, s.instances)):
        ax.text(i - .2, a, f"{a:,}", ha="center", va="bottom", fontsize=7, color=INK2)
        ax.text(i + .2, b, f"{b:,}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x, s.role, fontsize=8)
    _style(ax, "f01  Doubling the rows does not double the labelled comments", "", "count")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "f01_pairs_vs_instances", s); made.append("f01")
    # f02 label distributions
    lab = _r(C.EDA / "label_distribution_train.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    y = np.arange(len(lab))
    ax.barh(y, lab.pair_rate, color=NEU_DARK, height=.6, label="rate over 7,092 pairs")
    ax.scatter(lab.instance_rate, y, color=INK, s=14, zorder=3, label="rate over 14,184 instances (identical)")
    ax.set_yticks(y, lab.label, fontsize=8); ax.invert_yaxis()
    _style(ax, "f02  Training label rates: pairs vs instances (both scripts share one label vector)", "positive rate", "")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, "f02_label_distribution", lab); made.append("f02")
    # f03 length by script
    L_ = _r(C.EDA / "instance_lengths_train.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    bins = np.arange(0, 260, 10)
    for s_ in C.SCRIPTS:
        v = L_[L_.script == s_]
        axs[0].hist(v.n_chars.clip(upper=255), bins=bins, histtype="step", lw=1.6, color=SCOL[s_], label=s_)
        axs[1].hist(v.n_words.clip(upper=60), bins=np.arange(0, 62, 2), histtype="step", lw=1.6, color=SCOL[s_], label=s_)
    _style(axs[0], "f03  Characters per comment (clipped at 255)", "characters (P1)", "comments")
    _style(axs[1], "Words per comment (clipped at 60)", "words", "")
    axs[0].legend(frameon=False, fontsize=8)
    _save(fig, "f03_length_by_script", L_.groupby("script")[["n_chars", "n_words"]].describe().reset_index()); made.append("f03")
    # f04 tokenizer fragmentation
    t = _r(C.TOKENIZATION / "tokenizer_summary_by_script.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    toks = ["xlmr", "banglabert", "muril"]
    x = np.arange(3)
    for k, s_ in enumerate(C.SCRIPTS):
        v = t[t.script == s_].set_index("tokenizer").loc[toks]
        axs[0].bar(x + (k - .5) * .38, v.tokens_per_word, .36, color=SCOL[s_], label=s_)
        axs[1].bar(x + (k - .5) * .38, 100 * v.unk_token_rate, .36, color=SCOL[s_], label=s_)
    for a in axs:
        a.set_xticks(x, ["XLM-R", "BanglaBERT", "MuRIL"])
    _style(axs[0], "f04  Sub-word pieces per word (training FIT)", "", "tokens / word")
    _style(axs[1], "Unknown-token rate", "", "% of tokens")
    axs[0].legend(frameon=False, fontsize=8)
    _save(fig, "f04_tokenizer_fragmentation", t); made.append("f04")
    # f05 emoji / punctuation preservation
    e = json.loads((C.EDA / "eda_summary.json").read_text(encoding="utf-8"))
    d5 = pd.DataFrame([{"measure": "identical emoji multiset\n(pairs with emoji)", "share": e["emoji"]["identical_emoji_multiset_among_those"]},
                       {"measure": "identical punctuation count", "share": e["punctuation"]["identical_punct_count_share"]},
                       {"measure": "equal whitespace-token count", "share": e["pairs_equal_whitespace_token_count"]},
                       {"measure": "script detector routes correctly", "share": e["script_detection_accuracy_route"]}])
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    ax.barh(d5.measure, d5.share, color=NEU_DARK, height=.55)
    for i, v in enumerate(d5.share):
        ax.text(v - .01, i, f"{100 * v:.1f}%", ha="right", va="center", color="white", fontsize=8)
    ax.set_xlim(0, 1); ax.invert_yaxis()
    _style(ax, "f05  What transliteration preserves across the 7,092 training pairs", "share of pairs / instances", "")
    _save(fig, "f05_preservation", d5); made.append("f05")
    # f06 classical comparison
    cs = _r(M / "classical_cv_summary.csv")
    cs = cs[cs.selected & (cs.task == "multilabel")].sort_values("f1_balanced")
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    y = np.arange(len(cs))
    for s_ in C.SCRIPTS:
        ax.scatter(cs[f"f1_{s_}"], y, color=SCOL[s_], s=30, label=s_, zorder=3)
    ax.scatter(cs.f1_balanced, y, marker="|", s=300, color=INK, label="balanced-script mean", zorder=4)
    ax.set_yticks(y, cs.model_id, fontsize=8)
    _style(ax, "f06  Classical unified models: OOF multi-label macro-F1 (5-fold, pair-grouped)", "ML macro-F1", "")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, "f06_classical_comparison", cs); made.append("f06")
    # f07 learning curves
    hist = []
    for p in sorted(M.glob("history__*.csv")):
        h = _r(p).assign(model=p.stem.replace("history__", ""))
        hist.append(h)
    hist = pd.concat(hist, ignore_index=True)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, (m, h) in enumerate(hist.groupby("model", sort=False)):
        if "charcnn" in m:
            continue
        ax.plot(h.updates_cumulative, h.dev_sel_ml_balanced_bestglobal if "dev_sel_ml_balanced_bestglobal" in h else np.nan,
                marker="o", ms=3, lw=1.6, color=mcol(m), label=nm(m))
    _style(ax, "f07  XLM-R learning curves at matched optimiser updates (DEV_SEL)", "optimiser updates", "balanced-script ML F1 @ best global t")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    _save(fig, "f07_learning_curves", hist); made.append("f07")
    # f08 matched transfer (classical OOF + neural validation)
    tm = _r(M / "transfer_classical_matched.csv")
    tm = tm[tm.task == "multilabel"].set_index("cond").loc[["T1", "T2", "T3", "T4", "T1dup", "T2dup"]].reset_index()
    v = _r(M / "validation_metrics_by_script.csv")
    neu = v[v.model.isin(["mc_xlmr_T1_s42", "mc_xlmr_T2_s42", "mc_xlmr_T3_s42", "mc_xlmr_T4_s42"])].copy()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(tm))
    for k, s_ in enumerate(C.SCRIPTS):
        axs[0].bar(x + (k - .5) * .38, tm[f"f1_{s_}"], .36, color=SCOL[s_], label=f"evaluated on {s_}")
    axs[0].set_xticks(x, tm.cond); axs[0].set_ylim(0, .75)
    _style(axs[0], "f08  Classical C3: fitting condition vs script (OOF)", "fitting condition", "ML macro-F1")
    order = ["mc_xlmr_T1_s42", "mc_xlmr_T2_s42", "mc_xlmr_T3_s42", "mc_xlmr_T4_s42"]
    neu = neu.set_index("model")
    neu = neu.loc[[o for o in order if o in neu.index]].reset_index()
    x2 = np.arange(len(neu))
    for k, s_ in enumerate(C.SCRIPTS):
        axs[1].bar(x2 + (k - .5) * .38, neu[f"{s_}__ml_macro_f1"], .36, color=SCOL[s_], label=f"evaluated on {s_}")
    axs[1].set_xticks(x2, [{"mc_xlmr_T1_s42": "T1 (R4)", "mc_xlmr_T2_s42": "T2 (R5)", "mc_xlmr_T3_s42": "T3 (R2)",
                            "mc_xlmr_T4_s42": "T4 (R6)"}[m] for m in neu.model]); axs[1].set_ylim(0, .82)
    _style(axs[1], "XLM-R, step-matched (official validation)", "fitting condition", "")
    axs[0].set_ylim(0, 0.82)
    axs[0].legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    _save(fig, "f08_matched_transfer", pd.concat([tm.assign(source="classical OOF"), neu.assign(source="xlmr validation")], ignore_index=True))
    made.append("f08")
    # f09 / f10 per-script validation with CIs
    ci = _r(M / "validation_bootstrap_cis.csv")
    for tag, s_ in (("f09", "banglish"), ("f10", "bangla")):
        c = ci[(ci.metric == "ml_macro_f1") & (ci.scope == s_)].sort_values("estimate")
        fig, ax = plt.subplots(figsize=(7.5, 4))
        y = np.arange(len(c))
        ax.errorbar(c.estimate, y, xerr=[c.estimate - c.ci_low, c.ci_high - c.estimate], fmt="o", color=SCOL[s_], ecolor="#bbbbbb", capsize=2)
        ax.set_yticks(y, [nm(m) for m in c.model], fontsize=8)
        _style(ax, f"{tag}  {s_.capitalize()} instances of official validation: ML macro-F1 (95% pair-cluster CI)", "ML macro-F1", "")
        _save(fig, f"{tag}_{s_}_validation", c); made.append(tag)
    # f11 balanced vs worst
    vv = v.sort_values("balanced__ml_macro_f1")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    y = np.arange(len(vv))
    ax.hlines(y, vv.worst__ml_macro_f1, vv.balanced__ml_macro_f1, color="#bbbbbb")
    # neutral inks: blue/orange are reserved for Banglish/Bangla throughout the figure set
    ax.scatter(vv.worst__ml_macro_f1, y, facecolor="white", edgecolor="#555555", linewidth=1.5, s=30, label="worst script", zorder=3)
    ax.scatter(vv.balanced__ml_macro_f1, y, color="#222222", s=30, label="balanced-script mean", zorder=3)
    ax.set_yticks(y, [nm(m) for m in vv.model], fontsize=8)
    _style(ax, "f11  Balanced-script vs worst-script ML macro-F1 (official validation)", "ML macro-F1", "")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, "f11_balanced_vs_worst", vv[["model", "balanced__ml_macro_f1", "worst__ml_macro_f1", "gap__ml_macro_f1"]]); made.append("f11")
    # f12 per-category heatmap
    pl = _r(M / "validation_per_label.csv")
    keep = [m for m in ["modelC_union_lr", "modelC_union_svm", "mc_charcnn_T3_pw-sqrt_s42", "mc_xlmr_T3_s42"] if m in set(pl.model)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for a, s_ in zip(axs, C.SCRIPTS):
        h = pl[(pl.scope == s_) & pl.model.isin(keep)].pivot(index="model", columns="label", values="f1").loc[keep, C.LABELS]
        im = a.imshow(h.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                a.text(j, i, f"{h.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if h.values[i, j] > .6 else INK)
        a.set_xticks(range(9), [l.replace("-based", "") for l in C.LABELS], fontsize=7, rotation=40, ha="right")
        a.set_yticks(range(len(keep)), [nm(m) for m in keep], fontsize=8)
        a.set_title(f"f12  Per-category F1, {s_} (validation)" if s_ == "banglish" else f"{s_}", loc="left", fontsize=10, color=INK)
    fig.colorbar(im, ax=axs, shrink=.8, label="F1")
    fig.savefig(F / "f12_category_heatmap.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    pl[pl.model.isin(keep)].to_csv(F / "f12_category_heatmap_data.csv", index=False); made.append("f12")
    # f13 cross-script agreement
    cs_ = _r(D_ / "cross_script_consistency_validation.csv")
    cs_ = cs_.sort_values("binary_agreement")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(cs_))
    ax.barh(y, cs_.binary_agreement, color=[NEU_LIGHT if k.startswith("specialist system") else NEU_DARK for k in cs_.kind], height=.6)
    ax.scatter(cs_.jaccard_mean_empty_is_1, y, color=INK, s=12, zorder=3, label="category Jaccard (both empty = 1)")
    ax.set_yticks(y, [nm(m).replace("specialists: ", "spec: ").replace("modelC_union_lr_T1_banglish_only + modelC_union_lr_T2_bangla_only", "C3 Banglish-only + C3 Bangla-only") for m in cs_.model], fontsize=7)
    ax.set_xlim(.6, 1)
    _style(ax, "f13  Per-pair Banglish-vs-Bangla agreement\n(dark bar: one model; light bar: specialist system)", "binary decision agreement", "")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, "f13_cross_script_agreement", cs_); made.append("f13")
    # f14 |dp| distributions
    z = np.load(D_ / "pair_abs_dp_binary.npz", allow_pickle=False)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    rows = []
    for i, k in enumerate([k for k in ("mc_xlmr_T3_s42", "modelC_union_lr", "mc_charcnn_T3_pw-sqrt_s42", "mc_xlmr_T4_s42") if k in z.files]):
        xs = np.sort(z[k]); ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=mcol(k), lw=1.6, label=nm(k))
        rows.append({"model": k, "median": float(np.median(xs)), "p95": float(np.quantile(xs, .95))})
    ax.set_xscale("symlog", linthresh=0.01)
    _style(ax, "f14  Cumulative distribution of |p(Banglish) - p(Bangla)| per validation pair", "absolute probability difference", "share of pairs")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, "f14_probability_disagreement", pd.DataFrame(rows)); made.append("f14")
    # f15 calibration by script
    from .valstage import load_val_preds
    from . import data as Dm
    val = Dm.load()["val"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    rows = []
    for a, m in zip(axs, ["mc_xlmr_T3_s42", "modelC_union_lr"]):
        p = load_val_preds(m)
        for s_ in C.SCRIPTS:
            k = val.script.values == s_
            rt = pd.DataFrame(cal.reliability_table(val.is_toxic.values[k], p["p_toxic"][k], 10))
            rt = rt[rt.n > 0]
            a.plot(rt.mean_pred, rt.frac_pos, marker="o", ms=3, color=SCOL[s_], label=f"{s_} (ECE {cal.ece(val.is_toxic.values[k], p['p_toxic'][k]):.3f})")
            rows += [{"model": m, "script": s_, **r} for r in rt.to_dict("records")]
        a.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--")
        _style(a, ("f15  Binary reliability by script\n" if m.startswith("mc") else "\n") + nm(m), "mean predicted probability", "observed toxic rate")
        a.legend(frameon=False, fontsize=7, loc="upper left")
    _save(fig, "f15_calibration_by_script", pd.DataFrame(rows)); made.append("f15")
    # f16 source block
    b = _r(D_ / "block_vs_random_combined.csv")
    b = b[b.region != "ALL (pooled)"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    regs = b.region.unique(); x = np.arange(len(regs))
    for k, (sch, col) in enumerate((("group_random_cv", NEU_DARK), ("block_heldout", NEU_LIGHT))):
        bb = b[b.scheme == sch].set_index("region").loc[regs]
        ax.bar(x + (k - .5) * .38, bb.ml_balanced, .36, color=col, label=sch.replace("_", " "))
    ax.set_xticks(x, [r.split("_")[0] + "\n" + r.split("_", 1)[1] for r in regs], fontsize=8)
    _style(ax, "f16  C3 unified: block-held-out vs group-random CV by source-row region", "", "balanced-script ML F1")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "f16_source_blocks", b); made.append("f16")
    # f17 mixed-script diagnostic
    mx = _r(D_ / "mixed_script_summary.csv")
    mx = mx[mx.rule != "ALL"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    models = [m for m in ["mc_xlmr_T3_s42", "modelC_union_lr", "mc_charcnn_T3_pw-sqrt_s42"] if m in set(mx.model)]
    rules = sorted(mx.rule.unique()); x = np.arange(len(rules))
    for i, m in enumerate(models):
        q = mx[mx.model == m].set_index("rule").loc[rules]
        ax.bar(x + (i - 1) * .27, q.binary_acc_mixed, .25, color=mcol(m), label=nm(m))
        ax.scatter(x + (i - 1) * .27, q.binary_acc_bangla, color=INK, s=10, zorder=3)
    ax.set_xticks(x, rules); ax.set_ylim(0, 1)
    _style(ax, "f17  Constructed mixed-script items (n=20 per rule)\nbinary accuracy: bars = mixed text, dots = pure Bangla text", "construction rule", "accuracy")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    _save(fig, "f17_mixed_script", mx); made.append("f17")
    # f18 A/B/C comparison
    abc = _r(D_ / "model_abc_preliminary_validation.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(abc))
    for s_ in C.SCRIPTS:
        ax.scatter(abc[f"{s_}_ml_macro_f1"], y, color=SCOL[s_], s=28, label=s_, zorder=3)
    ax.scatter(abc.balanced_ml_macro_f1, y, marker="|", s=260, color=INK, label="balanced-script mean", zorder=4)
    ax.set_yticks(y, [nm(m) for m in abc.system], fontsize=7)
    _style(ax, "f18  Preliminary A/B/C development comparison (official validation, ML macro-F1)", "ML macro-F1", "")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _save(fig, "f18_abc_comparison", abc); made.append("f18")
    # f19 performance vs latency and size
    ef = _r(M / "cpu_efficiency.csv").merge(v[["model", "balanced__ml_macro_f1"]], on="model")
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for i, r in ef.reset_index().iterrows():
        axs[0].scatter(r.banglish_pipeline_median_ms, r.balanced__ml_macro_f1, color=mcol(r.model), s=36, label=nm(r.model))
        axs[1].scatter(r.bundle_mib_incl_weights, r.balanced__ml_macro_f1, color=mcol(r.model), s=36)
    axs[0].set_xscale("log"); axs[1].set_xscale("log")
    _style(axs[0], "f19  Accuracy vs median CPU latency", "ms (log)", "balanced-script ML F1")
    _style(axs[1], "Accuracy vs bundle size (incl. weights)", "MiB incl. weights (log)", "")
    axs[0].legend(frameon=False, fontsize=7)
    _save(fig, "f19_tradeoffs", ef); made.append("f19")
    # ------------------------------------------------------------------ interactive
    fig = go.Figure()
    for i, r in v.reset_index().iterrows():
        fig.add_trace(go.Scatter(x=[r.banglish__ml_macro_f1], y=[r.bangla__ml_macro_f1], mode="markers", name=nm(r.model),
                                 marker=dict(size=12, color=mcol(r.model)),
                                 hovertemplate=f"<b>{nm(r.model)}</b><br>Banglish ML F1 %{{x:.3f}}<br>Bangla ML F1 %{{y:.3f}}<br>"
                                               f"balanced {r.balanced__ml_macro_f1:.3f} · pooled {r.pooled__ml_macro_f1:.3f}<br>"
                                               f"binary balanced {r.balanced__binary_macro_f1:.3f}<extra></extra>"))
    lo = min(v.banglish__ml_macro_f1.min(), v.bangla__ml_macro_f1.min()) - .02
    fig.add_shape(type="line", x0=lo, y0=lo, x1=.8, y1=.8, line=dict(color="#bbbbbb", dash="dash"))
    _html(_layout(fig, "p1  Architecture and script explorer: Banglish vs Bangla ML macro-F1 (official validation)",
                  "Banglish ML macro-F1", "Bangla ML macro-F1"), "p1_architecture_script_explorer")
    cols = [c for c in cs_.columns if c.startswith("agree__")]
    fig = go.Figure(go.Heatmap(z=cs_[cols].values, x=[c.replace("agree__", "") for c in cols], y=[nm(m) for m in cs_.model],
                               colorscale="Blues", zmin=.8, zmax=1, hovertemplate="%{y}<br>%{x}: agreement %{z:.3f}<extra></extra>"))
    _html(_layout(fig, "p2  Cross-script category agreement explorer (per pair, validation)", "category", ""), "p2_consistency_category_explorer")
    fig = go.Figure()
    for i, r in ef.reset_index().iterrows():
        fig.add_trace(go.Scatter(x=[r.bundle_mib_incl_weights], y=[r.balanced__ml_macro_f1], mode="markers", name=nm(r.model),
                                 marker=dict(size=8 + 2 * np.log1p(r.banglish_pipeline_median_ms), color=mcol(r.model)),
                                 hovertemplate=f"<b>{nm(r.model)}</b><br>size %{{x:.0f}} MiB<br>balanced ML F1 %{{y:.3f}}<br>"
                                               f"median latency {r.banglish_pipeline_median_ms:.1f} ms<extra></extra>"))
    spec = abc[abc.system.str.startswith("Specialist system")]
    if len(spec):
        fig.add_hline(y=float(spec.balanced_ml_macro_f1.iloc[0]), line=dict(color=NEU_DARK, dash="dot"),
                      annotation_text="Specialist system A+B (validation)")
    fig.update_xaxes(type="log")
    _html(_layout(fig, "p3  Unified vs specialist trade-off (marker size ~ log latency)", "bundle size incl. weights (MiB, log)",
                  "balanced-script ML macro-F1"), "p3_unified_vs_specialist_tradeoff")
    return {"static": made, "interactive": ["p1", "p2", "p3"], "n_static": len(made)}
