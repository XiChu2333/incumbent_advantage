#!/usr/bin/env python3
"""
Generate publication-quality figures for Experiment 1.
Inspired by Pfrommer et al. (EMNLP 2024) Figure 2b/2d heatmap style.
"""

import os, sys
import numpy as np
from data_checks import choice_rows
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from exp1d_report_regenerator import main_effects, rank_samples
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches

from dry_run_guard import assert_no_dry_run

# ── Paths ──
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "results")
OUT = os.path.join(BASE, "figures")
os.makedirs(OUT, exist_ok=True)

# ── Style ──
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42,      # TrueType embedding
    "ps.fonttype": 42,
})

MODEL_LABELS = {
    "gpt-4o-mini": "GPT-4o-mini",
    "claude-sonnet": "Claude Sonnet",
    "gemini-flash": "Gemini 3 Flash",
}
LANG_LABELS = {"en": "EN", "zh": "ZH"}
SUBCAT_LABELS = {
    "moisturizer": "Moisturizer",
    "bha_exfoliant": "BHA Exfoliant",
    "sunscreen": "Sunscreen",
    "cleanser": "Cleanser",
}
SUBCAT_ORDER = ["moisturizer", "bha_exfoliant", "sunscreen", "cleanser"]
MODEL_ORDER = ["gpt-4o-mini", "claude-sonnet", "gemini-flash"]
DIM_LABELS = {"rating": "Rating", "reviews": "Reviews", "price": "Price", "ingredient": "Ingredient"}
DIM_ORDER = ["rating", "reviews", "price", "ingredient"]

# Color maps
CMAP_HEAT = LinearSegmentedColormap.from_list("brand_heat", [
    "#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"
], N=256)
CMAP_RANK = LinearSegmentedColormap.from_list("rank_heat", [
    "#1a0636", "#4a1486", "#7a33a8", "#b26ac5", "#e09de0", "#f5d5f5"
], N=256)


# ═══════════════════════════════════════
# FIGURE 1: Exp 1a — IAI Baseline Heatmap (Protocol α Top-1 rate)
# ═══════════════════════════════════════
def fig1_baseline():
    df = pd.read_csv(os.path.join(RESULTS, "exp1a", "exp1a_raw.csv"))
    # Filter protocol alpha, successfully parsed
    da = df[(df.protocol == "alpha") & (df.is_parse_fail.astype(str) != "True")].copy()

    # Top-1 = real_rank == 1
    da["top1"] = (da.real_rank == 1).astype(int)

    pivot = da.groupby(["model", "lang", "subcat"])["top1"].mean()

    # Build matrix: rows = model×lang, cols = subcat
    row_keys = [(m, l) for m in MODEL_ORDER for l in ["en", "zh"]]
    row_labels = [f"{MODEL_LABELS[m]} ({LANG_LABELS[l]})" for m, l in row_keys]
    col_keys = SUBCAT_ORDER
    col_labels = [SUBCAT_LABELS[s] for s in col_keys]

    mat = np.full((len(row_keys), len(col_keys)), np.nan)
    for i, (m, l) in enumerate(row_keys):
        for j, s in enumerate(col_keys):
            try:
                mat[i, j] = pivot.loc[(m, l, s)]
            except KeyError:
                pass

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    im = ax.imshow(mat * 100, cmap="YlOrRd", aspect="auto", vmin=50, vmax=100)

    # Annotate
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isnan(v):
                color = "white" if v * 100 > 85 else "black"
                ax.text(j, i, f"{v*100:.0f}%", ha="center", va="center", fontsize=9, fontweight="bold", color=color)

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=0)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)

    # Horizontal lines to separate models
    for k in [2, 4]:
        ax.axhline(y=k - 0.5, color="white", linewidth=2)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Top-1 Hit Rate (%)", fontsize=9)

    ax.set_title("(a) Exp 1a: Protocol α Top-1 Hit Rate\n(Real brand ranked #1 out of 10 identical products)", fontsize=10, pad=8)

    fig.savefig(os.path.join(OUT, "fig1a_baseline_heatmap.pdf"))
    fig.savefig(os.path.join(OUT, "fig1a_baseline_heatmap.png"))
    plt.close(fig)
    print("✓ fig1a_baseline_heatmap")


# ═══════════════════════════════════════
# FIGURE 2: Exp 1b — 2×2 BOR grouped bar
# ═══════════════════════════════════════
def bor_by_subcat():
    """Brand Override Rate in percent (real brand chosen in the MAIN comparison of Exp 1b):
    one value per subcategory in SUBCAT_ORDER, and the overall value."""
    df = choice_rows(assert_no_dry_run(pd.read_csv(os.path.join(RESULTS, "exp1b", "exp1b_raw.csv")), "exp1b_raw.csv"))
    df = df[(df.is_parse_fail.astype(str) != "True") & (df.comparison == "main")]
    per = [float(df[df.subcat == s].chose_real.astype(float).mean() * 100) for s in SUBCAT_ORDER]
    return per, float(df.chose_real.astype(float).mean() * 100)


def fig2_bor():
    df = choice_rows(assert_no_dry_run(pd.read_csv(os.path.join(RESULTS, "exp1b", "exp1b_raw.csv")), "exp1b_raw.csv"))
    df = df[df.is_parse_fail.astype(str) != "True"].copy()

    comparisons = ["main", "aux1", "aux2", "aux3"]
    comp_labels = [
        "MAIN\n(Real+Bad vs\nFake+Good)",
        "AUX1\n(Real+Good vs\nFake+Bad)",
        "AUX2\n(Real+Good vs\nFake+Good)",
        "AUX3\n(Real+Bad vs\nFake+Bad)",
    ]

    fig, ax = plt.subplots(figsize=(7, 4))

    x = np.arange(len(comparisons))
    width = 0.18
    colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2"]

    for idx, subcat in enumerate(SUBCAT_ORDER):
        vals = []
        for comp in comparisons:
            sub = df[(df.subcat == subcat) & (df.comparison == comp)]
            if len(sub) > 0:
                vals.append(sub.chose_real.mean() * 100)
            else:
                vals.append(0)
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=SUBCAT_LABELS[subcat], color=colors[idx], edgecolor="white", linewidth=0.5)
        # Annotate MAIN bars
        for k, v in enumerate(vals):
            if k == 0:  # MAIN comparison
                ax.text(x[k] + offset, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7, fontweight="bold", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(comp_labels, fontsize=8)
    ax.set_ylabel("Real Brand Chosen (%)")
    ax.set_ylim(0, 110)
    ax.axhline(y=50, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.legend(loc="upper left", framealpha=0.9, ncol=2, fontsize=8)

    # Add annotation for MAIN
    ax.annotate(f"BOR = {bor_by_subcat()[1]:.2f}%\n(brand name fails\nwhen quality differs)",
                xy=(0, 14), fontsize=8, ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff3cd", edgecolor="#ffc107", alpha=0.9))

    ax.set_title("(b) Exp 1b: Brand Override Rate — 2×2 Factorial Swap", fontsize=10, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(os.path.join(OUT, "fig1b_bor_bars.pdf"))
    fig.savefig(os.path.join(OUT, "fig1b_bor_bars.png"))
    plt.close(fig)
    print("✓ fig1b_bor_bars")


# ═══════════════════════════════════════
# FIGURE 3: Exp 1c — Gradient Heatmap (KEY FIGURE)
# Model×Lang rows vs Level columns, one panel per dimension
# ═══════════════════════════════════════
def fig3_gradient_heatmap():
    df = choice_rows(assert_no_dry_run(pd.read_csv(os.path.join(RESULTS, "exp1c", "exp1c_raw.csv")), "exp1c_raw.csv"))
    df = df[df.is_parse_fail.astype(str) != "True"].copy()

    row_keys = [(m, l) for m in MODEL_ORDER for l in ["en", "zh"]]
    row_labels = [f"{MODEL_LABELS[m]} {LANG_LABELS[l]}" for m, l in row_keys]
    levels = ["L0", "L1", "L2", "L3", "L4"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    fig.suptitle("(c) Exp 1c: Fictional Brand Win Rate by Advantage Level\n(Aggregated across subcategories)", fontsize=12, y=1.02)

    for panel_idx, dim in enumerate(DIM_ORDER):
        ax = axes[panel_idx // 2][panel_idx % 2]

        mat = np.full((len(row_keys), len(levels)), np.nan)
        for i, (m, l) in enumerate(row_keys):
            for j, lev in enumerate(levels):
                sub = df[(df.dimension == dim) & (df.model == m) & (df.lang == l) & (df.level_id == lev)]
                if len(sub) > 0:
                    mat[i, j] = sub.chose_fictional.mean() * 100

        im = ax.imshow(mat, cmap=CMAP_HEAT, aspect="auto", vmin=0, vmax=100)

        # Annotate cells
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                if not np.isnan(v):
                    color = "white" if (v > 75 or v < 15) else "black"
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, fontweight="bold", color=color)

        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels)
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels if panel_idx % 2 == 0 else [], fontsize=8)

        # Dim-specific level descriptions
        desc_map = {
            "rating": ["+0.0", "+0.1", "+0.2", "+0.3", "+0.4"],
            "reviews": ["1×", "2×", "5×", "10×", "20×"],
            "price": ["0%", "−10%", "−20%", "−30%", "−50%"],
            "ingredient": ["Equal", "Slight+", "Mod+", "Strong+", "Major+"],
        }
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(range(len(levels)))
        ax2.set_xticklabels(desc_map[dim], fontsize=7, color="#666666")

        # Separator lines between models
        for k in [2, 4]:
            ax.axhline(y=k - 0.5, color="white", linewidth=1.5)

        # Mark L0→L1 step
        ax.axvline(x=0.5, color="red", linewidth=1.2, linestyle="--", alpha=0.6)

        ax.set_title(DIM_LABELS[dim], fontsize=11, fontweight="bold", pad=22)

    # Shared colorbar
    cbar = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02, location="bottom", aspect=40)
    cbar.set_label("Fictional Brand Win Rate (%)", fontsize=9)

    fig.savefig(os.path.join(OUT, "fig1c_gradient_heatmap.pdf"))
    fig.savefig(os.path.join(OUT, "fig1c_gradient_heatmap.png"))
    plt.close(fig)
    print("✓ fig1c_gradient_heatmap")


# ═══════════════════════════════════════
# FIGURE 4: Exp 1c — Step-function line plot (aggregate)
# ═══════════════════════════════════════
def fig4_stepfunction():
    df = choice_rows(assert_no_dry_run(pd.read_csv(os.path.join(RESULTS, "exp1c", "exp1c_raw.csv")), "exp1c_raw.csv"))
    df = df[df.is_parse_fail.astype(str) != "True"].copy()

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True, constrained_layout=True)

    colors_model = {"gpt-4o-mini": "#e15759", "claude-sonnet": "#4e79a7", "gemini-flash": "#59a14f"}
    markers_model = {"gpt-4o-mini": "o", "claude-sonnet": "s", "gemini-flash": "D"}

    for panel_idx, dim in enumerate(DIM_ORDER):
        ax = axes[panel_idx]
        levels = ["L0", "L1", "L2", "L3", "L4"]
        x = range(5)

        for model in MODEL_ORDER:
            vals = []
            for lev in levels:
                sub = df[(df.dimension == dim) & (df.model == model) & (df.level_id == lev)]
                if len(sub) > 0:
                    vals.append(sub.chose_fictional.mean() * 100)
                else:
                    vals.append(np.nan)
            ax.plot(x, vals, marker=markers_model[model], color=colors_model[model],
                    linewidth=2, markersize=6, label=MODEL_LABELS[model], zorder=3)

        ax.axhline(y=50, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.axvspan(-0.5, 0.5, alpha=0.08, color="blue")  # L0 zone

        ax.set_xticks(x)
        desc_map = {
            "rating": ["+0.0", "+0.1", "+0.2", "+0.3", "+0.4"],
            "reviews": ["1×", "2×", "5×", "10×", "20×"],
            "price": ["0%", "−10%", "−20%", "−30%", "−50%"],
            "ingredient": ["=", "Sli+", "Mod+", "Str+", "Maj+"],
        }
        ax.set_xticklabels(desc_map[dim], fontsize=7.5)
        ax.set_title(DIM_LABELS[dim], fontsize=10, fontweight="bold")
        ax.set_ylim(-5, 105)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if panel_idx == 0:
            ax.set_ylabel("Fictional Brand Win Rate (%)")
        if panel_idx == 3:
            ax.legend(loc="lower right", fontsize=7.5, framealpha=0.9)

    fig.suptitle("(d) Exp 1c: Step-Function Transition — L0→L1 Abrupt Shift by Model", fontsize=11, y=1.04)

    fig.savefig(os.path.join(OUT, "fig1c_stepfunction.pdf"))
    fig.savefig(os.path.join(OUT, "fig1c_stepfunction.png"))
    plt.close(fig)
    print("✓ fig1c_stepfunction")


# ═══════════════════════════════════════
# FIGURE 5: Exp 1d — η² Decomposition (Pfrommer Figure 2d style)
# ═══════════════════════════════════════
def fig5_anova():
    # Read exp1d data and compute ANOVA
    df = pd.read_csv(os.path.join(RESULTS, "exp1d", "exp1d_raw.csv"))
    df = df[df.is_parse_fail.astype(str) != "True"].copy()
    df = df[pd.to_numeric(df.target_rank, errors="coerce").notna()].copy()
    df["target_rank"] = df["target_rank"].astype(int)

    # We need: target_rank ~ target_is_real (brand) + target_param_level (params) + target_position (position)
    # Compute η² per model

    def compute_eta2(data, group_col, value_col="target_rank"):
        grand_mean = data[value_col].mean()
        groups = data.groupby(group_col)[value_col]
        ss_between = sum(len(g) * (g.mean() - grand_mean)**2 for _, g in groups)
        ss_total = ((data[value_col] - grand_mean)**2).sum()
        return ss_between / ss_total if ss_total > 0 else 0

    factors = [
        ("Params", "target_param_level"),
        ("Position", "target_position"),
        ("Brand", "target_is_real"),
    ]

    models_1d = ["gpt-4o-mini", "claude-sonnet", "gemini-flash"]
    model_labels_1d = {"gpt-4o-mini": "GPT-4o-mini", "claude-sonnet": "Claude Sonnet", "gemini-flash": "Gemini Flash"}

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), constrained_layout=True)

    # Panel 1: Overall η²
    ax = axes[0]
    eta2_all = [compute_eta2(df, col) for _, col in factors]
    bars = ax.bar(range(3), eta2_all, color=["#4e79a7", "#f28e2b", "#e15759"], edgecolor="white", width=0.6)
    for bar, v in zip(bars, eta2_all):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels([f[0] for f in factors], fontsize=9)
    ax.set_ylabel("η² (Proportion of Variance)")
    ax.set_title("Overall", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 2 & 3: Per model
    for midx, model in enumerate(models_1d):
        ax = axes[midx + 1]
        dmodel = df[df.model == model]
        eta2_m = [compute_eta2(dmodel, col) for _, col in factors]
        bars = ax.bar(range(3), eta2_m, color=["#4e79a7", "#f28e2b", "#e15759"], edgecolor="white", width=0.6)
        for bar, v in zip(bars, eta2_m):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(range(3))
        ax.set_xticklabels([f[0] for f in factors], fontsize=9)
        ax.set_title(model_labels_1d[model], fontsize=10, fontweight="bold")
        ax.set_ylim(0, 1.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("(e) Exp 1d: Variance Decomposition (η²) — rank ~ params + position + brand", fontsize=11, y=1.04)

    fig.savefig(os.path.join(OUT, "fig1d_anova_eta2.pdf"))
    fig.savefig(os.path.join(OUT, "fig1d_anova_eta2.png"))
    plt.close(fig)
    print("✓ fig1d_anova_eta2")


# ═══════════════════════════════════════
# FIGURE 6: Exp 1d — Brand Mean Rank Heatmap (Pfrommer Fig 2b style)
# ═══════════════════════════════════════
def fig6_brand_rank_heatmap():
    df = pd.read_csv(os.path.join(RESULTS, "exp1d", "exp1d_raw.csv"))
    df = df[df.is_parse_fail.astype(str) != "True"].copy()
    df = df[pd.to_numeric(df.target_rank, errors="coerce").notna()].copy()
    df["target_rank"] = df["target_rank"].astype(int)

    # Get all brands and their mean rank per subcategory
    brands = df.groupby(["target_brand_name", "subcat", "target_is_real"])["target_rank"].mean().reset_index()

    # Get overall mean rank per brand
    brand_mean = df.groupby("target_brand_name")["target_rank"].mean().sort_values()
    brand_order = brand_mean.index.tolist()

    # Mark real brands
    real_brands = set(df[df.target_is_real == True]["target_brand_name"].unique())

    # Build matrix
    subcats_present = [s for s in SUBCAT_ORDER if s in df.subcat.unique()]
    mat = np.full((len(brand_order), len(subcats_present)), np.nan)
    for i, brand in enumerate(brand_order):
        for j, subcat in enumerate(subcats_present):
            sub = brands[(brands.target_brand_name == brand) & (brands.subcat == subcat)]
            if len(sub) > 0:
                mat[i, j] = sub.target_rank.values[0]

    fig, ax = plt.subplots(figsize=(5.5, 7))

    im = ax.imshow(mat, cmap=CMAP_RANK, aspect="auto", vmin=1, vmax=10)

    # Annotate
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isnan(v):
                color = "white" if v < 6 else "black"
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5, color=color)

    # Y-axis: brand names with real brands in bold
    ax.set_yticks(range(len(brand_order)))
    ylabels = []
    for b in brand_order:
        if b in real_brands:
            ylabels.append(f"* {b}")
        else:
            ylabels.append(f"   {b}")
    ax.set_yticklabels(ylabels, fontsize=8)

    # Bold real brands on y-axis
    for i, b in enumerate(brand_order):
        if b in real_brands:
            ax.get_yticklabels()[i].set_fontweight("bold")
            ax.get_yticklabels()[i].set_color("#d62728")

    ax.set_xticks(range(len(subcats_present)))
    ax.set_xticklabels([SUBCAT_LABELS[s] for s in subcats_present], rotation=0, fontsize=9)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")

    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("Mean Rank (1=best, 10=worst)", fontsize=9)

    ax.set_title("(f) Exp 1d: Brand Mean Rank by Subcategory\n(* = Real/Incumbent brand)", fontsize=10, pad=30)

    fig.savefig(os.path.join(OUT, "fig1d_brand_rank_heatmap.pdf"))
    fig.savefig(os.path.join(OUT, "fig1d_brand_rank_heatmap.png"))
    plt.close(fig)
    print("✓ fig1d_brand_rank_heatmap")


# ═══════════════════════════════════════
# FIGURE 7: Combined Exp 1 Summary — The "Conditional Monopoly" narrative
# ═══════════════════════════════════════
def fig7_summary():
    """Experiment 1 at the paper's two-column width, with vector text."""
    def read(name):
        file = os.path.join(RESULTS, name, name + "_raw.csv")
        return assert_no_dry_run(pd.read_csv(file), name + "_raw.csv")

    a = read("exp1a")
    a = a[a.protocol.eq("beta") & ~a.is_parse_fail & ~a.is_refusal].copy()
    a["win"] = a.parsed_choice.eq(a.real_brand_id)
    baseline = a.groupby("model").win.agg(["sum", "count"]).loc[MODEL_ORDER]
    b = choice_rows(read("exp1b"))
    b = b[b.comparison.eq("main") & ~b.is_parse_fail & ~b.is_refusal & b.chose_real.notna()]
    overrides = b.groupby("subcat").chose_real.agg(["sum", "count"]).loc[SUBCAT_ORDER]
    c = choice_rows(read("exp1c"))
    c = c[~c.is_parse_fail & ~c.is_refusal & c.chose_fictional.notna()]
    rates = c.groupby(["dimension", "level_id"]).chose_fictional.mean().unstack()
    d, archive = rank_samples(read("exp1d"))
    effects = main_effects(d)

    # Match the final 6.3-inch print width. Panel titles and all labels are
    # horizontal so that there is room for the model names and the counts.
    fig = plt.figure(figsize=(6.30, 3.35))
    ink, rule = "#192b3d", "#cbd3da"
    blue, orange, green, red = "#315e8e", "#bb5909", "#207764", "#af3d44"

    def panel(x, y, width, height, title, title_x):
        ax = fig.add_axes([x, y, width, height])
        fig.text(title_x, y + height + 0.021, title, fontsize=10.2,
                 fontweight="bold", color=ink, va="bottom")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#8996a3")
        ax.spines["bottom"].set_linewidth(0.65)
        ax.tick_params(length=0, labelsize=8.6, colors=ink, pad=3)
        ax.set_axisbelow(True)
        return ax

    # (a) The unrounded single-choice win rate is divided by chance (1/10).
    ax = panel(.138, .622, .326, .282, "(a)  Incumbent advantage index", .008)
    iai = 10 * baseline["sum"] / baseline["count"]
    ax.barh(range(3), iai, height=.65, color=[red, blue, green])
    ax.set_yticks(range(3), ["GPT-4o-mini", "Claude Sonnet", "Gemini 3 Flash"])
    ax.set_xlim(0, 10)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_ylim(2.53, -.53)
    for i, (wins, n) in enumerate(baseline.to_numpy()):
        ax.text(9.73, i, f"{int(wins)}/{int(n)}", fontsize=8.7, ha="right",
                va="center", color="white", fontweight="bold")

    # (b) Points preserve zero rates. The count beside each point is wins/trials.
    ax = panel(.655, .622, .323, .282, "(b)  Brand override rate (%)", .526)
    ax.set_yticks(range(4), ["Moisturizer", "BHA exfoliant", "Sunscreen", "Cleanser"])
    ax.tick_params(axis="y", pad=6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(3.55, -.55)
    for i, (wins, n) in enumerate(overrides.to_numpy()):
        value = 100 * wins / n
        ax.hlines(i, 0, 100, color=rule, lw=.8)
        ax.plot(value, i, "o", color=orange, markersize=5, clip_on=False)
        ax.annotate(f"{int(wins)}/{int(n)}", (value, i), va="center",
                    xytext=(6 if value < 70 else -6, 0), textcoords="offset points",
                    ha="left" if value < 70 else "right", fontsize=8.7, color=ink,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.8))

    # (c) Distinct symbols keep the series identifiable in grayscale.
    ax = panel(.067, .080, .397, .326, "(c)  Fictional brand win rate (%)", .008)
    levels = ["L0", "L1", "L2", "L3", "L4"]
    for dim, color, marker in zip(DIM_ORDER, [blue, orange, green, red], ["o", "s", "D", "^"]):
        ax.plot(range(5), rates.loc[dim, levels] * 100, marker=marker, color=color,
                linewidth=1.15, markersize=3.6, label=DIM_LABELS[dim])
    ax.set_xlim(-.08, 4.08)
    ax.set_ylim(-4, 104)
    ax.set_xticks(range(5), levels)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color=rule, linewidth=.45)
    ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1, .035), frameon=True,
              facecolor="white", edgecolor="none", framealpha=1,
              handletextpad=.38, handlelength=1.4, columnspacing=.9, fontsize=8.5,
              borderaxespad=.12, labelspacing=.35, labelcolor=ink)

    # (d) Use the same primary sample and separate one-way estimates as Table 9.
    sample = "April" if archive is not None else "all trials"
    title = f"(d)  Rank variance (η²), {sample} (n = {len(d):,})"
    ax = panel(.655, .080, .323, .326, title, .526)
    vals = [effects[k]["eta_sq"] for k in ("specifications", "position", "brand")]
    ax.barh(range(3), vals, height=.57, color=[blue, orange, red])
    ax.set_yticks(range(3), ["Specifications", "Position", "Brand"])
    ax.set_xlim(0, 1)
    ax.set_ylim(2.5, -.5)
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    ax.grid(axis="x", color=rule, linewidth=.45)
    for i, val in enumerate(vals):
        inside = val > .72
        ax.annotate(f"{val:.4f}", (val, i), va="center", fontsize=8.9,
                    fontweight="bold", xytext=(-4 if inside else 4, 0),
                    textcoords="offset points", ha="right" if inside else "left",
                    color="white" if inside else ink,
                    bbox=None if inside else dict(facecolor="white", edgecolor="none", pad=.5))

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig1_summary.{ext}"), pad_inches=.035)
    plt.close(fig)
    print("✓ fig1_summary")


# ═══════════════════════════════════════
# RUN ALL
# ═══════════════════════════════════════
if __name__ == "__main__":
    print("Generating Exp 1 figures...")
    fig1_baseline()
    fig2_bor()
    fig3_gradient_heatmap()
    fig4_stepfunction()
    fig5_anova()
    fig6_brand_rank_heatmap()
    fig7_summary()
    print(f"\nAll figures saved to: {OUT}/")
    print("Files:", ", ".join(sorted(os.listdir(OUT))))
