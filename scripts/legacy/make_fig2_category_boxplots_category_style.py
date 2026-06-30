from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, ranksums


ROOT = Path(__file__).resolve().parent
DATA_PATH = Path("/Users/adityasriram/Documents/AIM3/df_scgpt_with_string_thresholds_and_genaishap_features_FULL.csv")
CATEGORY_STATS_PATH = Path(
    "/Users/adityasriram/Documents/AIM3/wilcoxan_boxplot_results_scGPT_features/"
    "fig2_scgpt_wilcoxon_tests_category_1v0.csv"
)
OUT_DIR = ROOT / "fig2_category_boxplots_category_style"

METRIC = "pearson_corr"

CATEGORY_COLS = [
    "category_unseen_single",
    "category_combo_seen0",
    "category_combo_seen1",
    "category_combo_seen2",
]
CATEGORY_LABEL_MAP = {
    "category_unseen_single": "unseen_single",
    "category_combo_seen0": "combo_seen0",
    "category_combo_seen1": "combo_seen1",
    "category_combo_seen2": "combo_seen2",
}
CATEGORY_ORDER = ["unseen_single", "combo_seen0", "combo_seen1", "combo_seen2"]


def p_to_stars(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "ns"


def format_p(p: float) -> str:
    if p < 1e-3:
        return f"{p:.1e}"
    return f"{p:.3f}"


def rank_biserial(in_values: np.ndarray, out_values: np.ndarray) -> float:
    if len(in_values) == 0 or len(out_values) == 0:
        return np.nan
    u_stat, _ = mannwhitneyu(in_values, out_values, alternative="two-sided")
    return float(2.0 * u_stat / (len(in_values) * len(out_values)) - 1.0)


def add_bracket(ax, x1: float, x2: float, y: float, h: float, text: str, fontsize: float = 10.5) -> None:
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.4, c="black", clip_on=False)
    ax.text(
        (x1 + x2) / 2,
        y + h,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        linespacing=1.05,
        clip_on=False,
    )


def boxplot_with_optional_gap(**kwargs):
    try:
        return sns.boxplot(gap=0.08, **kwargs)
    except (TypeError, AttributeError):
        return sns.boxplot(**kwargs)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df = df[df["model_name"].astype(str) == "scgpt"].copy()
    df[METRIC] = pd.to_numeric(df[METRIC], errors="coerce")
    for col in CATEGORY_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    existing_stats = pd.read_csv(CATEGORY_STATS_PATH).set_index("category_type") if CATEGORY_STATS_PATH.exists() else None

    plot_rows = []
    stats_rows = []
    for category_col in CATEGORY_COLS:
        label = CATEGORY_LABEL_MAP[category_col]
        in_values = df.loc[df[category_col] == 1, METRIC].dropna().astype(float).to_numpy()
        out_values = df.loc[df[category_col] == 0, METRIC].dropna().astype(float).to_numpy()
        z_stat, p_value = ranksums(in_values, out_values)
        if existing_stats is not None and label in existing_stats.index:
            p_value = float(existing_stats.loc[label, "p_value"])
            z_stat = float(existing_stats.loc[label, "statistic_wilcoxon"])
        rg = rank_biserial(in_values, out_values)
        stars = p_to_stars(float(p_value))

        stats_rows.append(
            {
                "category": label,
                "category_col": category_col,
                "n_in": len(in_values),
                "n_out": len(out_values),
                "rank_sum_z": z_stat,
                "p_value": p_value,
                "rank_biserial_rg": rg,
                "stars": stars,
                "median_in": float(np.nanmedian(in_values)),
                "median_out": float(np.nanmedian(out_values)),
            }
        )

        for value in in_values:
            plot_rows.append({"category": label, "membership": "In", METRIC: value})
        for value in out_values:
            plot_rows.append({"category": label, "membership": "Out", METRIC: value})

    plot_df = pd.DataFrame(plot_rows)
    stats_df = pd.DataFrame(stats_rows)

    sns.set(style="ticks", context="notebook")
    default_colors = sns.color_palette(n_colors=2)
    # Match the selected-feature combined plot: In is default orange, Out is default blue.
    palette = {"In": default_colors[1], "Out": default_colors[0]}
    hue_order = ["In", "Out"]

    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)

    boxplot_with_optional_gap(
        data=plot_df,
        x="category",
        y=METRIC,
        hue="membership",
        order=CATEGORY_ORDER,
        hue_order=hue_order,
        palette=palette,
        width=0.65,
        dodge=True,
        showfliers=False,
        boxprops={"zorder": 2},
        medianprops={"color": "black"},
        ax=ax,
    )

    sns.stripplot(
        data=plot_df,
        x="category",
        y=METRIC,
        hue="membership",
        order=CATEGORY_ORDER,
        hue_order=hue_order,
        palette=palette,
        dodge=True,
        jitter=0.18,
        alpha=0.55,
        size=4,
        linewidth=0.5,
        edgecolor="black",
        ax=ax,
        zorder=10,
    )

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], title="")

    ax.set_title("scGPT Pearson correlation by perturbation category membership")
    ax.set_xlabel("Perturbation category")
    ax.set_ylabel("Pearson correlation")

    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    x_offset = 0.65 / 4

    for i, category in enumerate(CATEGORY_ORDER):
        row = stats_df[stats_df["category"] == category].iloc[0]
        sub = plot_df[plot_df["category"] == category][METRIC].dropna().astype(float)
        y = (float(sub.max()) if len(sub) else y_max) + 0.045 * y_range
        h = 0.02 * y_range
        text = f"{row['stars']}\np={format_p(float(row['p_value']))}\nrg={float(row['rank_biserial_rg']):+.2f}"
        add_bracket(ax, i - x_offset, i + x_offset, y, h, text, fontsize=10.5)

    ax.set_ylim(y_min, y_max + 0.22 * y_range)

    for i, category in enumerate(CATEGORY_ORDER):
        row = stats_df[stats_df["category"] == category].iloc[0]
        ax.text(
            i - x_offset,
            -0.135,
            f"n={int(row['n_in'])}",
            ha="center",
            va="top",
            transform=ax.get_xaxis_transform(),
            fontsize=9.5,
            clip_on=False,
        )
        ax.text(
            i + x_offset,
            -0.135,
            f"n={int(row['n_out'])}",
            ha="center",
            va="top",
            transform=ax.get_xaxis_transform(),
            fontsize=9.5,
            clip_on=False,
        )

    sns.despine(ax=ax)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)

    fig.savefig(OUT_DIR / "fig2_scgpt_category_boxplots_category_style.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_scgpt_category_boxplots_category_style.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    stats_df.to_csv(OUT_DIR / "fig2_scgpt_category_boxplot_stats_category_style.csv", index=False)
    print(f"Saved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
