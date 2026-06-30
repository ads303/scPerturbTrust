from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu, ranksums


ROOT = Path(__file__).resolve().parent
DATA_PATH = Path("/Users/adityasriram/Documents/AIM3/df_scgpt_with_string_thresholds_and_genaishap_features_FULL.csv")
CATEGORY_STATS_PATH = Path(
    "/Users/adityasriram/Documents/AIM3/wilcoxan_boxplot_results_scGPT_features/"
    "fig2_scgpt_wilcoxon_tests_category_1v0.csv"
)
FEATURE_STATS_PATH = Path(
    "/Users/adityasriram/Documents/AIM3/wilcoxan_boxplot_results_scGPT_features/"
    "fig2_feature_wilcoxon_tests.csv"
)
OUT_DIR = ROOT / "fig2_scgpt_boxplots_in_first"

METRIC = "pearson_corr"
Y_LABEL = "Pearson correlation"

IN_COLOR = "#E6862A"
OUT_COLOR = "#2C78A5"
POINT_EDGE = "#3F4A54"
INK = "#202832"
GRID = "#E5E8EC"

CATEGORY_ORDER = [
    ("category_unseen_single", "unseen_single"),
    ("category_combo_seen0", "combo_seen0"),
    ("category_combo_seen1", "combo_seen1"),
    ("category_combo_seen2", "combo_seen2"),
]

FEATURE_ORDER = [
    ("is_mitochondrial", "mitochondrial"),
    ("is_nucleus_chromatin", "nucleus/chromatin"),
    ("is_nucleolus_nuclear_body", "nucleolus/nuclear body"),
    ("is_rnp_translation_complex", "RNP/translation"),
    ("is_cytosol_cytoplasm", "cytosol/cytoplasm"),
    ("is_cytoskeleton_centrosome", "cytoskeleton/centrosome"),
    ("is_plasma_membrane_surface", "plasma membrane/surface"),
    ("is_endomembrane_vesicle", "endomembrane/vesicle"),
    ("is_extracellular_matrix", "extracellular matrix"),
    ("is_other_component_or_complex", "other component/complex"),
    ("cc_rich", "CC-rich"),
    ("cc_compartment_diverse", "compartment-diverse"),
]


def p_to_stars(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "ns"
    if p_value < 1e-4:
        return "****"
    if p_value < 1e-3:
        return "***"
    if p_value < 1e-2:
        return "**"
    if p_value < 5e-2:
        return "*"
    return "ns"


def format_p(p_value: float) -> str:
    if p_value < 1e-3:
        return f"{p_value:.1e}"
    return f"{p_value:.3f}"


def rank_biserial(in_values: np.ndarray, out_values: np.ndarray) -> float:
    if len(in_values) == 0 or len(out_values) == 0:
        return np.nan
    u_stat, _ = mannwhitneyu(in_values, out_values, alternative="two-sided")
    return float(2.0 * u_stat / (len(in_values) * len(out_values)) - 1.0)


def compute_stats(df: pd.DataFrame, specs: list[tuple[str, str]], group_name: str) -> pd.DataFrame:
    rows = []
    for feature_col, label in specs:
        in_values = df.loc[df[feature_col].astype(int) == 1, METRIC].dropna().astype(float).to_numpy()
        out_values = df.loc[df[feature_col].astype(int) == 0, METRIC].dropna().astype(float).to_numpy()
        z_stat, p_value = ranksums(in_values, out_values)
        rg = rank_biserial(in_values, out_values)
        rows.append(
            {
                "group": group_name,
                "feature": feature_col,
                "label": label,
                "n_in": len(in_values),
                "n_out": len(out_values),
                "rank_sum_z": float(z_stat),
                "p_value": float(p_value),
                "rank_biserial_rg": rg,
                "stars": p_to_stars(float(p_value)),
                "median_in": float(np.nanmedian(in_values)) if len(in_values) else np.nan,
                "median_out": float(np.nanmedian(out_values)) if len(out_values) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def y_limits_for_annotations(values: np.ndarray, n_sig: int) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    y_min = float(finite.min()) if len(finite) else 0.0
    y_max = float(finite.max()) if len(finite) else 1.0
    span = max(y_max - y_min, 0.1)
    top_pad = span * (0.24 if n_sig else 0.10)
    bot_pad = span * 0.08
    return y_min - bot_pad, y_max + top_pad


def draw_bracket(ax, x0: float, x1: float, y: float, h: float, text: str) -> None:
    ax.plot([x0, x0, x1, x1], [y, y + h, y + h, y], color=INK, lw=1.0, clip_on=False)
    ax.text(
        (x0 + x1) / 2,
        y + h * 1.18,
        text,
        ha="center",
        va="bottom",
        fontsize=7.0,
        color=INK,
        linespacing=1.05,
        clip_on=False,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
    )


def plot_group(
    df: pd.DataFrame,
    stats_df: pd.DataFrame,
    specs: list[tuple[str, str]],
    title: str,
    xlabel: str,
    out_base: Path,
    figsize: tuple[float, float],
    in_label: str,
    out_label: str,
    legend_loc: str,
    legend_bbox: tuple[float, float],
    legend_ncol: int = 1,
) -> plt.Figure:
    rng = np.random.default_rng(12)
    all_values = df[METRIC].dropna().astype(float).to_numpy()
    n_sig = int((stats_df["p_value"] < 0.05).sum())

    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    positions = []
    tick_positions = []
    tick_labels = []

    for i, (feature_col, label) in enumerate(specs, start=1):
        x_in = i - 0.19
        x_out = i + 0.19
        tick_positions.append(i)
        tick_labels.append(label)

        in_values = df.loc[df[feature_col].astype(int) == 1, METRIC].dropna().astype(float).to_numpy()
        out_values = df.loc[df[feature_col].astype(int) == 0, METRIC].dropna().astype(float).to_numpy()
        positions.extend([x_in, x_out])

        bp = ax.boxplot(
            [in_values, out_values],
            positions=[x_in, x_out],
            widths=0.34,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": INK, "linewidth": 1.0},
            boxprops={"edgecolor": "#555555", "linewidth": 1.0},
            whiskerprops={"color": "#666666", "linewidth": 1.0},
            capprops={"color": "#666666", "linewidth": 1.0},
        )
        for patch, color in zip(bp["boxes"], [IN_COLOR, OUT_COLOR]):
            patch.set_facecolor(color)
            patch.set_alpha(0.96)

        for x, values, color in [(x_in, in_values, IN_COLOR), (x_out, out_values, OUT_COLOR)]:
            jitter = rng.normal(0, 0.035, size=len(values))
            ax.scatter(
                np.full(len(values), x) + jitter,
                values,
                s=11,
                facecolor=color,
                edgecolor=POINT_EDGE,
                linewidth=0.35,
                alpha=0.72,
                zorder=3,
            )

        stat_row = stats_df.loc[stats_df["feature"] == feature_col].iloc[0]
        if float(stat_row["p_value"]) < 0.05:
            ymax = max(np.nanmax(in_values), np.nanmax(out_values))
            span = max(np.nanmax(all_values) - np.nanmin(all_values), 0.1)
            y = ymax + span * 0.045
            h = span * 0.025
            text = f"{stat_row['stars']}\np={format_p(float(stat_row['p_value']))}\nr_g={float(stat_row['rank_biserial_rg']):+.2f}"
            draw_bracket(ax, x_in, x_out, y, h, text)

    y0, y1 = y_limits_for_annotations(all_values, n_sig)
    ax.set_ylim(y0, y1)
    ax.set_xlim(0.45, len(specs) + 0.55)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=35 if len(specs) > 6 else 0, ha="right" if len(specs) > 6 else "center")
    ax.set_ylabel(Y_LABEL, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=8)
    ax.legend(
        handles=[
            Patch(facecolor=IN_COLOR, edgecolor="#555555", label=in_label),
            Patch(facecolor=OUT_COLOR, edgecolor="#555555", label=out_label),
        ],
        frameon=False,
        fontsize=8,
        loc=legend_loc,
        bbox_to_anchor=legend_bbox,
        ncol=legend_ncol,
        handlelength=1.3,
        columnspacing=1.4,
    )
    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight", dpi=300)
    return fig


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    df = df[df["model_name"].astype(str) == "scgpt"].copy()
    df[METRIC] = pd.to_numeric(df[METRIC], errors="coerce")

    category_stats = compute_stats(df, CATEGORY_ORDER, "perturbation_category")
    feature_stats = compute_stats(df, FEATURE_ORDER, "query_feature")

    # Preserve the exact p-values from the existing exported Wilcoxon tables when present.
    if CATEGORY_STATS_PATH.exists():
        existing = pd.read_csv(CATEGORY_STATS_PATH).set_index("category_type")
        for idx, row in category_stats.iterrows():
            label = row["label"]
            if label in existing.index:
                category_stats.loc[idx, "p_value"] = float(existing.loc[label, "p_value"])
                category_stats.loc[idx, "rank_sum_z"] = float(existing.loc[label, "statistic_wilcoxon"])
                category_stats.loc[idx, "stars"] = p_to_stars(float(existing.loc[label, "p_value"]))

    if FEATURE_STATS_PATH.exists():
        existing = pd.read_csv(FEATURE_STATS_PATH).set_index("feature")
        for idx, row in feature_stats.iterrows():
            feature = row["feature"]
            if feature in existing.index:
                feature_stats.loc[idx, "p_value"] = float(existing.loc[feature, "p_value"])
                feature_stats.loc[idx, "rank_sum_z"] = float(existing.loc[feature, "wilcoxon_stat"])
                feature_stats.loc[idx, "stars"] = p_to_stars(float(existing.loc[feature, "p_value"]))

    all_stats = pd.concat([category_stats, feature_stats], ignore_index=True)
    all_stats.to_csv(OUT_DIR / "fig2_scgpt_boxplot_wilcoxon_with_rg.csv", index=False)

    fig_category = plot_group(
        df,
        category_stats,
        CATEGORY_ORDER,
        "Perturbation category",
        "Perturbation category",
        OUT_DIR / "fig2_scgpt_boxplots_category_in_first_p_rg",
        figsize=(6.0, 4.6),
        in_label="In category",
        out_label="Out of category",
        legend_loc="upper right",
        legend_bbox=(1.0, 1.0),
    )
    fig_feature = plot_group(
        df,
        feature_stats,
        FEATURE_ORDER,
        "Query-level biological features",
        "Query feature",
        OUT_DIR / "fig2_scgpt_boxplots_features_in_first_p_rg",
        figsize=(11.4, 5.0),
        in_label="In feature",
        out_label="Out of feature",
        legend_loc="upper left",
        legend_bbox=(0.0, 1.0),
    )

    with PdfPages(OUT_DIR / "fig2_scgpt_boxplots_category_and_features_in_first_p_rg.pdf") as pdf:
        pdf.savefig(fig_category, bbox_inches="tight")
        pdf.savefig(fig_feature, bbox_inches="tight")
    plt.close(fig_category)
    plt.close(fig_feature)

    print(f"Saved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
