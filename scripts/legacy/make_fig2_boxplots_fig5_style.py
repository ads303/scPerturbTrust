from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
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
HOUSEKEEPING_PATHS = [
    Path("/Users/adityasriram/Documents/AIM3/FIG1-2-3-AIM3-paper1/housekeeping_gene_symbols.csv"),
    Path("/Users/adityasriram/Documents/AIM3/FIG1-2-3-AIM3-paper1/FIG1_housekeeping_gene_symbols.csv"),
    Path("/Users/adityasriram/Documents/AIM3/housekeeping_gene_symbols.csv"),
]
OUT_DIR = ROOT / "fig2_scgpt_boxplots_fig5_style"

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

SELECTED_FEATURES = [
    ("cc_compartment_diverse", "compartment-diverse"),
    ("is_plasma_membrane_surface", "plasma membrane/surface"),
    ("is_cytosol_cytoplasm", "cytosol/cytoplasm"),
]

INK = "#111820"
TEXT = "#242C35"
MUTED = "#66717E"
RULE = "#B9C1CB"
LIGHT_RULE = "#E4E8ED"
IN_FILL = "#AFC9DC"
OUT_FILL = "#EAD9A9"
POINT = "#2E7EAF"
MEDIAN = "#C33A33"
GROUPED_BOX_WIDTH = 0.50
HOUSEKEEPING_BOX_WIDTH = 0.32


def apply_plot_style() -> None:
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.5,
            "axes.titlesize": 9.2,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.75,
        }
    )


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


def parse_perturbation_genes(pert: object) -> list[str]:
    if pd.isna(pert):
        return []
    return [
        g.strip()
        for g in str(pert).split("+")
        if g.strip() and g.strip().lower() != "ctrl"
    ]


def rank_biserial(in_values: np.ndarray, out_values: np.ndarray) -> float:
    if len(in_values) == 0 or len(out_values) == 0:
        return np.nan
    u_stat, _ = mannwhitneyu(in_values, out_values, alternative="two-sided")
    return float(2.0 * u_stat / (len(in_values) * len(out_values)) - 1.0)


def add_bracket(ax, x1: float, x2: float, y: float, h: float, text: str = "", fontsize: float = 7.6) -> None:
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.85, c=INK, clip_on=False)
    if not text:
        return
    ax.text(
        (x1 + x2) / 2,
        y + h,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color=INK,
        linespacing=1.05,
        clip_on=False,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 0.35},
    )


def boxplot_with_optional_gap(**kwargs):
    try:
        return sns.boxplot(gap=0.08, **kwargs)
    except (TypeError, AttributeError):
        return sns.boxplot(**kwargs)


def style_axis(ax) -> None:
    ax.grid(axis="y", color=LIGHT_RULE, linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(axis="both", colors=TEXT, width=0.65, length=3)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.title.set_color(INK)


def make_legend(ax, labels: tuple[str, str] = ("In", "Out")) -> None:
    ax.legend(
        handles=[
            Patch(facecolor=IN_FILL, edgecolor=INK, linewidth=0.65, label=labels[0]),
            Patch(facecolor=OUT_FILL, edgecolor=INK, linewidth=0.65, label=labels[1]),
        ],
        title="",
        frameon=False,
        loc="upper right",
        handlelength=1.1,
        borderaxespad=0.4,
    )


def load_df() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df[df["model_name"].astype(str) == "scgpt"].copy()
    df[METRIC] = pd.to_numeric(df[METRIC], errors="coerce")
    return df


def load_housekeeping_symbols() -> set[str]:
    hk_path = next((path for path in HOUSEKEEPING_PATHS if path.exists()), None)
    if hk_path is None:
        searched = "\n".join(str(path) for path in HOUSEKEEPING_PATHS)
        raise FileNotFoundError(f"Could not find housekeeping gene-symbol file. Searched:\n{searched}")
    hk = pd.read_csv(hk_path)
    gene_col = "gene_symbol" if "gene_symbol" in hk.columns else hk.columns[0]
    return set(hk[gene_col].astype(str).str.strip())


def compute_binary_stats(
    df: pd.DataFrame,
    specs: list[tuple[str, str]],
    group_name: str,
    existing_stats_path: Path | None = None,
) -> pd.DataFrame:
    rows = []
    for feature_col, label in specs:
        in_values = df.loc[df[feature_col].astype(int) == 1, METRIC].dropna().astype(float).to_numpy()
        out_values = df.loc[df[feature_col].astype(int) == 0, METRIC].dropna().astype(float).to_numpy()
        z_stat, p_value = ranksums(in_values, out_values)
        rows.append(
            {
                "group": group_name,
                "feature": feature_col,
                "label": label,
                "n_in": len(in_values),
                "n_out": len(out_values),
                "rank_sum_z": float(z_stat),
                "p_value": float(p_value),
                "rank_biserial_rg": rank_biserial(in_values, out_values),
                "stars": p_to_stars(float(p_value)),
                "median_in": float(np.nanmedian(in_values)) if len(in_values) else np.nan,
                "median_out": float(np.nanmedian(out_values)) if len(out_values) else np.nan,
            }
        )

    stats = pd.DataFrame(rows)
    if existing_stats_path is None or not existing_stats_path.exists():
        return stats

    existing = pd.read_csv(existing_stats_path)
    if group_name == "perturbation_category":
        existing = existing.set_index("category_type")
        for idx, row in stats.iterrows():
            label = row["label"]
            if label in existing.index:
                p_value = float(existing.loc[label, "p_value"])
                stats.loc[idx, "p_value"] = p_value
                stats.loc[idx, "rank_sum_z"] = float(existing.loc[label, "statistic_wilcoxon"])
                stats.loc[idx, "stars"] = p_to_stars(p_value)
    else:
        existing = existing.set_index("feature")
        for idx, row in stats.iterrows():
            feature = row["feature"]
            if feature in existing.index:
                p_value = float(existing.loc[feature, "p_value"])
                stats.loc[idx, "p_value"] = p_value
                stats.loc[idx, "rank_sum_z"] = float(existing.loc[feature, "wilcoxon_stat"])
                stats.loc[idx, "stars"] = p_to_stars(p_value)
    return stats


def draw_grouped_boxplot(
    plot_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    x_col: str,
    order: list[str],
    title: str,
    xlabel: str,
    out_base: Path,
    figsize: tuple[float, float],
) -> None:
    apply_plot_style()
    hue_order = ["In", "Out"]
    box_palette = {"In": IN_FILL, "Out": OUT_FILL}
    point_palette = {"In": POINT, "Out": POINT}

    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    boxplot_with_optional_gap(
        data=plot_df,
        x=x_col,
        y=METRIC,
        hue="membership",
        order=order,
        hue_order=hue_order,
        palette=box_palette,
        width=GROUPED_BOX_WIDTH,
        dodge=True,
        showfliers=False,
        boxprops={"edgecolor": INK, "linewidth": 0.75, "zorder": 2},
        whiskerprops={"color": INK, "linewidth": 0.65},
        capprops={"color": INK, "linewidth": 0.65},
        medianprops={"color": MEDIAN, "linewidth": 0.95},
        ax=ax,
    )
    sns.stripplot(
        data=plot_df,
        x=x_col,
        y=METRIC,
        hue="membership",
        order=order,
        hue_order=hue_order,
        palette=point_palette,
        dodge=True,
        jitter=0.18,
        alpha=0.62,
        size=3.0,
        linewidth=0.2,
        edgecolor="white",
        ax=ax,
        zorder=10,
    )

    ax.set_title(title, pad=7, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Pearson correlation")
    make_legend(ax)

    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    x_offset = GROUPED_BOX_WIDTH / 4

    for i, label in enumerate(order):
        row = stats_df[stats_df["label"] == label].iloc[0]
        sub = plot_df[plot_df[x_col] == label][METRIC].dropna().astype(float)
        y = (float(sub.max()) if len(sub) else y_max) + 0.045 * y_range
        h = 0.02 * y_range
        text = f"{row['stars']}\np={format_p(float(row['p_value']))}\nrg={float(row['rank_biserial_rg']):+.2f}"
        add_bracket(ax, i - x_offset, i + x_offset, y, h)
        # Draw the text separately after the bracket so the vertical placement matches the older panels.
        ax.text(
            i,
            y + h,
            text,
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=INK,
            linespacing=1.05,
            clip_on=False,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 0.3},
        )

    ax.set_ylim(y_min, y_max + 0.22 * y_range)
    for i, label in enumerate(order):
        row = stats_df[stats_df["label"] == label].iloc[0]
        ax.text(
            i - x_offset,
            -0.135,
            f"n={int(row['n_in'])}",
            ha="center",
            va="top",
            transform=ax.get_xaxis_transform(),
            fontsize=7.3,
            color=INK,
            clip_on=False,
        )
        ax.text(
            i + x_offset,
            -0.135,
            f"n={int(row['n_out'])}",
            ha="center",
            va="top",
            transform=ax.get_xaxis_transform(),
            fontsize=7.3,
            color=INK,
            clip_on=False,
        )

    style_axis(ax)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_category(df: pd.DataFrame) -> pd.DataFrame:
    for col in CATEGORY_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    stats = compute_binary_stats(
        df,
        [(col, CATEGORY_LABEL_MAP[col]) for col in CATEGORY_COLS],
        "perturbation_category",
        CATEGORY_STATS_PATH,
    )
    plot_rows = []
    for col in CATEGORY_COLS:
        label = CATEGORY_LABEL_MAP[col]
        in_values = df.loc[df[col] == 1, METRIC].dropna().astype(float)
        out_values = df.loc[df[col] == 0, METRIC].dropna().astype(float)
        plot_rows.extend({"category": label, "membership": "In", METRIC: value} for value in in_values)
        plot_rows.extend({"category": label, "membership": "Out", METRIC: value} for value in out_values)
    plot_df = pd.DataFrame(plot_rows)
    draw_grouped_boxplot(
        plot_df,
        stats,
        x_col="category",
        order=CATEGORY_ORDER,
        title="scGPT Pearson correlation by perturbation category membership",
        xlabel="Perturbation category",
        out_base=OUT_DIR / "fig2_scgpt_category_boxplots_fig5_style",
        figsize=(8.7, 5.6),
    )
    return stats


def plot_selected_features(df: pd.DataFrame) -> pd.DataFrame:
    for feature, _ in SELECTED_FEATURES:
        df[feature] = pd.to_numeric(df[feature], errors="coerce").fillna(0).astype(int)

    stats = compute_binary_stats(df, SELECTED_FEATURES, "selected_query_feature", FEATURE_STATS_PATH)
    feature_order = [label for _, label in SELECTED_FEATURES]
    plot_rows = []
    for feature, label in SELECTED_FEATURES:
        in_values = df.loc[df[feature] == 1, METRIC].dropna().astype(float)
        out_values = df.loc[df[feature] == 0, METRIC].dropna().astype(float)
        plot_rows.extend({"feature": label, "membership": "In", METRIC: value} for value in in_values)
        plot_rows.extend({"feature": label, "membership": "Out", METRIC: value} for value in out_values)
    plot_df = pd.DataFrame(plot_rows)
    draw_grouped_boxplot(
        plot_df,
        stats,
        x_col="feature",
        order=feature_order,
        title="scGPT Pearson correlation by selected query feature membership",
        xlabel="",
        out_base=OUT_DIR / "fig2_selected_scgpt_feature_boxplots_fig5_style",
        figsize=(7.8, 5.6),
    )
    return stats


def plot_housekeeping(df: pd.DataFrame) -> pd.DataFrame:
    apply_plot_style()
    housekeeping_set = load_housekeeping_symbols()
    df = df.copy()
    df["perturbed_genes"] = df["perturbation"].apply(parse_perturbation_genes)
    df["is_housekeeping"] = df["perturbed_genes"].apply(lambda genes: int(any(g in housekeeping_set for g in genes)))
    df["membership"] = df["is_housekeeping"].map({1: "In", 0: "Out"})
    order = ["In", "Out"]

    in_values = df.loc[df["is_housekeeping"] == 1, METRIC].dropna().astype(float).to_numpy()
    out_values = df.loc[df["is_housekeeping"] == 0, METRIC].dropna().astype(float).to_numpy()
    z_stat, p_value = ranksums(in_values, out_values)
    rg = rank_biserial(in_values, out_values)
    stats = pd.DataFrame(
        [
            {
                "group": "housekeeping",
                "feature": "is_housekeeping",
                "label": "housekeeping genes",
                "n_in": len(in_values),
                "n_out": len(out_values),
                "rank_sum_z": float(z_stat),
                "p_value": float(p_value),
                "rank_biserial_rg": rg,
                "stars": p_to_stars(float(p_value)),
                "median_in": float(np.nanmedian(in_values)),
                "median_out": float(np.nanmedian(out_values)),
            }
        ]
    )

    fig, ax = plt.subplots(figsize=(4.3, 5.6), dpi=300)
    sns.boxplot(
        data=df,
        x="membership",
        y=METRIC,
        order=order,
        palette={"In": IN_FILL, "Out": OUT_FILL},
        width=HOUSEKEEPING_BOX_WIDTH,
        showfliers=False,
        boxprops={"edgecolor": INK, "linewidth": 0.75, "zorder": 2},
        whiskerprops={"color": INK, "linewidth": 0.65},
        capprops={"color": INK, "linewidth": 0.65},
        medianprops={"color": MEDIAN, "linewidth": 0.95},
        ax=ax,
    )
    sns.stripplot(
        data=df,
        x="membership",
        y=METRIC,
        order=order,
        color=POINT,
        jitter=0.16,
        size=3.0,
        alpha=0.62,
        linewidth=0.2,
        edgecolor="white",
        ax=ax,
        zorder=10,
    )

    ax.set_title("scGPT Pearson correlation by housekeeping-gene membership", pad=7, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Pearson correlation")

    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    y = max(float(np.nanmax(in_values)), float(np.nanmax(out_values))) + 0.045 * y_range
    h = 0.02 * y_range
    text = f"{p_to_stars(float(p_value))}\np={format_p(float(p_value))}\nrg={rg:+.2f}"
    add_bracket(ax, 0, 1, y, h, text, fontsize=7.4)
    ax.set_ylim(y_min, y_max + 0.22 * y_range)

    ax.text(0, -0.135, f"n={len(in_values)}", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=7.3, color=INK, clip_on=False)
    ax.text(1, -0.135, f"n={len(out_values)}", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=7.3, color=INK, clip_on=False)

    style_axis(ax)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.18)
    fig.savefig(OUT_DIR / "fig2_scgpt_housekeeping_boxplot_fig5_style.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_scgpt_housekeeping_boxplot_fig5_style.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return stats


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    df = load_df()
    category_stats = plot_category(df.copy())
    selected_stats = plot_selected_features(df.copy())
    housekeeping_stats = plot_housekeeping(df.copy())
    pd.concat([category_stats, selected_stats, housekeeping_stats], ignore_index=True).to_csv(
        OUT_DIR / "fig2_scgpt_boxplots_fig5_style_stats.csv",
        index=False,
    )
    print(f"Saved Fig5-styled Fig2 boxplots to: {OUT_DIR}")


if __name__ == "__main__":
    main()
