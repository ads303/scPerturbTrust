from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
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
OUT_DIR = ROOT / "fig2_scgpt_boxplots_in_first_default_style"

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

FEATURES = [
    "cc_rich",
    "cc_compartment_diverse",
    "is_mitochondrial",
    "is_nucleus_chromatin",
    "is_nucleolus_nuclear_body",
    "is_rnp_translation_complex",
    "is_cytosol_cytoplasm",
    "is_cytoskeleton_centrosome",
    "is_plasma_membrane_surface",
    "is_endomembrane_vesicle",
    "is_extracellular_matrix",
    "is_other_component_or_complex",
]
PRETTY_MAP = {
    "cc_rich": "CC-rich",
    "cc_compartment_diverse": "compartment-diverse",
    "is_mitochondrial": "mitochondrial",
    "is_nucleus_chromatin": "nucleus/chromatin",
    "is_nucleolus_nuclear_body": "nucleolus/nuclear body",
    "is_rnp_translation_complex": "RNP/translation complex",
    "is_cytosol_cytoplasm": "cytosol/cytoplasm",
    "is_cytoskeleton_centrosome": "cytoskeleton/centrosome",
    "is_plasma_membrane_surface": "plasma membrane/surface",
    "is_endomembrane_vesicle": "endomembrane/vesicle",
    "is_extracellular_matrix": "extracellular matrix",
    "is_other_component_or_complex": "other component/complex",
}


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


def add_bracket(ax, x1: float, x2: float, y: float, h: float, text: str, fontsize: float = 11) -> None:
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


def compute_stats_for_binary_feature(df: pd.DataFrame, feature: str, label: str, group: str) -> dict:
    in_values = df.loc[df[feature].astype(int) == 1, METRIC].dropna().astype(float).to_numpy()
    out_values = df.loc[df[feature].astype(int) == 0, METRIC].dropna().astype(float).to_numpy()
    z_stat, p_value = ranksums(in_values, out_values)
    return {
        "group": group,
        "feature": feature,
        "label": label,
        "n_in": len(in_values),
        "n_out": len(out_values),
        "rank_sum_z": float(z_stat),
        "p_value": float(p_value),
        "rank_biserial_rg": rank_biserial(in_values, out_values),
        "stars": p_to_stars(float(p_value)),
    }


def load_df() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df[df["model_name"].astype(str) == "scgpt"].copy()
    df[METRIC] = pd.to_numeric(df[METRIC], errors="coerce")
    for col in CATEGORY_COLS + FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    return df


def build_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in CATEGORY_COLS:
        rows.append(compute_stats_for_binary_feature(df, col, CATEGORY_LABEL_MAP[col], "perturbation_category"))
    for col in FEATURES:
        rows.append(compute_stats_for_binary_feature(df, col, PRETTY_MAP[col], "query_feature"))

    stats = pd.DataFrame(rows)

    if CATEGORY_STATS_PATH.exists():
        existing = pd.read_csv(CATEGORY_STATS_PATH).set_index("category_type")
        for idx, row in stats[stats["group"] == "perturbation_category"].iterrows():
            label = row["label"]
            if label in existing.index:
                p = float(existing.loc[label, "p_value"])
                stats.loc[idx, "p_value"] = p
                stats.loc[idx, "rank_sum_z"] = float(existing.loc[label, "statistic_wilcoxon"])
                stats.loc[idx, "stars"] = p_to_stars(p)

    if FEATURE_STATS_PATH.exists():
        existing = pd.read_csv(FEATURE_STATS_PATH).set_index("feature")
        for idx, row in stats[stats["group"] == "query_feature"].iterrows():
            feature = row["feature"]
            if feature in existing.index:
                p = float(existing.loc[feature, "p_value"])
                stats.loc[idx, "p_value"] = p
                stats.loc[idx, "rank_sum_z"] = float(existing.loc[feature, "wilcoxon_stat"])
                stats.loc[idx, "stars"] = p_to_stars(p)

    return stats


def plot_category(df: pd.DataFrame, stats: pd.DataFrame) -> plt.Figure:
    df_long = df.melt(
        id_vars=["perturbation", METRIC],
        value_vars=CATEGORY_COLS,
        var_name="category_type",
        value_name="in_category",
    )
    df_long["category_type"] = df_long["category_type"].map(CATEGORY_LABEL_MAP).fillna(df_long["category_type"])
    df_long["in_category"] = df_long["in_category"].astype(int)

    hue_order = [1, 0]
    # Keep the original Python default blue/orange mapping: 0=blue, 1=orange.
    default_colors = sns.color_palette(n_colors=2)
    palette = {0: default_colors[0], 1: default_colors[1]}

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    boxplot_with_optional_gap(
        data=df_long,
        x="category_type",
        y=METRIC,
        hue="in_category",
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
        data=df_long,
        x="category_type",
        y=METRIC,
        hue="in_category",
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
    ax.legend(handles[:2], labels[:2], title="in_category (1/0)")

    ax.set_title("scGPT: Pearson correlation by perturbation category membership")
    ax.set_xlabel("Perturbation category")
    ax.set_ylabel("Pearson correlation")

    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    x_offset = 0.65 / 4
    for i, cat in enumerate(CATEGORY_ORDER):
        row = stats[(stats["group"] == "perturbation_category") & (stats["label"] == cat)].iloc[0]
        if float(row["p_value"]) >= 0.05:
            continue
        sub_cat = df_long[df_long["category_type"] == cat][METRIC].dropna().astype(float)
        y = (float(sub_cat.max()) if len(sub_cat) else y_max) + 0.04 * y_range
        h = 0.02 * y_range
        text = f"{row['stars']}\np={format_p(float(row['p_value']))}\nr_g={float(row['rank_biserial_rg']):+.2f}"
        add_bracket(ax, i - x_offset, i + x_offset, y, h, text, fontsize=11)

    ax.set_ylim(y_min, y_max + 0.20 * y_range)
    fig.tight_layout()
    sns.despine(ax=ax)
    return fig


def plot_features_grid(df: pd.DataFrame, stats: pd.DataFrame) -> plt.Figure:
    ncols = 4
    nrows = int(np.ceil(len(FEATURES) / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols * 5.5, nrows * 6))
    axes = axes.flatten()

    for i, feat in enumerate(FEATURES):
        ax = axes[i]
        tmp = df.copy()
        label1 = PRETTY_MAP.get(feat, feat)
        tmp["feature_label"] = tmp[feat].map({1: label1, 0: f"not_{label1}"})
        order = [label1, f"not_{label1}"]

        in_values = tmp.loc[tmp[feat] == 1, METRIC].dropna().astype(float).to_numpy()
        out_values = tmp.loc[tmp[feat] == 0, METRIC].dropna().astype(float).to_numpy()
        row = stats[(stats["group"] == "query_feature") & (stats["feature"] == feat)].iloc[0]

        sns.boxplot(
            data=tmp,
            x="feature_label",
            y=METRIC,
            order=order,
            width=0.42,
            color="steelblue",
            showfliers=False,
            boxprops={"zorder": 2},
            medianprops={"color": "black"},
            ax=ax,
        )

        sns.stripplot(
            data=tmp,
            x="feature_label",
            y=METRIC,
            order=order,
            jitter=0.16,
            size=4,
            alpha=0.6,
            color="steelblue",
            linewidth=0.5,
            edgecolor="black",
            ax=ax,
            zorder=10,
        )

        ax.set_title(f"scGPT Pearson correlation vs\n{label1} localization/annotation", fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("Pearson correlation" if i % ncols == 0 else "")

        y_min, y_max = ax.get_ylim()
        y_range = y_max - y_min
        if float(row["p_value"]) < 0.05 and len(in_values) and len(out_values):
            y = max(float(np.nanmax(in_values)), float(np.nanmax(out_values))) + 0.04 * y_range
            h = 0.02 * y_range
            text = f"{row['stars']}\np={format_p(float(row['p_value']))}\nr_g={float(row['rank_biserial_rg']):+.2f}"
            add_bracket(ax, 0, 1, y, h, text, fontsize=10)

        ax.set_ylim(y_min, y_max + 0.18 * y_range)
        sns.despine(ax=ax)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    return fig


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    df = load_df()
    stats = build_stats(df)
    stats.to_csv(OUT_DIR / "fig2_scgpt_boxplot_wilcoxon_with_rg_default_style.csv", index=False)

    category_fig = plot_category(df, stats)
    features_fig = plot_features_grid(df, stats)

    category_fig.savefig(OUT_DIR / "fig2_scgpt_boxplots_category_in_first_default_style.pdf", bbox_inches="tight")
    category_fig.savefig(OUT_DIR / "fig2_scgpt_boxplots_category_in_first_default_style.png", dpi=300, bbox_inches="tight")
    features_fig.savefig(OUT_DIR / "fig2_scgpt_boxplots_features_in_first_default_style.pdf", bbox_inches="tight")
    features_fig.savefig(OUT_DIR / "fig2_scgpt_boxplots_features_in_first_default_style.png", dpi=300, bbox_inches="tight")
    with PdfPages(OUT_DIR / "fig2_scgpt_boxplots_category_and_features_in_first_default_style.pdf") as pdf:
        pdf.savefig(category_fig, bbox_inches="tight")
        pdf.savefig(features_fig, bbox_inches="tight")

    plt.close(category_fig)
    plt.close(features_fig)
    print(f"Saved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
