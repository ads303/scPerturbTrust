from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, ranksums


ROOT = Path(__file__).resolve().parent
DATA_PATH = Path("/Users/adityasriram/Documents/AIM3/df_scgpt_with_string_thresholds_and_genaishap_features_FULL.csv")
FEATURE_STATS_PATH = Path(
    "/Users/adityasriram/Documents/AIM3/wilcoxan_boxplot_results_scGPT_features/"
    "fig2_feature_wilcoxon_tests.csv"
)
OUT_DIR = ROOT / "fig2_selected_feature_boxplots_default_style"

METRIC = "pearson_corr"

FEATURES = [
    ("cc_compartment_diverse", "compartment-diverse"),
    ("is_plasma_membrane_surface", "plasma membrane/surface"),
    ("is_cytosol_cytoplasm", "cytosol/cytoplasm"),
]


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


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df = df[df["model_name"].astype(str) == "scgpt"].copy()
    df[METRIC] = pd.to_numeric(df[METRIC], errors="coerce")
    for feature, _ in FEATURES:
        df[feature] = pd.to_numeric(df[feature], errors="coerce").fillna(0).astype(int)

    existing_stats = pd.read_csv(FEATURE_STATS_PATH).set_index("feature") if FEATURE_STATS_PATH.exists() else None

    stats_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=300)

    for ax, (feature, label) in zip(axes, FEATURES):
        tmp = df.copy()
        in_values = tmp.loc[tmp[feature] == 1, METRIC].dropna().astype(float).to_numpy()
        out_values = tmp.loc[tmp[feature] == 0, METRIC].dropna().astype(float).to_numpy()

        z_stat, p_value = ranksums(in_values, out_values)
        if existing_stats is not None and feature in existing_stats.index:
            p_value = float(existing_stats.loc[feature, "p_value"])
            z_stat = float(existing_stats.loc[feature, "wilcoxon_stat"])
        rg = rank_biserial(in_values, out_values)
        stars = p_to_stars(p_value)

        in_label = f"In\n(n={len(in_values)})"
        out_label = f"Out\n(n={len(out_values)})"
        tmp["feature_label"] = tmp[feature].map({1: in_label, 0: out_label})
        order = [in_label, out_label]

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

        ax.set_title(f"scGPT Pearson correlation vs\n{label} localization/annotation", fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("Pearson correlation" if ax is axes[0] else "")

        y_min, y_max = ax.get_ylim()
        y_range = y_max - y_min
        y = max(float(np.nanmax(in_values)), float(np.nanmax(out_values))) + 0.04 * y_range
        h = 0.02 * y_range
        text = f"{stars}\np={format_p(float(p_value))}\nrg={rg:+.2f}"
        add_bracket(ax, 0, 1, y, h, text, fontsize=10.5)
        ax.set_ylim(y_min, y_max + 0.18 * y_range)
        sns.despine(ax=ax)

        stats_rows.append(
            {
                "feature": feature,
                "label": label,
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

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig2_selected_scgpt_feature_boxplots_default_style.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_selected_scgpt_feature_boxplots_default_style.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(stats_rows).to_csv(
        OUT_DIR / "fig2_selected_scgpt_feature_boxplot_stats.csv",
        index=False,
    )
    print(f"Saved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
