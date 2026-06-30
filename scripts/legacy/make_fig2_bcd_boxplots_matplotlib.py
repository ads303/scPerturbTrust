from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu


AIM3 = Path("/Users/adityasriram/Documents/AIM3")
METRICS = AIM3 / "perturbations+metrics_scgpt.csv"
FEATURES = AIM3 / "perturbations+features_scgpt.csv"
HOUSEKEEPING = AIM3 / "FIG1-2-3-AIM3-paper1" / "FIG1_housekeeping_matched_perturbations.csv"
WILCOX_DIR = AIM3 / "wilcoxan_boxplot_results_scGPT_features"
CATEGORY_TESTS = WILCOX_DIR / "fig2_scgpt_wilcoxon_tests_category_1v0.csv"
FEATURE_TESTS = WILCOX_DIR / "fig2_feature_wilcoxon_tests.csv"

OUT = Path("/Users/adityasriram/Downloads/6-2-26-Fig2_BCD_boxplots_clean.pdf")
STATS_OUT = Path("/Users/adityasriram/Downloads/6-2-26-Fig2_BCD_boxplots_clean_stats.csv")
PREVIEW_OUT = Path("/private/tmp/6-2-26-Fig2_BCD_boxplots_clean_preview.png")


IN_COLOR = "#B9D4E5"
OUT_COLOR = "#EAD9A8"
POINT_COLOR = "#2C7FB8"
EDGE = "#4A4A4A"
MEDIAN = "#E74C3C"


def rank_biserial(in_vals: np.ndarray, out_vals: np.ndarray) -> float:
    """Rank-biserial correlation for In versus Out from Mann-Whitney U."""
    u = mannwhitneyu(in_vals, out_vals, alternative="two-sided", method="asymptotic").statistic
    return 2 * u / (len(in_vals) * len(out_vals)) - 1


def p_text(p: float) -> str:
    if p < 0.001:
        return "p<0.001"
    return f"p={p:.3f}"


def p_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def load_data() -> pd.DataFrame:
    metrics = pd.read_csv(METRICS)
    features = pd.read_csv(FEATURES)
    df = metrics.merge(
        features.drop(columns=["user_input", "model_name", "category", "n_genes", "query_token"], errors="ignore"),
        on="perturbation",
        how="left",
    )
    housekeeping = pd.read_csv(HOUSEKEEPING)
    hk_set = set(housekeeping["perturbation"].astype(str))
    df["is_housekeeping_gene"] = df["perturbation"].astype(str).isin(hk_set).astype(int)
    return df


def make_rows(df: pd.DataFrame, specs, p_lookup: dict[str, float] | None = None, gap: float = 0.72):
    rows = []
    for i, (col, label) in enumerate(specs):
        in_vals = df.loc[df[col].astype(int) == 1, "pearson_corr"].dropna().to_numpy(float)
        out_vals = df.loc[df[col].astype(int) == 0, "pearson_corr"].dropna().to_numpy(float)
        p = mannwhitneyu(in_vals, out_vals, alternative="two-sided", method="asymptotic").pvalue
        if p_lookup and col in p_lookup:
            p = p_lookup[col]
        rows.append(
            {
                "col": col,
                "label": label,
                "pos": i * gap,
                "in": in_vals,
                "out": out_vals,
                "p": float(p),
                "rg": float(rank_biserial(in_vals, out_vals)),
            }
        )
    return rows


def draw_grouped_boxplot(ax, rows, title, xlabel="", xlabel_y=-0.285, n_y=-0.435):
    offset = 0.115
    box_width = 0.18
    rng = np.random.default_rng(17)

    ax.set_title(title, fontsize=9.8, fontweight="bold", pad=12, linespacing=1.05)
    ax.set_ylim(-0.42, 1.38)
    ax.set_yticks(np.arange(-0.4, 1.21, 0.2))
    ax.set_ylabel("Pearson correlation", fontsize=10.5, labelpad=2)
    ax.set_xlabel("")
    ax.grid(axis="y", color="#E4E4E4", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(axis="both", labelsize=9.4, width=0.9, length=3)

    for row in rows:
        for vals, x, fill in [
            (row["in"], row["pos"] - offset, IN_COLOR),
            (row["out"], row["pos"] + offset, OUT_COLOR),
        ]:
            ax.boxplot(
                vals,
                positions=[x],
                widths=box_width,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                boxprops=dict(facecolor=fill, edgecolor=EDGE, linewidth=1.0, alpha=0.96),
                medianprops=dict(color=MEDIAN, linewidth=1.15),
                whiskerprops=dict(color=EDGE, linewidth=0.95),
                capprops=dict(color=EDGE, linewidth=0.95),
            )
            jitter = rng.normal(0, box_width * 0.18, size=len(vals))
            ax.scatter(
                np.full(len(vals), x) + jitter,
                vals,
                s=15,
                c=POINT_COLOR,
                alpha=0.62,
                edgecolors="white",
                linewidths=0.25,
                zorder=3,
            )

        # Bracket and statistics: fixed vertical band with clear separation.
        x1, x2 = row["pos"] - offset, row["pos"] + offset
        y = 1.040
        tick = 0.032
        ax.plot([x1, x1, x2, x2], [y - tick, y, y, y - tick], color="black", lw=0.9, clip_on=False)
        ax.text(
            row["pos"],
            1.078,
            p_stars(row["p"]),
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )
        ax.text(
            row["pos"],
            1.228,
            f"{p_text(row['p'])}\nrg={row['rg']:+.2f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            linespacing=0.95,
        )

        # n labels in a uniform row below category labels.
        ax.text(
            x1,
            n_y,
            f"n={len(row['in'])}",
            ha="center",
            va="top",
            fontsize=8.6,
            clip_on=False,
            transform=ax.get_xaxis_transform(),
        )
        ax.text(
            x2,
            n_y,
            f"n={len(row['out'])}",
            ha="center",
            va="top",
            fontsize=8.6,
            clip_on=False,
            transform=ax.get_xaxis_transform(),
        )

    ax.set_xticks([row["pos"] for row in rows])
    ax.set_xticklabels([row["label"] for row in rows], fontsize=9.2)
    xmin = min(row["pos"] for row in rows) - 0.42
    xmax = max(row["pos"] for row in rows) + 0.42
    ax.set_xlim(xmin, xmax)

    if xlabel:
        ax.text(
            0.5,
            xlabel_y,
            xlabel,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10.2,
        )


def main():
    df = load_data()
    category_raw = pd.read_csv(CATEGORY_TESTS).set_index("category_type")["p_value"].to_dict()
    category_p = {
        "category_unseen_single": category_raw.get("unseen_single"),
        "category_combo_seen0": category_raw.get("combo_seen0"),
        "category_combo_seen1": category_raw.get("combo_seen1"),
        "category_combo_seen2": category_raw.get("combo_seen2"),
    }
    feature_p = pd.read_csv(FEATURE_TESTS).set_index("feature")["p_value"].to_dict()

    rows_b = make_rows(
        df,
        [
            ("category_unseen_single", "unseen_single"),
            ("category_combo_seen0", "combo_seen0"),
            ("category_combo_seen1", "combo_seen1"),
            ("category_combo_seen2", "combo_seen2"),
        ],
        category_p,
        gap=0.70,
    )
    rows_c = make_rows(
        df,
        [
            ("cc_compartment_diverse", "compartment-\ndiverse"),
            ("is_plasma_membrane_surface", "plasma membrane/\nsurface"),
            ("is_cytosol_cytoplasm", "cytosol/\ncytoplasm"),
        ],
        feature_p,
        gap=0.76,
    )
    rows_d = make_rows(
        df,
        [("is_housekeeping_gene", "housekeeping gene")],
        None,
        gap=0.70,
    )

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.9,
        }
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.75, 4.85),
        gridspec_kw={"width_ratios": [1.50, 1.31, 0.76], "wspace": 0.16},
    )

    draw_grouped_boxplot(
        axes[0],
        rows_b,
        "scGPT Pearson correlation by\nperturbation category membership",
        xlabel="Perturbation category",
        xlabel_y=-0.285,
        n_y=-0.435,
    )
    draw_grouped_boxplot(
        axes[1],
        rows_c,
        "scGPT Pearson correlation by\nselected query feature membership",
        xlabel="Query feature",
        xlabel_y=-0.285,
        n_y=-0.435,
    )
    draw_grouped_boxplot(
        axes[2],
        rows_d,
        "scGPT Pearson correlation by\nhousekeeping-gene membership",
        xlabel="",
        xlabel_y=-0.285,
        n_y=-0.435,
    )

    handles = [
        Patch(facecolor=IN_COLOR, edgecolor=EDGE, label="In"),
        Patch(facecolor=OUT_COLOR, edgecolor=EDGE, label="Out"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.978, 0.765),
        frameon=True,
        fontsize=8.6,
        handlelength=1.0,
        borderpad=0.35,
        labelspacing=0.35,
    )

    # Extra lower/top margins keep n labels and annotations clear.
    fig.subplots_adjust(left=0.055, right=0.962, top=0.77, bottom=0.46)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(PREVIEW_OUT, dpi=220, bbox_inches="tight")

    stats = []
    for panel, rows in zip(["category", "selected_query_features", "housekeeping"], [rows_b, rows_c, rows_d]):
        for row in rows:
            stats.append(
                {
                    "panel": panel,
                    "comparison": row["col"],
                    "n_in": len(row["in"]),
                    "n_out": len(row["out"]),
                    "p_value": row["p"],
                    "rank_biserial_rg": row["rg"],
                    "stars": p_stars(row["p"]),
                }
            )
    pd.DataFrame(stats).to_csv(STATS_OUT, index=False)
    print(OUT)
    print(STATS_OUT)


if __name__ == "__main__":
    main()
