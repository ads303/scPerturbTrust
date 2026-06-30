from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist


INPUT_CSV = Path("/Users/adityasriram/Documents/AIM3/Figure2B_query_feature_binary_matrix.csv")
OUT_DIR = Path("fig2_query_feature_binary_heatmap_dejavu")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PDF = OUT_DIR / "Figure2_query_feature_binary_heatmap_DejaVuSans_no_label.pdf"
OUT_PNG = OUT_DIR / "Figure2_query_feature_binary_heatmap_DejaVuSans_no_label.png"


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 1.0,
        }
    )

    df = pd.read_csv(INPUT_CSV, index_col=0)
    df = df.astype(int)
    feature_counts = df.sum(axis=0).astype(int)

    # Match the original figure: Manhattan distance on binary features with average linkage.
    row_linkage = linkage(pdist(df.values, metric="cityblock"), method="average")
    den = dendrogram(row_linkage, no_plot=True)
    row_order = den["leaves"]

    ordered = df.iloc[row_order].copy()
    cluster_ids = fcluster(row_linkage, t=5, criterion="maxclust")[row_order]

    rows = []
    for i, (_, row) in enumerate(ordered.iterrows()):
        rows.append(row.values.astype(float))
        if i < len(ordered) - 1 and cluster_ids[i] != cluster_ids[i + 1]:
            rows.append(np.full(len(df.columns), np.nan))
    heat = np.vstack(rows)

    cmap = ListedColormap(["#F2F2F2", "#2166AC"])
    cmap.set_bad("#FFFFFF")

    fig = plt.figure(figsize=(6.2, 5.2), dpi=300)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[0.70, 6.30],
        height_ratios=[1.15, 5.00],
        left=0.080,
        right=0.945,
        bottom=0.225,
        top=0.965,
        wspace=0.005,
        hspace=0.035,
    )

    ax_empty = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_dend = fig.add_subplot(gs[1, 0])
    ax_heat = fig.add_subplot(gs[1, 1])

    ax_empty.axis("off")

    x = np.arange(len(feature_counts))
    ax_bar.bar(x, feature_counts.values, color="#8F8F8F", width=0.80)
    ax_bar.set_xlim(-0.5, len(feature_counts) - 0.5)
    ax_bar.set_ylim(0, max(feature_counts) + 14)
    ax_bar.set_xticks([])
    ax_bar.yaxis.tick_right()
    ax_bar.set_yticks([0, 50, 100])
    ax_bar.tick_params(axis="y", labelsize=7.5, width=1.0, length=3.5)
    ax_bar.spines["left"].set_visible(False)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["bottom"].set_visible(False)
    ax_bar.spines["right"].set_linewidth(1.0)
    ax_bar.text(
        -0.012,
        0.50,
        "Queries with\nfeature",
        transform=ax_bar.transAxes,
        ha="right",
        va="center",
        fontsize=8,
    )
    for xi, count in zip(x, feature_counts.values):
        ax_bar.text(xi, count + 3, f"{count}", ha="center", va="bottom", fontsize=7.5)

    dendrogram(
        row_linkage,
        orientation="left",
        no_labels=True,
        color_threshold=0,
        above_threshold_color="black",
        link_color_func=lambda _: "black",
        ax=ax_dend,
    )
    ax_dend.invert_yaxis()
    ax_dend.axis("off")

    ax_heat.imshow(heat, aspect="auto", interpolation="none", cmap=cmap, vmin=0, vmax=1)
    ax_heat.set_yticks([])
    ax_heat.set_xticks(x)
    ax_heat.set_xticklabels(df.columns, rotation=45, ha="right", rotation_mode="anchor", fontsize=7.6)
    ax_heat.tick_params(axis="x", length=0, pad=2)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)

    legend_handles = [
        Patch(facecolor="#F2F2F2", edgecolor="none", label="Absent"),
        Patch(facecolor="#2166AC", edgecolor="none", label="Present"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.080, 0.035),
        frameon=False,
        fontsize=8,
        handlelength=1.2,
        handleheight=1.2,
        borderaxespad=0,
    )

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)

    print(f"Saved: {OUT_PDF.resolve()}")
    print(f"Saved: {OUT_PNG.resolve()}")


if __name__ == "__main__":
    main()
