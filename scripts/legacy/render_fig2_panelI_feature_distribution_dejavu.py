from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator


DATA = Path("/Users/adityasriram/Documents/AIM3/all_human_genes_binary_feature_distribution.csv")
OUT_PDF = Path("/Users/adityasriram/Downloads/Fig2_panelI_all_human_gene_feature_distribution_DejaVuSans.pdf")
OUT_PNG = Path("/Users/adityasriram/Downloads/Fig2_panelI_all_human_gene_feature_distribution_DejaVuSans.png")
PREVIEW = Path("/private/tmp/Fig2_panelI_all_human_gene_feature_distribution_DejaVuSans_preview.png")


def main() -> None:
    df = pd.read_csv(DATA).sort_values("n_genes", ascending=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.sans-serif": ["DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )

    fig, ax = plt.subplots(figsize=(7.0, 6.15), dpi=300)

    bars = ax.barh(
        df["feature_label"],
        df["n_genes"],
        color="#5A5A5A",
        edgecolor="#5A5A5A",
        height=0.72,
    )

    for bar, n_genes, pct in zip(bars, df["n_genes"], df["pct_genes"]):
        ax.text(
            bar.get_width() + 115,
            bar.get_y() + bar.get_height() / 2,
            f"{int(n_genes):,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=10,
            color="black",
        )

    ax.set_xlabel("Unique genes annotated with feature", fontsize=11)
    ax.set_ylabel("")
    ax.set_xlim(0, 16200)
    ax.xaxis.set_major_locator(MultipleLocator(4000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))

    ax.tick_params(axis="x", labelsize=10, width=1.0, length=4, pad=2)
    ax.tick_params(axis="y", labelsize=10, width=0, length=0, pad=4)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_linewidth(1.25)
    ax.grid(False)

    fig.tight_layout()
    fig.savefig(OUT_PDF, bbox_inches="tight", transparent=True)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", transparent=True)
    fig.savefig(PREVIEW, dpi=220, bbox_inches="tight", transparent=True)

    print(OUT_PDF)
    print(OUT_PNG)


if __name__ == "__main__":
    main()
