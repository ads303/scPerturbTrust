from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


OUT_DIR = Path(__file__).resolve().parent


SLICES = [
    ("Brain", 13.2, "#2C79B1"),
    ("Blood / bone marrow", 10.3, "#E6842A"),
    ("Other tissues", 4.4815, "#2B9C3A"),
    ("Lung", 2.1, "#D9272E"),
    ("Heart", 1.8, "#8E64BD"),
    ("Kidney", 0.814, "#8D564B"),
    ("Pancreas", 0.21, "#E377C2"),
    ("Intestine", 0.0945, "#7F7F7F"),
]


def main() -> None:
    labels = [s[0] for s in SLICES]
    values = [s[1] for s in SLICES]
    colors = [s[2] for s in SLICES]
    total = sum(values)

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.titlesize": 12,
            "figure.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(6.7, 4.2), constrained_layout=False)
    fig.subplots_adjust(left=0.04, right=0.72, top=0.84, bottom=0.12)

    wedges, _, autotexts = ax.pie(
        values,
        labels=None,
        colors=colors,
        startangle=90,
        counterclock=False,
        autopct=lambda p: f"{p:.1f}%" if p >= 2 else "",
        pctdistance=0.72,
        wedgeprops={"edgecolor": "white", "linewidth": 1.1},
        textprops={"fontsize": 8.5, "color": "black"},
    )

    for text in autotexts:
        text.set_fontweight("bold")

    ax.set_aspect("equal")

    fig.text(
        0.04,
        0.94,
        "scGPT whole-human pretraining corpus",
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.895,
        "33.0M normal human scRNA-seq cells; downstream Norman Perturb-seq benchmark is separate",
        ha="left",
        va="top",
        fontsize=8.5,
        color="#4D5B68",
    )

    legend_handles = [
        Patch(facecolor=color, edgecolor="none", label=f"{label}: {value:g}M cells ({100 * value / total:.1f}%)")
        for label, value, color in SLICES
    ]
    fig.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(0.72, 0.52),
        frameon=False,
        title="Tissue / organ source",
        title_fontsize=8.5,
        fontsize=8,
        handlelength=1.2,
        borderaxespad=0.0,
        labelspacing=0.45,
    )

    fig.text(
        0.04,
        0.045,
        "Use this panel only to describe the scGPT pretrained checkpoint, not the GEARS-processed Norman evaluation data.",
        ha="left",
        va="bottom",
        fontsize=7.1,
        color="#657485",
    )

    out_pdf = OUT_DIR / "scgpt_pretraining_corpus_pie_chart_corrected.pdf"
    out_png = OUT_DIR / "scgpt_pretraining_corpus_pie_chart_corrected.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(out_pdf)
    print(out_png)


if __name__ == "__main__":
    main()
