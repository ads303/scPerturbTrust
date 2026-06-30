from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
AIM3_DIR = Path("/Users/adityasriram/Documents/AIM3")

PRIMARY_FEATURES_CSV = AIM3_DIR / "perturbations+features_scgpt.csv"
C2S_RESULTS_CSV = Path(
    "/Users/adityasriram/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "Park, HJ's files - C2S_GenAISHAP/results/4_out/4_out/"
    "results_PearsonR_allAvailFeatures_62genes_pointEst_top200.csv"
)
STATS_CSV = ROOT / "figure5e_scgpt_c2s_feature_performance_boxplots_stats.csv"
OUT_DIR = ROOT / "figure5_methods_table_dotplot"

TABLE_PDF = OUT_DIR / "figure5_methods_comparison_table.pdf"
TABLE_PNG = OUT_DIR / "figure5_methods_comparison_table.png"
TABLE_CSV = OUT_DIR / "figure5_methods_comparison_table_data.csv"

DOT_PDF = OUT_DIR / "figure5_feature_result_direction_dotplot.pdf"
DOT_PNG = OUT_DIR / "figure5_feature_result_direction_dotplot.png"
DOT_CSV = OUT_DIR / "figure5_feature_result_direction_dotplot_data.csv"


INK = "#111820"
TEXT = "#242C35"
MUTED = "#66717E"
RULE = "#B9C1CB"
LIGHT_RULE = "#E4E8ED"
HEADER = "#3A6F91"
ROW_A = "#D1D6DC"
ROW_B = "#ECEFF2"
FEATURE_PRESENT_HIGHER = "#E64B35"
FEATURE_ABSENT_HIGHER = "#1F45FF"
SIZE_GREY = "#9B9B9B"
DOT_SIZE_NONSIGNIFICANT = 72.0
DOT_SIZE_P_005 = 200.0
DOT_SIZE_P_0001 = 390.0

FEATURE_ORDER = [
    ("is_mitochondrial", "is_mitochondrial"),
    ("is_nucleus_chromatin", "is_nucleus_chromatin"),
    ("is_nucleolus_nuclear_body", "is_nucleolus_nuclear_body"),
    ("is_rnp_translation_complex", "is_rnp_translation_complex"),
    ("is_cytosol_cytoplasm", "is_cytosol_cytoplasm"),
    ("is_cytoskeleton_centrosome", "is_cytoskeleton_centrosome"),
    ("is_plasma_membrane_surface", "is_plasma_membrane_surface"),
    ("is_endomembrane_vesicle", "is_endomembrane_vesicle"),
    ("is_extracellular_matrix", "is_extracellular_matrix"),
    ("cc_rich", "cc_rich"),
    ("cc_compartment_diverse", "cc_compartment_diverse"),
]


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
        }
    )


def parse_perturbation_genes(pert: object) -> list[str]:
    if pd.isna(pert):
        return []
    return [
        part.strip()
        for part in str(pert).split("+")
        if part.strip() and part.strip().lower() != "ctrl"
    ]


def get_counts() -> dict[str, int]:
    primary = pd.read_csv(PRIMARY_FEATURES_CSV)
    c2s = pd.read_csv(C2S_RESULTS_CSV)
    primary_genes = sorted(
        {
            gene
            for pert in primary["perturbation"].astype(str)
            for gene in parse_perturbation_genes(pert)
        }
    )
    return {
        "primary_perturbations": int(primary["perturbation"].nunique()),
        "primary_genes": len(primary_genes),
        "c2s_genes": int(c2s["gene"].nunique()),
    }


def wrap_cell(text: str, width: int) -> str:
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False))


def table_rows() -> list[dict[str, str]]:
    counts = get_counts()
    return [
        {
            "Dimension": "Architecture\nfamily",
            "Discovery using scGPT": "Single-cell generative pretrained Transformer fine-tuned for perturbation response prediction.",
            "Validation using C2S": "Language-model framework representing cells as gene-expression sentences and generating perturbed-cell expression.",
        },
        {
            "Dimension": "Cellular\ncontext",
            "Discovery using scGPT": "GEARS-processed Norman Perturb-seq benchmark; 91,205 cells and 5,045 genes.",
            "Validation using C2S": "Jurkat GSE264667 perturbation dataset; 257,412 cells and 8,882 genes.",
        },
        {
            "Dimension": "Fine-tuning\nsplit",
            "Discovery using scGPT": "GEARS simulation condition-level split; held-out perturbations grouped by training-set target-gene exposure.",
            "Validation using C2S": "Gene-level split; held-out perturbation target genes are unseen during C2S fine-tuning.",
        },
        {
            "Dimension": "Unseen target\ngene setting",
            "Discovery using scGPT": "Test perturbations include unseen_single and combo_seen0/1/2 categories based on whether component genes were observed in training.",
            "Validation using C2S": "Validation targets are single genes held out from the C2S training set.",
        },
        {
            "Dimension": "Perturbation\ntype",
            "Discovery using scGPT": "Single-gene and combinatorial perturbations, with matched controls used to compute delta-expression performance.",
            "Validation using C2S": "Single-target perturbation validation using reconstructed expression against observed Jurkat perturbation profiles.",
        },
        {
            "Dimension": "Performance\nscore",
            "Discovery using scGPT": "Pearson correlation between predicted and observed delta expression over the fixed DE20 gene set.",
            "Validation using C2S": "Pearson delta-expression correlation over reliable genes; r_all and p_all are used for this comparison.",
        },
        {
            "Dimension": "Number of\nperturbed genes",
            "Discovery using scGPT": f"{counts['primary_genes']} unique target genes across {counts['primary_perturbations']} evaluated held-out perturbation conditions.",
            "Validation using C2S": f"{counts['c2s_genes']} held-out single-target genes with point-estimate C2S reconstructions.",
        },
    ]


def draw_table() -> None:
    set_style()
    rows = table_rows()
    pd.DataFrame(rows).to_csv(TABLE_CSV, index=False)

    fig, ax = plt.subplots(figsize=(8.4, 4.7), dpi=300)
    ax.axis("off")

    col_labels = ["Dimension", "Discovery using scGPT", "Validation using C2S"]
    wrapped_rows = []
    for row in rows:
        wrapped_rows.append(
            [
                row["Dimension"],
                wrap_cell(row["Discovery using scGPT"], 38),
                wrap_cell(row["Validation using C2S"], 38),
            ]
        )

    table = ax.table(
        cellText=wrapped_rows,
        colLabels=col_labels,
        cellLoc="left",
        colLoc="left",
        colWidths=[0.25, 0.42, 0.42],
        loc="center",
        bbox=[0.02, 0.02, 0.96, 0.96],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)

    n_rows = len(rows) + 1
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(1.2)
        cell.PAD = 0.06
        if r == 0:
            cell.set_facecolor(HEADER)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_fontsize(8.6)
            cell.set_height(0.105)
        else:
            cell.set_facecolor(ROW_A if r % 2 else ROW_B)
            if c == 0:
                cell.get_text().set_fontweight("bold")
            cell.get_text().set_color("black")
            cell.set_height(0.128 if r not in [4, 5, 6] else 0.145)

    fig.savefig(TABLE_PDF, bbox_inches="tight")
    fig.savefig(TABLE_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def label_to_feature_col(label: str, feature_col: str) -> str:
    if label == "CC rich":
        return "cc_rich"
    if label == "Compartment diverse":
        return "cc_compartment_diverse"
    return feature_col


def p_to_size(p_value: float) -> float:
    if not np.isfinite(p_value) or p_value <= 0:
        return DOT_SIZE_P_0001
    if p_value >= 0.05:
        return DOT_SIZE_NONSIGNIFICANT
    lo = -np.log10(0.05)
    hi = -np.log10(0.001)
    score = np.clip(-np.log10(p_value), lo, hi)
    return DOT_SIZE_P_005 + (score - lo) / (hi - lo) * (
        DOT_SIZE_P_0001 - DOT_SIZE_P_005
    )


def p_to_stars(p_value: float) -> str:
    if not np.isfinite(p_value) or p_value >= 0.05:
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    return "*"


def draw_dotplot() -> None:
    set_style()
    stats = pd.read_csv(STATS_CSV)
    stats = stats.copy()
    stats["feature_for_plot"] = [
        label_to_feature_col(label, col)
        for label, col in zip(stats["feature_label"], stats["feature_column"])
    ]
    stats["method"] = stats["dataset"].map(
        {"Primary scGPT": "scGPT", "Jurkat C2S validation": "C2S"}
    )
    stats["direction"] = np.where(
        pd.to_numeric(stats["rank_biserial_rg"], errors="coerce") >= 0,
        "In category higher",
        "Out category higher",
    )
    stats["bubble_size"] = pd.to_numeric(stats["mann_whitney_p_value"], errors="coerce").apply(p_to_size)

    keep = [feature for feature, _ in FEATURE_ORDER]
    stats = stats[stats["feature_for_plot"].isin(keep)].copy()
    method_x = {"scGPT": 0, "C2S": 0.34}
    y_pos = {feature: len(keep) - 1 - i for i, feature in enumerate(keep)}
    stats["x"] = stats["method"].map(method_x)
    stats["y"] = stats["feature_for_plot"].map(y_pos)
    stats["color"] = stats["direction"].map(
        {
            "Feature present > absent": FEATURE_PRESENT_HIGHER,
            "Feature absent > present": FEATURE_ABSENT_HIGHER,
            "In category higher": FEATURE_PRESENT_HIGHER,
            "Out category higher": FEATURE_ABSENT_HIGHER,
        }
    )
    stats.sort_values(["feature_for_plot", "method"]).to_csv(DOT_CSV, index=False)

    fig, ax = plt.subplots(figsize=(5.35, 4.9), dpi=300)
    # Draw each marker as an independent Line2D artist instead of a scatter
    # PathCollection. This avoids Illustrator import artifacts where marker
    # collections or legend proxy lines can acquire stray diagonal strokes.
    for _, row in stats.iterrows():
        ax.plot(
            [float(row["x"])],
            [float(row["y"])],
            marker="o",
            linestyle="None",
            markersize=float(np.sqrt(row["bubble_size"])),
            markerfacecolor=row["color"],
            markeredgecolor="black",
            markeredgewidth=0.85,
            alpha=1.0,
            zorder=3,
        )

    for _, row in stats.iterrows():
        stars = p_to_stars(float(row["mann_whitney_p_value"]))
        if stars:
            ax.annotate(
                stars,
                xy=(float(row["x"]), float(row["y"])),
                xytext=(13, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=7.0,
                fontweight="bold",
                color=INK,
                zorder=4,
            )

    ax.set_xlim(-0.18, 0.58)
    ax.set_ylim(-0.65, len(keep) - 0.35)
    ax.set_xticks([0, 0.34])
    ax.set_xticklabels(["scGPT", "C2S"], fontsize=13, fontweight="bold")
    ax.set_yticks([y_pos[feature] for feature in keep])
    ax.set_yticklabels([label for _, label in FEATURE_ORDER], fontsize=8.6, fontfamily="Arial")
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", pad=7, color=INK)
    ax.grid(axis="y", color=LIGHT_RULE, linewidth=0.55, zorder=0)
    ax.grid(axis="x", color=LIGHT_RULE, linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#555555")
        spine.set_linewidth(0.8)

    direction_handles = [
        Line2D([0], [0], marker="o", color=FEATURE_PRESENT_HIGHER, label="In category higher",
               linestyle="None", markerfacecolor=FEATURE_PRESENT_HIGHER, markeredgecolor="black",
               markeredgewidth=0.85, markersize=7, linewidth=0),
        Line2D([0], [0], marker="o", color=FEATURE_ABSENT_HIGHER, label="Out category higher",
               linestyle="None", markerfacecolor=FEATURE_ABSENT_HIGHER, markeredgecolor="black",
               markeredgewidth=0.85, markersize=7, linewidth=0),
    ]
    legend1 = ax.legend(
        handles=direction_handles,
        title="Feature performance",
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.02),
        borderaxespad=0,
        fontsize=7.8,
        title_fontsize=8.0,
        handletextpad=0.6,
    )
    ax.add_artist(legend1)

    size_handles = [
        Line2D([0], [0], marker="o", linestyle="None", color="none",
               markerfacecolor=SIZE_GREY, markeredgecolor="black", markeredgewidth=0.9,
               markersize=float(np.sqrt(DOT_SIZE_P_005))),
        Line2D([0], [0], marker="o", linestyle="None", color="none",
               markerfacecolor=SIZE_GREY, markeredgecolor="black", markeredgewidth=0.9,
               markersize=float(np.sqrt(DOT_SIZE_P_0001))),
    ]
    legend2 = ax.legend(
        handles=size_handles,
        labels=["p = 0.05", "p = 0.001"],
        title="P-value size",
        frameon=False,
        scatterpoints=1,
        loc="upper left",
        bbox_to_anchor=(1.02, 0.73),
        borderaxespad=0,
        fontsize=7.8,
        title_fontsize=8.0,
        labelspacing=2.05,
        handletextpad=0.9,
    )

    fig.savefig(
        DOT_PDF,
        bbox_inches="tight",
        bbox_extra_artists=[legend1, legend2],
        pad_inches=0.08,
        facecolor="white",
        edgecolor="none",
        transparent=False,
    )
    fig.savefig(
        DOT_PNG,
        dpi=300,
        bbox_inches="tight",
        bbox_extra_artists=[legend1, legend2],
        pad_inches=0.08,
        facecolor="white",
        edgecolor="none",
        transparent=False,
    )
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    draw_table()
    draw_dotplot()
    print(f"Saved table PDF: {TABLE_PDF}")
    print(f"Saved dotplot PDF: {DOT_PDF}")


if __name__ == "__main__":
    main()
