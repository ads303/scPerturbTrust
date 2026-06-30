from __future__ import annotations

import pickle
import textwrap
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle


ROOT = Path("/Users/adityasriram/Documents/Codex/2026-05-08/files-mentioned-by-the-user-editforgithub")
NORMAN_DIR = ROOT / "systema/data/norman2019/norman"
H5AD_PATH = NORMAN_DIR / "perturb_processed.h5ad"
FEATURE_PATH = Path("/Users/adityasriram/Documents/AIM3/perturbations+features_scgpt.csv")
OUT_DIR = ROOT / "norman_gears_scgpt_overview_outputs"


COLORS = {
    "black": "#1A1A1A",
    "text": "#222222",
    "muted": "#555555",
    "container": "#E8E8E8",
    "container2": "#F2F2F2",
    "white": "#FFFFFF",
    "blue": "#7FA8D5",
    "blue_dark": "#305F90",
    "green": "#97C49D",
    "green_dark": "#3F7A49",
    "yellow": "#F0C96A",
    "yellow_dark": "#8A6617",
    "red": "#E3A0A5",
    "red_dark": "#9B444D",
    "gray": "#C9CDD2",
}


def setup_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
        }
    )


def infer_split_path(feature_df: pd.DataFrame) -> tuple[Path, str]:
    feature_perts = set(feature_df["perturbation"].dropna().astype(str))
    split_dir = NORMAN_DIR / "splits"
    best_path: Path | None = None
    best_overlap = -1
    best_seed = "unknown"
    for path in sorted(split_dir.glob("norman_simulation_*_0.75.pkl")):
        if path.name.endswith("_subgroup.pkl"):
            continue
        with open(path, "rb") as handle:
            split = pickle.load(handle)
        test_perts = set(split["test"])
        seed = path.name.replace("norman_simulation_", "").replace("_0.75.pkl", "")
        overlap = len(feature_perts & test_perts)
        if feature_perts == test_perts:
            return path, seed
        if overlap > best_overlap:
            best_path = path
            best_seed = seed
            best_overlap = overlap
    if best_path is None:
        raise FileNotFoundError(f"No split files found under {split_dir}")
    return best_path, best_seed


def parse_perturbation_genes(perturbation: str) -> list[str]:
    return [
        gene.strip()
        for gene in str(perturbation).split("+")
        if gene.strip() and gene.strip().lower() != "ctrl"
    ]


def load_summary() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    feature_df = pd.read_csv(FEATURE_PATH)
    split_path, split_seed = infer_split_path(feature_df)
    adata = ad.read_h5ad(H5AD_PATH)
    cond_counts = adata.obs["condition"].value_counts()

    with open(split_path, "rb") as handle:
        split = pickle.load(handle)

    train_genes = {
        gene
        for perturbation in split["train"]
        for gene in parse_perturbation_genes(perturbation)
    }

    split_rows = []
    labels = {"train": "Train", "val": "Validation", "test": "Test"}
    for key in ["train", "test", "val"]:
        conds = split[key]
        if key == "test":
            conds = feature_df["perturbation"].dropna().astype(str).drop_duplicates().tolist()
        perturbations = [c for c in conds if c != "ctrl"]
        split_rows.append(
            {
                "split": key,
                "label": labels[key],
                "cells": int(cond_counts.reindex(conds).fillna(0).sum()),
                "conditions": len(conds),
                "perturbations": len(perturbations),
                "includes_ctrl": "ctrl" in conds,
            }
        )

    category_order = ["unseen_single", "combo_seen0", "combo_seen1", "combo_seen2"]
    category_rows = []
    for category in category_order:
        perts = (
            feature_df.loc[feature_df["category"] == category, "perturbation"]
            .dropna()
            .astype(str)
            .drop_duplicates()
        )
        example = perts.iloc[0]
        genes = parse_perturbation_genes(example)
        category_rows.append(
            {
                "category": category,
                "n": len(perts),
                "example": example,
                "genes": genes,
                "gene_exposure": ["train" if gene in train_genes else "not_train" for gene in genes],
                "has_ctrl": "ctrl" in str(example).lower().split("+"),
            }
        )

    summary = {
        "cells": int(adata.n_obs),
        "genes": int(adata.n_vars),
        "conditions": int(adata.obs["condition"].nunique()),
        "cell_type": ", ".join(adata.obs["cell_type"].value_counts().index.astype(str).tolist()),
        "split_seed": split_seed,
    }
    return pd.DataFrame(split_rows), pd.DataFrame(category_rows), summary


def rect(ax, x, y, w, h, fc, ec=COLORS["black"], lw=0.8, z=1):
    patch = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(patch)
    return patch


def arrow(ax, x0, y0, x1, y1, lw=0.9, color=COLORS["black"], scale=10):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="->",
            mutation_scale=scale,
            linewidth=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=8,
        )
    )


def text(ax, x, y, s, size=7, weight="normal", color=COLORS["text"], ha="left", va="center", width=None, linespacing=1.05):
    if width is not None:
        s = "\n".join(textwrap.wrap(s, width=width))
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, linespacing=linespacing)


def center_text(ax, x, y, w, h, s, size=7, weight="normal", color=COLORS["text"], width=None):
    text(ax, x + w / 2, y + h / 2, s, size=size, weight=weight, color=color, ha="center", va="center", width=width)


def draw_data_source(ax, x, y, w, h, summary):
    rect(ax, x, y, w, h, COLORS["container"], lw=0.8)
    text(ax, x + w / 2, y + h - 0.030, "PERTURB-SEQ DATA", size=8.5, weight="bold", ha="center")
    text(ax, x + w / 2, y + h - 0.060, "GEARS-processed Norman benchmark", size=6.5, color=COLORS["muted"], ha="center")

    cell_box = (x + 0.025, y + 0.112, 0.075, 0.070)
    crisp_box = (x + 0.128, y + 0.112, 0.075, 0.070)
    expr_box = (x + 0.230, y + 0.112, 0.075, 0.070)
    rect(ax, *cell_box, fc=COLORS["white"], ec=COLORS["black"], lw=0.7)
    rect(ax, *crisp_box, fc=COLORS["green"], ec=COLORS["green_dark"], lw=0.8)
    rect(ax, *expr_box, fc=COLORS["white"], ec=COLORS["black"], lw=0.7)
    center_text(ax, *cell_box, "A549 cells", size=6.4)
    center_text(ax, *crisp_box, "CRISPR\nperturbation", size=6.2, weight="bold")
    center_text(ax, *expr_box, "single-cell\nexpression", size=6.2)
    arrow(ax, cell_box[0] + cell_box[2], cell_box[1] + cell_box[3] / 2, crisp_box[0], crisp_box[1] + crisp_box[3] / 2)
    arrow(ax, crisp_box[0] + crisp_box[2], crisp_box[1] + crisp_box[3] / 2, expr_box[0], expr_box[1] + expr_box[3] / 2)

    stats = f"{summary['cells']:,} cells   {summary['genes']:,} genes   {summary['conditions']} conditions"
    text(ax, x + w / 2, y + 0.050, stats, size=6.3, color=COLORS["muted"], ha="center")
    text(ax, x + w / 2, y + 0.027, f"cell type: {summary['cell_type']}", size=6.3, color=COLORS["muted"], ha="center")


def draw_split_system(ax, x, y, w, h, split_df, summary):
    rect(ax, x, y, w, h, COLORS["container"], lw=0.8)
    text(ax, x + w / 2, y + h - 0.030, "CONDITION-LEVEL SPLIT", size=8.5, weight="bold", ha="center")
    text(ax, x + w / 2, y + h - 0.060, f"seed {summary['split_seed']} | {summary['conditions']} total conditions", size=6.2, color=COLORS["muted"], ha="center")

    split_styles = {
        "Train": (COLORS["blue"], COLORS["blue_dark"]),
        "Test": (COLORS["red"], COLORS["red_dark"]),
        "Validation": (COLORS["yellow"], COLORS["yellow_dark"]),
    }
    row_x = x + 0.025
    row_w = w - 0.050
    row_h = 0.074
    y0 = y + h - 0.160
    row_centers = {}
    for i, row in split_df.iterrows():
        yy = y0 - i * 0.096
        fill, edge = split_styles[row["label"]]
        rect(ax, row_x, yy, row_w, row_h, fill, ec=edge, lw=0.9)
        row_mid = row_x + row_w / 2
        text(ax, row_mid, yy + row_h * 0.78, row["label"], size=6.5, weight="bold", color=COLORS["black"], ha="center")
        suffix = f"{int(row['perturbations'])} perturbations + ctrl" if row["includes_ctrl"] else f"{int(row['perturbations'])} held-out perturbations"
        text(
            ax,
            row_mid,
            yy + row_h * 0.56,
            f"{int(row['cells']):,} cells",
            size=5.0,
            ha="center",
        )
        text(
            ax,
            row_mid,
            yy + row_h * 0.36,
            f"{int(row['conditions'])} conditions",
            size=4.75,
            color=COLORS["muted"],
            ha="center",
        )
        text(
            ax,
            row_mid,
            yy + row_h * 0.18,
            suffix,
            size=4.55,
            color=COLORS["muted"],
            ha="center",
        )
        row_centers[row["label"]] = (row_x + row_w, yy + row_h / 2)
    return row_centers


def draw_model_system(ax, x, y, w, h):
    rect(ax, x, y, w, h, COLORS["container"], lw=0.8)
    text(ax, x + w / 2, y + h - 0.030, "SCGPT WORKFLOW", size=8.5, weight="bold", ha="center")
    text(ax, x + w / 2, y + h - 0.060, "train, select, then evaluate by held-out condition", size=5.6, color=COLORS["muted"], ha="center")

    steps = [
        ("Fine-tune scGPT\n(train split)", COLORS["blue"], COLORS["blue_dark"]),
        ("Select checkpoint\n(validation split)", COLORS["yellow"], COLORS["yellow_dark"]),
        ("Predict held-out\nresponses (test split)", COLORS["red"], COLORS["red_dark"]),
    ]
    box_w = w - 0.086
    box_h = 0.052
    box_x = x + (w - box_w) / 2
    by0 = y + h - 0.130
    for i, (label, fill, edge) in enumerate(steps):
        yy = by0 - i * 0.067
        rect(ax, box_x, yy, box_w, box_h, fill, ec=edge, lw=0.9)
        center_text(ax, box_x, yy, box_w, box_h, label, size=5.65)
        if i < len(steps) - 1:
            arrow(ax, box_x + box_w / 2, yy, box_x + box_w / 2, yy - 0.015, lw=0.85, color=COLORS["black"], scale=8)
    arrow(ax, box_x + box_w / 2, by0 - 2 * 0.067, box_x + box_w / 2, y + 0.094, lw=0.85, color=COLORS["black"], scale=8)

    metric_x = x + 0.050
    metric_y = y + 0.035
    metric_w = w - 0.100
    metric_h = 0.048
    rect(ax, metric_x, metric_y, metric_w, metric_h, COLORS["white"], ec=COLORS["black"], lw=0.7)
    center_text(ax, metric_x, metric_y, metric_w, metric_h, "Pearson R\npredicted vs observed\nΔ expression", size=5.25)


def draw_gene_chip(ax, x, y, label, exposure):
    widths = {
        "ctrl": 0.043,
        "train": max(0.041, 0.012 + len(label) * 0.0065),
        "not_train": max(0.041, 0.012 + len(label) * 0.0065),
    }
    chip_w = widths[exposure]
    if exposure == "train":
        patch = rect(ax, x, y, chip_w, 0.027, COLORS["blue"], ec=COLORS["blue_dark"], lw=0.8, z=3)
    elif exposure == "ctrl":
        patch = rect(ax, x, y, chip_w, 0.027, COLORS["white"], ec=COLORS["gray"], lw=0.8, z=3)
    else:
        patch = rect(ax, x, y, chip_w, 0.027, COLORS["white"], ec=COLORS["black"], lw=0.8, z=3)
        patch.set_linestyle((0, (2.2, 1.6)))
    text(ax, x + chip_w / 2, y + 0.0135, label, size=5.7, ha="center", va="center")
    return chip_w


def draw_test_examples(ax, x, y, w, h, cat_df):
    rect(ax, x, y, w, h, COLORS["container2"], lw=0.8)
    text(ax, x + w / 2, y + h - 0.030, "TEST-SPLIT CONDITION EXAMPLES", size=8.5, weight="bold", ha="center")

    styles = {
        "unseen_single": "Unseen single",
        "combo_seen0": "combo_seen0",
        "combo_seen1": "combo_seen1",
        "combo_seen2": "combo_seen2",
    }
    gap = 0.018
    bx = x + 0.025
    by = y + 0.052
    bw = (w - 0.050 - 3 * gap) / 4
    bh = 0.085
    for i, row in cat_df.iterrows():
        label = styles[row["category"]]
        xx = bx + i * (bw + gap)
        rect(ax, xx, by, bw, bh, COLORS["white"], ec=COLORS["black"], lw=0.8)
        text(ax, xx + 0.012, by + bh - 0.020, label, size=6.7, weight="bold", color=COLORS["black"], va="top")
        text(ax, xx + bw - 0.012, by + bh - 0.020, f"n={int(row['n'])}", size=6.2, ha="right", va="top")
        chip_x = xx + 0.012
        chip_y = by + 0.016
        for gene, exposure in zip(row["genes"], row["gene_exposure"]):
            chip_w = draw_gene_chip(ax, chip_x, chip_y, gene, exposure)
            chip_x += chip_w + 0.006
        if row["has_ctrl"]:
            draw_gene_chip(ax, chip_x, chip_y, "ctrl", "ctrl")

    legend_y = y + 0.024
    text(ax, x + 0.027, legend_y, "Gene exposure:", size=5.9, weight="bold")
    lx = x + 0.112
    lx += draw_gene_chip(ax, lx, legend_y - 0.013, "in train", "train") + 0.018
    lx += draw_gene_chip(ax, lx, legend_y - 0.013, "not in train", "not_train") + 0.018
    draw_gene_chip(ax, lx, legend_y - 0.013, "ctrl", "ctrl")


def build_figure() -> None:
    setup_matplotlib()
    split_df, cat_df, summary = load_summary()
    OUT_DIR.mkdir(exist_ok=True)

    split_df.to_csv(OUT_DIR / "norman_gears_block_split_counts.csv", index=False)
    cat_df.to_csv(OUT_DIR / "norman_gears_block_test_categories.csv", index=False)

    fig, ax = plt.subplots(figsize=(10.6, 6.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    rect(ax, 0.045, 0.075, 0.910, 0.845, COLORS["white"], ec=COLORS["black"], lw=0.9)
    text(ax, 0.500, 0.885, "GEARS-PROCESSED NORMAN PERTURB-SEQ BENCHMARK", size=9.5, weight="bold", ha="center")

    source = (0.075, 0.535, 0.315, 0.290)
    split = (0.435, 0.500, 0.240, 0.360)
    model = (0.720, 0.500, 0.205, 0.360)
    examples = (0.075, 0.165, 0.850, 0.210)

    draw_data_source(ax, *source, summary)
    split_centers = draw_split_system(ax, *split, split_df, summary)
    draw_model_system(ax, *model)
    draw_test_examples(ax, *examples, cat_df)

    arrow(ax, source[0] + source[2], source[1] + source[3] / 2, split[0], split[1] + split[3] / 2)
    arrow(ax, split[0] + split[2], split[1] + split[3] / 2, model[0], model[1] + model[3] / 2)

    fig.savefig(OUT_DIR / "norman_gears_scgpt_data_overview_block.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "norman_gears_scgpt_data_overview_block.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved block overview figure to {OUT_DIR}")


if __name__ == "__main__":
    build_figure()
