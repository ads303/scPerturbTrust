from __future__ import annotations

import pickle
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path("/Users/adityasriram/Documents/Codex/2026-05-08/files-mentioned-by-the-user-editforgithub")
NORMAN_DIR = ROOT / "systema/data/norman2019/norman"
H5AD_PATH = NORMAN_DIR / "perturb_processed.h5ad"
FEATURE_PATH = Path("/Users/adityasriram/Documents/AIM3/perturbations+features_scgpt.csv")
OUT_DIR = ROOT / "norman_gears_scgpt_overview_outputs"


COLORS = {
    "ink": "#1F2630",
    "muted": "#5D6876",
    "line": "#BFC8D3",
    "grid": "#E2E7ED",
    "bg": "#F7F9FB",
    "blue": "#2E6FAE",
    "blue_fill": "#DCEBF7",
    "green": "#267A4B",
    "green_fill": "#E2F0E8",
    "amber": "#A7661B",
    "amber_fill": "#F5E8D2",
    "red": "#B14D54",
    "red_fill": "#F3DEE1",
    "gray_fill": "#F0F3F6",
}


def setup_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def infer_split_path(feature_df: pd.DataFrame) -> tuple[Path, str]:
    feature_perts = set(feature_df["perturbation"].dropna().astype(str))
    split_dir = NORMAN_DIR / "splits"
    best_path = None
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
            best_overlap = overlap
            best_seed = seed
    if best_path is None:
        raise FileNotFoundError(f"No split files found under {split_dir}")
    return best_path, best_seed


def load_summary() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    feature_df = pd.read_csv(FEATURE_PATH)
    split_path, split_seed = infer_split_path(feature_df)
    adata = ad.read_h5ad(H5AD_PATH)
    cond_counts = adata.obs["condition"].value_counts()

    with open(split_path, "rb") as handle:
        split = pickle.load(handle)

    split_rows = []
    labels = {"train": "Train", "val": "Validation", "test": "Test"}
    for key in ["train", "val", "test"]:
        conds = split[key]
        if key == "test":
            conds = feature_df["perturbation"].dropna().astype(str).drop_duplicates().tolist()
        perturbation_conditions = [cond for cond in conds if cond != "ctrl"]
        split_rows.append(
            {
                "split": key,
                "label": labels[key],
                "cells": int(cond_counts.reindex(conds).fillna(0).sum()),
                "perturbations": len(perturbation_conditions),
                "includes_ctrl": "ctrl" in conds,
            }
        )

    categories = []
    order = ["unseen_single", "combo_seen0", "combo_seen1", "combo_seen2"]
    for category in order:
        group = feature_df.loc[feature_df["category"] == category, "perturbation"].dropna().astype(str).drop_duplicates()
        categories.append(
            {
                "category": category,
                "n": len(group),
                "example": group.iloc[0] if len(group) else "",
            }
        )

    summary = {
        "cells": int(adata.n_obs),
        "genes": int(adata.n_vars),
        "conditions": int(adata.obs["condition"].nunique()),
        "cell_type": ", ".join(adata.obs["cell_type"].value_counts().index.astype(str).tolist()),
        "split_seed": split_seed,
    }
    return pd.DataFrame(split_rows), pd.DataFrame(categories), summary


def box(ax, x, y, w, h, fc="white", ec=None, lw=0.8, radius=0.010, zorder=1):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec or COLORS["line"],
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x0, y0, x1, y1, color=None, lw=1.1):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=lw,
            color=color or COLORS["muted"],
            shrinkA=3,
            shrinkB=3,
            zorder=6,
        )
    )


def draw_cell_icon(ax, cx, cy, scale=1.0):
    offsets = [(-0.035, 0.000), (0.000, 0.025), (0.037, 0.005), (0.006, -0.030), (0.070, -0.025)]
    for dx, dy in offsets:
        r = 0.018 * scale
        ax.add_patch(Circle((cx + dx * scale, cy + dy * scale), r, facecolor="#FFFFFF", edgecolor=COLORS["muted"], lw=0.8))
        ax.add_patch(Circle((cx + dx * scale + 0.004 * scale, cy + dy * scale + 0.001 * scale), r * 0.42, facecolor="#BCD5EA", edgecolor="none"))


def draw_matrix_icon(ax, x, y, w=0.070, h=0.062):
    box(ax, x, y, w, h, fc="#FFFFFF", ec=COLORS["line"], lw=0.8, radius=0.006)
    for i in range(1, 4):
        ax.plot([x + i * w / 4, x + i * w / 4], [y + 0.007, y + h - 0.007], color=COLORS["grid"], lw=0.7)
    for j in range(1, 4):
        ax.plot([x + 0.007, x + w - 0.007], [y + j * h / 4, y + j * h / 4], color=COLORS["grid"], lw=0.7)


def draw_data_card(ax, x, y, w, h, summary):
    box(ax, x, y, w, h, fc="white", ec=COLORS["line"], lw=0.9, radius=0.014)
    ax.text(x + 0.020, y + h - 0.030, "Perturb-seq input", fontsize=9, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(x + 0.020, y + h - 0.058, "GEARS-processed Norman benchmark", fontsize=6.8, color=COLORS["muted"], va="top")

    draw_cell_icon(ax, x + 0.075, y + 0.122, scale=1.05)
    box(ax, x + 0.148, y + 0.095, 0.064, 0.055, fc=COLORS["green_fill"], ec=COLORS["green"], lw=0.8, radius=0.010)
    ax.text(x + 0.180, y + 0.125, "CRISPR", fontsize=6.6, fontweight="bold", color=COLORS["green"], ha="center", va="center")
    draw_matrix_icon(ax, x + 0.240, y + 0.091)
    arrow(ax, x + 0.116, y + 0.120, x + 0.148, y + 0.120, color=COLORS["green"])
    arrow(ax, x + 0.212, y + 0.120, x + 0.240, y + 0.120, color=COLORS["muted"])

    ax.text(x + 0.020, y + 0.047, f"{summary['cell_type']} cells", fontsize=6.9, color=COLORS["ink"], va="center")
    stats = f"{summary['cells']:,} cells  |  {summary['genes']:,} genes  |  {summary['conditions']} conditions"
    ax.text(x + 0.020, y + 0.025, stats, fontsize=6.4, color=COLORS["muted"], va="center")


def draw_split_card(ax, x, y, w, h, split_df, summary):
    box(ax, x, y, w, h, fc="white", ec=COLORS["line"], lw=0.9, radius=0.014)
    ax.text(x + 0.020, y + h - 0.030, "GEARS condition-level split", fontsize=9, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(x + 0.020, y + h - 0.058, f"simulation split; seed {summary['split_seed']}", fontsize=6.8, color=COLORS["muted"], va="top")

    color_map = {
        "Train": (COLORS["blue"], COLORS["blue_fill"]),
        "Validation": (COLORS["amber"], COLORS["amber_fill"]),
        "Test": (COLORS["red"], COLORS["red_fill"]),
    }
    total_cells = split_df["cells"].sum()
    row_h = 0.058
    y0 = y + h - 0.145
    display_df = split_df.set_index("label").loc[["Train", "Test", "Validation"]].reset_index()
    for i, row in display_df.iterrows():
        edge, fill = color_map[row["label"]]
        yy = y0 - i * 0.078
        box(ax, x + 0.020, yy, w - 0.040, row_h, fc=fill, ec=edge, lw=0.8, radius=0.008)
        ax.text(x + 0.034, yy + row_h / 2, row["label"], fontsize=7.0, fontweight="bold", color=edge, va="center")
        ax.text(x + 0.128, yy + row_h / 2 + 0.008, f"{int(row['cells']):,} cells", fontsize=6.8, color=COLORS["ink"], va="center")
        suffix = "perts + ctrl" if row["includes_ctrl"] else "held-out perts"
        ax.text(x + 0.128, yy + row_h / 2 - 0.010, f"{int(row['perturbations'])} {suffix}", fontsize=6.1, color=COLORS["muted"], va="center")
        bx = x + w - 0.090
        by = yy + row_h / 2 - 0.004
        ax.add_patch(Rectangle((bx, by), 0.060, 0.008, facecolor="#FFFFFF", edgecolor=COLORS["line"], lw=0.45))
        ax.add_patch(Rectangle((bx, by), 0.060 * row["cells"] / total_cells, 0.008, facecolor=edge, edgecolor="none"))


def draw_model_card(ax, x, y, w, h):
    box(ax, x, y, w, h, fc="white", ec=COLORS["line"], lw=0.9, radius=0.014)
    ax.text(x + 0.020, y + h - 0.030, "scGPT model and readout", fontsize=9, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(x + 0.020, y + h - 0.058, "fine-tune, select, then evaluate held-out perturbations", fontsize=6.8, color=COLORS["muted"], va="top")

    box(ax, x + 0.022, y + 0.116, 0.076, 0.045, fc=COLORS["gray_fill"], ec=COLORS["line"], lw=0.8, radius=0.008)
    ax.text(x + 0.060, y + 0.139, "input\nexpression", fontsize=6.0, color=COLORS["ink"], ha="center", va="center", linespacing=0.95)
    box(ax, x + 0.124, y + 0.110, 0.070, 0.057, fc=COLORS["blue_fill"], ec=COLORS["blue"], lw=0.9, radius=0.010)
    ax.text(x + 0.159, y + 0.139, "scGPT", fontsize=7.2, color=COLORS["blue"], fontweight="bold", ha="center", va="center")
    box(ax, x + 0.220, y + 0.116, 0.082, 0.045, fc=COLORS["green_fill"], ec=COLORS["green"], lw=0.8, radius=0.008)
    ax.text(x + 0.261, y + 0.139, "predicted\nresponse", fontsize=6.0, color=COLORS["ink"], ha="center", va="center", linespacing=0.95)
    arrow(ax, x + 0.098, y + 0.139, x + 0.124, y + 0.139, color=COLORS["blue"])
    arrow(ax, x + 0.194, y + 0.139, x + 0.220, y + 0.139, color=COLORS["blue"])

    box(ax, x + 0.022, y + 0.034, w - 0.044, 0.058, fc="#FFFFFF", ec=COLORS["line"], lw=0.8, radius=0.008)
    ax.text(x + 0.036, y + 0.063, "Primary metric", fontsize=6.5, fontweight="bold", color=COLORS["ink"], va="center")
    ax.text(
        x + 0.128,
        y + 0.063,
        "Pearson R for predicted vs\nobserved delta expression",
        fontsize=5.6,
        color=COLORS["muted"],
        va="center",
        linespacing=1.0,
    )


def draw_chip(ax, x, y, label, seen=True):
    if seen:
        box(ax, x, y, 0.041, 0.022, fc=COLORS["blue_fill"], ec=COLORS["blue"], lw=0.8, radius=0.006)
    else:
        patch = box(ax, x, y, 0.041, 0.022, fc="#FFFFFF", ec=COLORS["red"], lw=0.8, radius=0.006)
        patch.set_linestyle((0, (2, 1.5)))
    ax.text(x + 0.0205, y + 0.011, label, fontsize=6.2, color=COLORS["ink"], ha="center", va="center")


def draw_test_examples(ax, x, y, w, h, cat_df):
    box(ax, x, y, w, h, fc="white", ec=COLORS["line"], lw=0.9, radius=0.014)
    ax.text(x + 0.020, y + h - 0.030, "Held-out examples from the test split", fontsize=9.2, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(x + 0.020, y + h - 0.057, "Category definitions are reported in the figure caption.", fontsize=6.8, color=COLORS["muted"], va="top")

    label_map = {
        "unseen_single": ("Unseen single", [False, None], COLORS["red"], COLORS["red_fill"]),
        "combo_seen0": ("combo_seen0", [False, False], COLORS["red"], COLORS["red_fill"]),
        "combo_seen1": ("combo_seen1", [True, False], COLORS["amber"], COLORS["amber_fill"]),
        "combo_seen2": ("combo_seen2", [True, True], COLORS["green"], COLORS["green_fill"]),
    }

    card_gap = 0.018
    card_w = (w - 0.040 - 3 * card_gap) / 4
    card_h = 0.118
    card_y = y + 0.040
    for i, row in cat_df.iterrows():
        xx = x + 0.020 + i * (card_w + card_gap)
        label, exposure, edge, fill = label_map[row["category"]]
        box(ax, xx, card_y, card_w, card_h, fc=fill, ec=edge, lw=0.9, radius=0.010)
        ax.text(xx + 0.014, card_y + card_h - 0.020, label, fontsize=7.0, fontweight="bold", color=edge, va="top")
        ax.text(xx + card_w - 0.014, card_y + card_h - 0.024, f"n={int(row['n'])}", fontsize=6.9, color=COLORS["ink"], ha="right", va="top")

        chip_y = card_y + 0.038
        draw_chip(ax, xx + 0.016, chip_y, "A", seen=exposure[0])
        if exposure[1] is None:
            box(ax, xx + 0.066, chip_y, 0.050, 0.022, fc="#FFFFFF", ec=COLORS["line"], lw=0.7, radius=0.006)
            ax.text(xx + 0.091, chip_y + 0.011, "ctrl", fontsize=5.9, color=COLORS["muted"], ha="center", va="center")
        else:
            draw_chip(ax, xx + 0.066, chip_y, "B", seen=exposure[1])
        ax.text(xx + 0.014, card_y + 0.017, row["example"], fontsize=6.3, color=COLORS["ink"], va="center")


def build_figure() -> None:
    setup_matplotlib()
    split_df, cat_df, summary = load_summary()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    split_df.to_csv(OUT_DIR / "norman_gears_clean_split_counts.csv", index=False)
    cat_df.to_csv(OUT_DIR / "norman_gears_clean_test_categories.csv", index=False)

    fig, ax = plt.subplots(figsize=(11.0, 5.45))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.050,
        0.955,
        "Norman Perturb-seq data structure for scGPT reliability analysis",
        fontsize=12,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
    )
    ax.text(
        0.050,
        0.918,
        "The analysis uses a GEARS condition-level split: train perturbations are used for fine-tuning, validation perturbations for model selection, and test perturbations for held-out reliability estimates.",
        fontsize=7.4,
        color=COLORS["muted"],
        va="top",
    )

    data_card = (0.055, 0.530, 0.285, 0.335)
    split_card = (0.382, 0.480, 0.270, 0.385)
    model_card = (0.695, 0.530, 0.250, 0.335)
    examples = (0.055, 0.115, 0.890, 0.265)

    draw_data_card(ax, *data_card, summary)
    draw_split_card(ax, *split_card, split_df, summary)
    draw_model_card(ax, *model_card)
    draw_test_examples(ax, *examples, cat_df)

    arrow(ax, data_card[0] + data_card[2] + 0.002, data_card[1] + data_card[3] / 2, split_card[0] - 0.002, split_card[1] + split_card[3] / 2, color=COLORS["muted"])
    arrow(ax, split_card[0] + split_card[2] + 0.002, split_card[1] + split_card[3] / 2, model_card[0] - 0.002, model_card[1] + model_card[3] / 2, color=COLORS["muted"])
    arrow(ax, split_card[0] + split_card[2] / 2, split_card[1] - 0.008, examples[0] + examples[2] / 2, examples[1] + examples[3] + 0.006, color=COLORS["muted"], lw=0.9)

    fig.savefig(OUT_DIR / "norman_gears_scgpt_data_overview_clean.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "norman_gears_scgpt_data_overview_clean.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved clean overview figure to {OUT_DIR}")


if __name__ == "__main__":
    build_figure()
