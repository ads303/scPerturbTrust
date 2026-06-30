from __future__ import annotations

import pickle
import textwrap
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
    "ink": "#1C2430",
    "muted": "#5F6B7A",
    "grid": "#D8DEE6",
    "panel": "#FFFFFF",
    "panel_edge": "#B9C3CF",
    "blue": "#2E6FAE",
    "blue_light": "#DDECF8",
    "green": "#267A4B",
    "green_light": "#E4F2EA",
    "amber": "#A7661B",
    "amber_light": "#F7ECD9",
    "red": "#B14D54",
    "red_light": "#F4E1E3",
    "slate_light": "#EEF2F6",
    "purple": "#705AA6",
    "purple_light": "#E9E4F4",
}


def setup_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 6,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.transparent": False,
        }
    )


def infer_split_path(feature_df: pd.DataFrame) -> tuple[Path, str | None]:
    feature_perts = set(feature_df["perturbation"].dropna().astype(str))
    split_dir = NORMAN_DIR / "splits"
    candidates = sorted(split_dir.glob("norman_simulation_*_0.75.pkl"))
    best_path = None
    best_overlap = -1
    best_seed = None
    for path in candidates:
        if path.name.endswith("_subgroup.pkl"):
            continue
        with open(path, "rb") as handle:
            split = pickle.load(handle)
        test_perts = set(split["test"])
        overlap = len(feature_perts & test_perts)
        if feature_perts == test_perts:
            seed = path.name.replace("norman_simulation_", "").replace("_0.75.pkl", "")
            return path, seed
        if overlap > best_overlap:
            best_overlap = overlap
            best_path = path
            best_seed = path.name.replace("norman_simulation_", "").replace("_0.75.pkl", "")
    if best_path is None:
        raise FileNotFoundError(f"No GEARS split files found under {split_dir}")
    return best_path, best_seed


def build_category_info(feature_df: pd.DataFrame) -> dict[str, dict[str, object]]:
    info: dict[str, dict[str, object]] = {}
    for category, group in feature_df.groupby("category", sort=False):
        perts = group["perturbation"].dropna().astype(str).drop_duplicates().tolist()
        info[category] = {"n": len(perts), "examples": perts}
    return info


def load_counts() -> tuple[pd.DataFrame, dict[str, dict[str, object]], dict]:
    feature_df = pd.read_csv(FEATURE_PATH)
    split_path, split_seed = infer_split_path(feature_df)
    adata = ad.read_h5ad(H5AD_PATH)
    cond_counts = adata.obs["condition"].value_counts()
    cell_type_counts = adata.obs["cell_type"].value_counts()

    with open(split_path, "rb") as handle:
        split = pickle.load(handle)

    rows = []
    label_map = {"train": "Train", "val": "Validation", "test": "Test"}
    for key in ["train", "val", "test"]:
        conds = split[key]
        if key == "test":
            # The current analysis file is the authoritative set of evaluated
            # test perturbations, so use it for the test condition/cell count.
            conds = feature_df["perturbation"].dropna().astype(str).drop_duplicates().tolist()
        n_cells = int(cond_counts.reindex(conds).fillna(0).sum())
        n_conditions = len(conds)
        n_perturbation_conditions = len([c for c in conds if c != "ctrl"])
        rows.append(
            {
                "split": key,
                "label": label_map[key],
                "cells": n_cells,
                "conditions": n_conditions,
                "perturbation_conditions": n_perturbation_conditions,
            }
        )

    summary = {
        "total_cells": int(adata.n_obs),
        "total_conditions": int(adata.obs["condition"].nunique()),
        "total_genes": int(adata.n_vars),
        "cell_type": ", ".join(cell_type_counts.index.astype(str).tolist()),
        "control_cells": int((adata.obs["control"].astype(str) == "1").sum()),
        "split_seed": split_seed,
    }
    return pd.DataFrame(rows), build_category_info(feature_df), summary


def rounded_box(
    ax,
    xy,
    width,
    height,
    facecolor,
    edgecolor=None,
    radius=0.015,
    linewidth=1.0,
    zorder=1,
):
    edgecolor = edgecolor or COLORS["panel_edge"]
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def add_wrapped_text(
    ax,
    x,
    y,
    text,
    width=28,
    size=8,
    color=None,
    weight="normal",
    ha="left",
    va="top",
    line_spacing=1.15,
):
    color = color or COLORS["ink"]
    ax.text(
        x,
        y,
        "\n".join(textwrap.wrap(text, width=width)),
        fontsize=size,
        color=color,
        fontweight=weight,
        ha=ha,
        va=va,
        linespacing=line_spacing,
    )


def arrow(ax, start, end, color=None, lw=1.3, mutation_scale=11, connectionstyle="arc3"):
    color = color or COLORS["muted"]
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=lw,
            color=color,
            shrinkA=4,
            shrinkB=4,
            connectionstyle=connectionstyle,
            zorder=5,
        )
    )


def draw_cell(ax, x, y, r=0.018, fill="#F7F9FB", edge="#52606D", nucleus="#BFD7EA"):
    ax.add_patch(Circle((x, y), r, facecolor=fill, edgecolor=edge, linewidth=0.9, zorder=3))
    ax.add_patch(Circle((x + r * 0.15, y + r * 0.05), r * 0.38, facecolor=nucleus, edgecolor="none", zorder=4))


def draw_gene_chip(ax, x, y, label, seen=True, w=0.047, h=0.024):
    face = COLORS["blue_light"] if seen else "#FFFFFF"
    edge = COLORS["blue"] if seen else COLORS["red"]
    linestyle = "-" if seen else (0, (2, 1.8))
    rounded_box(ax, (x, y), w, h, face, edge, radius=0.008, linewidth=0.9, zorder=4)
    patch = ax.patches[-1]
    patch.set_linestyle(linestyle)
    ax.text(
        x + w / 2,
        y + h / 2,
        label,
        fontsize=7,
        color=COLORS["ink"],
        ha="center",
        va="center",
        zorder=5,
    )


def draw_assay_panel(ax, x, y, w, h, summary):
    rounded_box(ax, (x, y), w, h, COLORS["panel"], COLORS["panel_edge"], radius=0.018, linewidth=1.0)
    ax.text(x + 0.018, y + h - 0.035, "Perturb-seq experiment", fontsize=8.8, fontweight="bold", color=COLORS["ink"], va="top")
    add_wrapped_text(
        ax,
        x + 0.018,
        y + h - 0.062,
        f"Norman benchmark; GEARS-processed A549 cells ({summary['total_cells']:,} single cells).",
        width=35,
        size=6.8,
        color=COLORS["muted"],
    )

    # Cell population.
    cell_y = y + h * 0.50
    for dx, dy in [(0.055, 0.020), (0.090, 0.045), (0.090, -0.005), (0.127, 0.026), (0.127, -0.025), (0.164, 0.005)]:
        draw_cell(ax, x + dx, cell_y + dy, r=0.018)
    ax.text(x + 0.047, y + 0.085, "A549 cell pool", fontsize=7.5, color=COLORS["ink"], ha="left")

    # Guide/perturbation cassette.
    gx = x + 0.205
    gy = y + h * 0.52
    rounded_box(ax, (gx, gy - 0.034), 0.092, 0.068, COLORS["green_light"], COLORS["green"], radius=0.014, linewidth=1.0)
    ax.text(gx + 0.046, gy + 0.014, "CRISPR", fontsize=7.2, fontweight="bold", color=COLORS["green"], ha="center")
    ax.text(gx + 0.046, gy - 0.010, "target\ngene(s)", fontsize=6.2, color=COLORS["ink"], ha="center", va="center", linespacing=1.0)
    arrow(ax, (x + 0.185, cell_y + 0.010), (gx - 0.006, gy), color=COLORS["green"])

    # scRNA-seq readout matrix.
    mx = x + w - 0.120
    my = y + h * 0.31
    rounded_box(ax, (mx, my), 0.095, 0.122, "#FFFFFF", COLORS["panel_edge"], radius=0.010, linewidth=1.0)
    for i in range(5):
        ax.plot([mx + 0.010, mx + 0.085], [my + 0.022 + i * 0.018, my + 0.022 + i * 0.018], color=COLORS["grid"], lw=0.65)
    for j in range(4):
        ax.plot([mx + 0.018 + j * 0.019, mx + 0.018 + j * 0.019], [my + 0.015, my + 0.110], color=COLORS["grid"], lw=0.65)
    ax.text(mx + 0.048, my + 0.136, "single-cell\nexpression", fontsize=6.7, color=COLORS["ink"], ha="center", linespacing=1.0)
    arrow(ax, (gx + 0.098, gy), (mx - 0.006, my + 0.062), color=COLORS["muted"])


def draw_split_panel(ax, x, y, w, h, split_df, summary):
    rounded_box(ax, (x, y), w, h, COLORS["panel"], COLORS["panel_edge"], radius=0.018, linewidth=1.0)
    ax.text(x + 0.018, y + h - 0.035, "GEARS simulation split", fontsize=8.8, fontweight="bold", color=COLORS["ink"], va="top")
    seed_text = f"Current scGPT split; seed {summary['split_seed']}" if summary.get("split_seed") else "Current scGPT split"
    ax.text(x + 0.018, y + h - 0.062, seed_text, fontsize=6.4, color=COLORS["muted"], va="top")

    total_cells = split_df["cells"].sum()
    split_colors = {"Train": COLORS["blue_light"], "Validation": COLORS["amber_light"], "Test": COLORS["red_light"]}
    split_edges = {"Train": COLORS["blue"], "Validation": COLORS["amber"], "Test": COLORS["red"]}
    row_h = 0.070
    y0 = y + h - 0.155
    for i, row in split_df.iterrows():
        yy = y0 - i * (row_h + 0.018)
        rounded_box(
            ax,
            (x + 0.020, yy),
            w - 0.040,
            row_h,
            split_colors[row["label"]],
            split_edges[row["label"]],
            radius=0.014,
            linewidth=1.1,
        )
        ax.text(x + 0.038, yy + row_h - 0.020, row["label"], fontsize=7.5, fontweight="bold", color=split_edges[row["label"]], va="top")
        if row["label"] == "Train" and row["conditions"] != row["perturbation_conditions"]:
            cond_text = f"{int(row['perturbation_conditions'])} perts + ctrl"
        elif row["label"] == "Train":
            cond_text = f"{int(row['perturbation_conditions'])} perts"
        else:
            cond_text = f"{int(row['perturbation_conditions'])} held-out perts"
        ax.text(
            x + 0.150,
            yy + row_h - 0.020,
            f"{row['cells']:,} cells",
            fontsize=7.2,
            color=COLORS["ink"],
            va="top",
        )
        ax.text(
            x + 0.150,
            yy + row_h - 0.047,
            cond_text,
            fontsize=6.5,
            color=COLORS["muted"],
            va="top",
        )
        # Small proportional cell-count bar.
        bar_x = x + w - 0.142
        bar_y = yy + 0.025
        ax.add_patch(Rectangle((bar_x, bar_y), 0.105, 0.010, facecolor="#FFFFFF", edgecolor=COLORS["panel_edge"], linewidth=0.5))
        ax.add_patch(Rectangle((bar_x, bar_y), 0.105 * row["cells"] / total_cells, 0.010, facecolor=split_edges[row["label"]], edgecolor="none"))

    # Keep the split block numeric; category semantics are expanded below.


def draw_category_panel(ax, x, y, w, h, category_info):
    rounded_box(ax, (x, y), w, h, COLORS["panel"], COLORS["panel_edge"], radius=0.018, linewidth=1.0)
    ax.text(x + 0.018, y + h - 0.035, "Held-out perturbation categories in the test split", fontsize=9.2, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(x + 0.018, y + h - 0.062, "Gene-level exposure is defined relative to the training split.", fontsize=6.8, color=COLORS["muted"], va="top")

    cats = [
        ("unseen_single", "Unseen single", COLORS["purple"], COLORS["purple_light"], ["A"], "target not in train"),
        ("combo_seen0", "combo_seen0", COLORS["red"], COLORS["red_light"], ["A", "B"], "0 genes seen"),
        ("combo_seen1", "combo_seen1", COLORS["amber"], COLORS["amber_light"], ["A", "B"], "1 gene seen"),
        ("combo_seen2", "combo_seen2", COLORS["green"], COLORS["green_light"], ["A", "B"], "2 genes seen"),
    ]

    card_w = (w - 0.070) / 2
    card_h = 0.088
    for i, (key, label, edge, face, genes, desc) in enumerate(cats):
        col = i % 2
        row = i // 2
        xx = x + 0.020 + col * (card_w + 0.030)
        yy = y + h - 0.180 - row * (card_h + 0.035)
        count = int(category_info[key]["n"])
        example = category_info[key]["examples"][0]
        rounded_box(ax, (xx, yy), card_w, card_h, face, edge, radius=0.012, linewidth=1.0)
        ax.text(xx + 0.018, yy + card_h - 0.024, label, fontsize=8.0, fontweight="bold", color=edge, va="top")
        ax.text(xx + 0.122, yy + card_h - 0.024, f"n={count}", fontsize=7.6, color=COLORS["ink"], va="top")
        seen_pattern = {
            "unseen_single": [False],
            "combo_seen0": [False, False],
            "combo_seen1": [True, False],
            "combo_seen2": [True, True],
        }[key]
        chip_x = xx + 0.018
        chip_y = yy + 0.018
        for j, seen in enumerate(seen_pattern):
            draw_gene_chip(ax, chip_x + j * 0.045, chip_y, genes[j], seen=seen, w=0.036, h=0.024)
        ax.text(xx + 0.118, yy + 0.043, desc, fontsize=7.1, color=COLORS["muted"], va="center")
        ax.text(xx + 0.118, yy + 0.021, f"example: {example}", fontsize=7.1, color=COLORS["ink"], va="center")

    # Legend for chip fill.
    draw_gene_chip(ax, x + 0.020, y + 0.030, "seen", seen=True, w=0.052, h=0.022)
    draw_gene_chip(ax, x + 0.085, y + 0.030, "unseen", seen=False, w=0.065, h=0.022)
    ax.text(x + 0.165, y + 0.041, "gene observed in training split", fontsize=6.9, color=COLORS["muted"], va="center")


def draw_model_panel(ax, x, y, w, h, summary):
    rounded_box(ax, (x, y), w, h, COLORS["panel"], COLORS["panel_edge"], radius=0.018, linewidth=1.0)
    ax.text(x + 0.018, y + h - 0.035, "scGPT perturbation model", fontsize=8.8, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(x + 0.018, y + h - 0.062, "Fine-tune, select, and evaluate by split", fontsize=6.4, color=COLORS["muted"], va="top")

    # Input token block.
    in_x = x + 0.026
    in_y = y + h - 0.178
    input_w = 0.092
    rounded_box(ax, (in_x, in_y), input_w, 0.076, COLORS["slate_light"], COLORS["panel_edge"], radius=0.014, linewidth=0.9)
    ax.text(in_x + input_w / 2, in_y + 0.057, "input", fontsize=6.9, fontweight="bold", color=COLORS["ink"], ha="center")
    for i, label in enumerate(["gene ids", "expression", "perturb flag"]):
        ax.text(in_x + 0.015, in_y + 0.038 - i * 0.017, label, fontsize=5.9, color=COLORS["muted"], va="center")

    # Output block.
    out_x = x + w - 0.092
    out_y = in_y
    output_w = 0.074
    rounded_box(ax, (out_x, out_y), output_w, 0.076, COLORS["blue_light"], COLORS["blue"], radius=0.014, linewidth=0.9)
    ax.text(out_x + output_w / 2, out_y + 0.057, "prediction", fontsize=6.2, fontweight="bold", color=COLORS["blue"], ha="center")
    ax.text(out_x + output_w / 2, out_y + 0.030, "perturbed\nexpression", fontsize=5.5, color=COLORS["ink"], ha="center", va="center", linespacing=1.0)
    arrow(ax, (in_x + input_w + 0.006, in_y + 0.038), (out_x - 0.006, out_y + 0.038), color=COLORS["blue"])
    ax.text((in_x + input_w + out_x) / 2, in_y + 0.065, "Transformer\nencoder", fontsize=5.3, fontweight="bold", color=COLORS["blue"], ha="center", va="center", linespacing=0.95)

    # Evaluation metric block.
    ev_x = x + 0.026
    ev_y = y + 0.058
    rounded_box(ax, (ev_x, ev_y), w - 0.052, 0.070, COLORS["green_light"], COLORS["green"], radius=0.015, linewidth=1.0)
    ax.text(ev_x + 0.015, ev_y + 0.050, "Reliability readout", fontsize=6.8, fontweight="bold", color=COLORS["green"], va="top")
    add_wrapped_text(
        ax,
        ev_x + 0.015,
        ev_y + 0.030,
        "Predicted vs observed delta expression is summarized per held-out perturbation.",
        width=44,
        size=5.8,
        color=COLORS["ink"],
    )

    # Summary chips.
    chip_y = y + 0.022
    chips = [
        f"{summary['total_conditions']} conditions",
        f"{summary['total_genes']:,} genes",
        f"{summary['cell_type']} cells",
    ]
    cx = x + 0.026
    for chip in chips:
        chip_w = 0.070 + 0.003 * max(0, len(chip) - 8)
        rounded_box(ax, (cx, chip_y), chip_w, 0.030, "#FFFFFF", COLORS["panel_edge"], radius=0.010, linewidth=0.7)
        ax.text(cx + chip_w / 2, chip_y + 0.015, chip, fontsize=6.8, color=COLORS["muted"], ha="center", va="center")
        cx += chip_w + 0.012


def build_figure() -> None:
    setup_matplotlib()
    split_df, category_info, summary = load_counts()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    split_df.to_csv(OUT_DIR / "norman_gears_current_split_counts.csv", index=False)
    cat_rows = []
    for key, vals in category_info.items():
        cat_rows.append({"category": key, "n": vals["n"], "examples": "; ".join(vals["examples"][:8])})
    pd.DataFrame(cat_rows).to_csv(OUT_DIR / "norman_gears_current_test_category_examples.csv", index=False)

    fig, ax = plt.subplots(figsize=(12.6, 7.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.035,
        0.965,
        "GEARS-processed Norman Perturb-seq benchmark for scGPT perturbation modeling",
        fontsize=12,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
    )
    ax.text(
        0.035,
        0.928,
        "A549 Perturb-seq cells are split by perturbation condition; held-out categories test whether target genes were observed during training.",
        fontsize=7.5,
        color=COLORS["muted"],
        va="top",
    )

    assay = (0.035, 0.565, 0.390, 0.320)
    split = (0.455, 0.565, 0.230, 0.320)
    model = (0.715, 0.565, 0.250, 0.320)
    categories = (0.035, 0.080, 0.930, 0.380)

    draw_assay_panel(ax, *assay, summary)
    draw_split_panel(ax, *split, split_df, summary)
    draw_model_panel(ax, *model, summary)
    draw_category_panel(ax, *categories, category_info)

    # Cross-panel flow arrows.
    arrow(ax, (assay[0] + assay[2] + 0.004, assay[1] + 0.160), (split[0] - 0.006, split[1] + 0.160), color=COLORS["muted"], lw=1.2)
    arrow(ax, (split[0] + split[2] + 0.004, split[1] + 0.170), (model[0] - 0.006, model[1] + 0.170), color=COLORS["blue"], lw=1.2)
    ax.text(0.440, 0.728, "processed\nbenchmark", fontsize=5.4, color=COLORS["muted"], ha="center", va="center")

    fig.savefig(OUT_DIR / "norman_gears_scgpt_data_overview.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "norman_gears_scgpt_data_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved overview figure to {OUT_DIR}")


if __name__ == "__main__":
    build_figure()
