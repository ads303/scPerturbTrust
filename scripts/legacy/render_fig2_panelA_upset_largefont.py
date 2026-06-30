from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA = Path("/Users/adityasriram/Documents/AIM3/perturbations+features_scgpt.csv")
OUT_DIR = Path("fig2_panel_a_upset_largefont")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PDF = OUT_DIR / "Fig2_panelA_upset_perturbations_largefont.pdf"
OUT_PNG = OUT_DIR / "Fig2_panelA_upset_perturbations_largefont.png"
OUT_SVG = OUT_DIR / "Fig2_panelA_upset_perturbations_largefont.svg"

FEATURES = [
    "is_combo",
    "category_unseen_single",
    "category_combo_seen0",
    "category_combo_seen1",
    "category_combo_seen2",
    "is_mitochondrial",
    "is_nucleus_chromatin",
    "is_nucleolus_nuclear_body",
    "is_rnp_translation_complex",
    "is_cytosol_cytoplasm",
    "is_cytoskeleton_centrosome",
    "is_plasma_membrane_surface",
    "is_endomembrane_vesicle",
    "is_extracellular_matrix",
    "cc_rich",
    "cc_compartment_diverse",
]


def main():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.8,
        }
    )

    df = pd.read_csv(DATA)
    df = df.drop_duplicates(subset=["perturbation"]).reset_index(drop=True)
    df["is_combo"] = df["perturbation"].astype(str).str.contains(r"\+", regex=True)

    bool_df = df[FEATURES].fillna(False).astype(bool)
    set_sizes = bool_df.sum(axis=0)
    row_order = set_sizes.sort_values(ascending=True).index.tolist()

    combos = (
        bool_df.groupby(FEATURES, dropna=False)
        .size()
        .reset_index(name="count")
        .query("count > 0")
        .copy()
    )
    combos["degree"] = combos[FEATURES].sum(axis=1)
    combos = combos.sort_values(
        by=["count", "degree"] + row_order,
        ascending=[False, False] + [False] * len(row_order),
        kind="mergesort",
    ).reset_index(drop=True)

    n_cols = len(combos)
    n_rows = len(row_order)
    x = np.arange(n_cols)
    y = np.arange(n_rows)

    fig = plt.figure(figsize=(32, 8.4), dpi=300)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=3,
        width_ratios=[1.55, 4.9, 23],
        height_ratios=[2.25, 6],
        wspace=0.02,
        hspace=0.08,
    )

    ax_empty = fig.add_subplot(gs[0, 0:2])
    ax_bar = fig.add_subplot(gs[0, 2])
    ax_set = fig.add_subplot(gs[1, 0])
    ax_labels = fig.add_subplot(gs[1, 1])
    ax_matrix = fig.add_subplot(gs[1, 2])

    ax_empty.axis("off")

    # Top intersection-size bars.
    ax_bar.bar(x, combos["count"], color="black", width=0.56, linewidth=0)
    for xi, val in zip(x, combos["count"]):
        ax_bar.text(
            xi,
            val + 0.12,
            f"{int(val)}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
    ax_bar.set_ylabel("Intersection size", fontsize=14)
    ax_bar.set_xlim(-0.8, n_cols - 0.2)
    ax_bar.set_ylim(0, max(combos["count"]) + 1.5)
    ax_bar.tick_params(axis="y", labelsize=11, length=3)
    ax_bar.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_bar.grid(axis="y", color="#d0d0d0", linewidth=0.8)
    ax_bar.set_axisbelow(True)
    ax_bar.spines[["top", "right", "bottom"]].set_visible(False)

    # Alternating row bands behind the matrix.
    for i in range(n_rows):
        if i % 2 == 0:
            ax_matrix.axhspan(i - 0.5, i + 0.5, color="#f0f0f0", zorder=0)
            ax_labels.axhspan(i - 0.5, i + 0.5, color="#f0f0f0", zorder=0)
            ax_set.axhspan(i - 0.5, i + 0.5, color="#f0f0f0", zorder=0)

    # Membership matrix dots and connecting lines.
    dot_size = 72
    ax_matrix.scatter(
        np.repeat(x, n_rows),
        np.tile(y, n_cols),
        s=dot_size,
        color="#d0d0d0",
        edgecolor="none",
        zorder=1,
    )
    for j, row in combos.iterrows():
        active = [i for i, feat in enumerate(row_order) if bool(row[feat])]
        if len(active) >= 2:
            ax_matrix.plot(
                [j, j],
                [min(active), max(active)],
                color="black",
                linewidth=1.5,
                zorder=2,
            )
        if active:
            ax_matrix.scatter(
                [j] * len(active),
                active,
                s=dot_size,
                color="black",
                edgecolor="none",
                zorder=3,
            )

    ax_matrix.set_xlim(-0.8, n_cols - 0.2)
    ax_matrix.set_ylim(n_rows - 0.4, -0.6)
    ax_matrix.set_yticks([])
    ax_matrix.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_matrix.spines[:].set_visible(False)

    # Dedicated feature-label axis keeps enlarged text away from set-size bars.
    ax_labels.set_xlim(0, 1)
    ax_labels.set_ylim(n_rows - 0.4, -0.6)
    ax_labels.set_xticks([])
    ax_labels.set_yticks([])
    for yi, feat in zip(y, row_order):
        ax_labels.text(
            0.02,
            yi,
            f"{int(set_sizes[feat])}",
            ha="left",
            va="center",
            fontsize=11.5,
            fontweight="bold",
        )
        ax_labels.text(
            0.98,
            yi,
            feat,
            ha="right",
            va="center",
            fontsize=12.5,
        )
    ax_labels.spines[:].set_visible(False)

    # Left set-size bars.
    ax_set.barh(
        y,
        [set_sizes[feat] for feat in row_order],
        color="black",
        height=0.56,
        linewidth=0,
    )
    ax_set.set_ylim(n_rows - 0.4, -0.6)
    ax_set.set_xlim(max(set_sizes) * 1.25, 0)
    ax_set.set_yticks([])
    ax_set.tick_params(axis="x", labelsize=10)
    ax_set.spines[["top", "right", "left"]].set_visible(False)

    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.07, top=0.97)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_SVG, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")

    print(OUT_PDF.resolve())
    print(OUT_SVG.resolve())
    print(OUT_PNG.resolve())


if __name__ == "__main__":
    main()
