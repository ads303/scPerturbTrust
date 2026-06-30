from __future__ import annotations

from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


DATA = Path("/Users/adityasriram/Documents/AIM3/df_scgpt_with_string_thresholds_and_genaishap_features_FULL.csv")
OUT_DIR = Path("fig3_panel_a_clustermap")
OUT_DIR.mkdir(exist_ok=True)

OUT_PDF = OUT_DIR / "Fig3_panelA_feature_correlation_clustermap_DejaVuSans.pdf"
OUT_PNG = OUT_DIR / "Fig3_panelA_feature_correlation_clustermap_DejaVuSans.png"
OUT_SVG = OUT_DIR / "Fig3_panelA_feature_correlation_clustermap_DejaVuSans.svg"


FEATURE_COLS = [
    "category_unseen_single",
    "category_combo_seen0",
    "category_combo_seen1",
    "category_combo_seen2",
    "cc_rich",
    "cc_compartment_diverse",
    "is_mitochondrial",
    "is_nucleus_chromatin",
    "is_nucleolus_nuclear_body",
    "is_rnp_translation_complex",
    "is_cytosol_cytoplasm",
    "is_cytoskeleton_centrosome",
    "is_plasma_membrane_surface",
    "is_endomembrane_vesicle",
    "is_extracellular_matrix",
    "is_other_component_or_complex",
    "tf_target_count_sum_collectri",
    "string_neighborhood_degree_sum_thr_0.9",
]


def display_label(name: str) -> str:
    if name.startswith("category_"):
        return f"is_{name}"
    if name == "string_neighborhood_degree_sum_thr_0.9":
        return "string_degree_highconfidence"
    return name


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )

    df = pd.read_csv(DATA)
    df = df[df["model_name"].astype(str) == "scgpt"].copy()
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")

    df_numeric = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    corr_matrix = df_numeric.corr(method="pearson")
    corr_matrix = corr_matrix.rename(index=display_label, columns=display_label)

    sns.set_theme(style="white", font="DejaVu Sans", rc={
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    g = sns.clustermap(
        corr_matrix,
        cmap="vlag",
        center=0,
        linewidths=0.3,
        figsize=(16, 13),
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8.5, "fontfamily": "DejaVu Sans"},
        cbar_kws={"label": "Pearson Correlation", "orientation": "horizontal"},
        cbar_pos=(0.035, 0.030, 0.125, 0.022),
        method="average",
        metric="correlation",
        row_cluster=True,
        col_cluster=False,
    )

    g.ax_heatmap.set_xticklabels(
        g.ax_heatmap.get_xticklabels(),
        rotation=90,
        fontsize=11,
        fontfamily="DejaVu Sans",
    )
    g.ax_heatmap.set_yticklabels(
        g.ax_heatmap.get_yticklabels(),
        rotation=0,
        fontsize=11,
        fontfamily="DejaVu Sans",
    )

    g.ax_cbar.set_xlabel("Pearson Correlation", fontsize=10.5, fontfamily="DejaVu Sans", labelpad=5)
    g.ax_cbar.tick_params(labelsize=10, pad=2)
    for label in g.ax_cbar.get_xticklabels():
        label.set_fontfamily("DejaVu Sans")

    g.fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.1)
    g.fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.1)
    g.fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0.1)
    plt.close(g.fig)

    print(OUT_PDF.resolve())
    print(OUT_PNG.resolve())
    print(OUT_SVG.resolve())


if __name__ == "__main__":
    main()
