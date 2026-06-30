from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, ranksums


ROOT = Path(__file__).resolve().parent
DATA_PATH = Path("/Users/adityasriram/Documents/AIM3/df_scgpt_with_string_thresholds_and_genaishap_features_FULL.csv")
HOUSEKEEPING_PATHS = [
    Path("/Users/adityasriram/Documents/AIM3/FIG1-2-3-AIM3-paper1/housekeeping_gene_symbols.csv"),
    Path("/Users/adityasriram/Documents/AIM3/FIG1-2-3-AIM3-paper1/FIG1_housekeeping_gene_symbols.csv"),
    Path("/Users/adityasriram/Documents/AIM3/housekeeping_gene_symbols.csv"),
]
OUT_DIR = ROOT / "fig2_housekeeping_boxplot_category_style"

METRIC = "pearson_corr"


def p_to_stars(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "ns"


def format_p(p: float) -> str:
    if p < 1e-3:
        return f"{p:.1e}"
    return f"{p:.3f}"


def parse_perturbation_genes(pert: object) -> list[str]:
    if pd.isna(pert):
        return []
    return [
        g.strip()
        for g in str(pert).split("+")
        if g.strip() and g.strip().lower() != "ctrl"
    ]


def rank_biserial(in_values: np.ndarray, out_values: np.ndarray) -> float:
    if len(in_values) == 0 or len(out_values) == 0:
        return np.nan
    u_stat, _ = mannwhitneyu(in_values, out_values, alternative="two-sided")
    return float(2.0 * u_stat / (len(in_values) * len(out_values)) - 1.0)


def add_bracket(ax, x1: float, x2: float, y: float, h: float, text: str, fontsize: float = 10.5) -> None:
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.4, c="black", clip_on=False)
    ax.text(
        (x1 + x2) / 2,
        y + h,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        linespacing=1.05,
        clip_on=False,
    )


def load_housekeeping_symbols() -> set[str]:
    hk_path = next((path for path in HOUSEKEEPING_PATHS if path.exists()), None)
    if hk_path is None:
        searched = "\n".join(str(path) for path in HOUSEKEEPING_PATHS)
        raise FileNotFoundError(f"Could not find housekeeping gene-symbol file. Searched:\n{searched}")

    hk = pd.read_csv(hk_path)
    if "gene_symbol" in hk.columns:
        gene_col = "gene_symbol"
    else:
        gene_col = hk.columns[0]
    return set(hk[gene_col].astype(str).str.strip())


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    housekeeping_set = load_housekeeping_symbols()

    df = pd.read_csv(DATA_PATH)
    df = df[df["model_name"].astype(str) == "scgpt"].copy()
    df[METRIC] = pd.to_numeric(df[METRIC], errors="coerce")
    df["perturbed_genes"] = df["perturbation"].apply(parse_perturbation_genes)
    df["is_housekeeping"] = df["perturbed_genes"].apply(
        lambda genes: int(any(g in housekeeping_set for g in genes))
    )
    df["membership"] = df["is_housekeeping"].map({1: "In", 0: "Out"})

    in_values = df.loc[df["is_housekeeping"] == 1, METRIC].dropna().astype(float).to_numpy()
    out_values = df.loc[df["is_housekeeping"] == 0, METRIC].dropna().astype(float).to_numpy()

    z_stat, p_value = ranksums(in_values, out_values)
    rg = rank_biserial(in_values, out_values)
    stars = p_to_stars(float(p_value))

    stats = pd.DataFrame(
        [
            {
                "feature": "is_housekeeping",
                "label": "housekeeping genes",
                "n_in": len(in_values),
                "n_out": len(out_values),
                "rank_sum_z": float(z_stat),
                "p_value": float(p_value),
                "rank_biserial_rg": rg,
                "stars": stars,
                "median_in": float(np.nanmedian(in_values)),
                "median_out": float(np.nanmedian(out_values)),
            }
        ]
    )

    sns.set(style="ticks", context="notebook")
    default_colors = sns.color_palette(n_colors=2)
    palette = {"In": default_colors[1], "Out": default_colors[0]}
    order = ["In", "Out"]

    fig, ax = plt.subplots(figsize=(5.8, 6.2), dpi=300)

    sns.boxplot(
        data=df,
        x="membership",
        y=METRIC,
        order=order,
        palette=palette,
        width=0.42,
        showfliers=False,
        boxprops={"zorder": 2},
        medianprops={"color": "black"},
        ax=ax,
    )

    sns.stripplot(
        data=df,
        x="membership",
        y=METRIC,
        order=order,
        palette=palette,
        jitter=0.16,
        size=4,
        alpha=0.6,
        linewidth=0.5,
        edgecolor="black",
        ax=ax,
        zorder=10,
    )

    ax.set_title("scGPT Pearson correlation by housekeeping-gene membership")
    ax.set_xlabel("")
    ax.set_ylabel("Pearson correlation")

    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    y = max(float(np.nanmax(in_values)), float(np.nanmax(out_values))) + 0.045 * y_range
    h = 0.02 * y_range
    text = f"{stars}\np={format_p(float(p_value))}\nrg={rg:+.2f}"
    add_bracket(ax, 0, 1, y, h, text, fontsize=10.5)
    ax.set_ylim(y_min, y_max + 0.22 * y_range)

    ax.text(
        0,
        -0.135,
        f"n={len(in_values)}",
        ha="center",
        va="top",
        transform=ax.get_xaxis_transform(),
        fontsize=9.5,
        clip_on=False,
    )
    ax.text(
        1,
        -0.135,
        f"n={len(out_values)}",
        ha="center",
        va="top",
        transform=ax.get_xaxis_transform(),
        fontsize=9.5,
        clip_on=False,
    )

    sns.despine(ax=ax)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.18)

    fig.savefig(OUT_DIR / "fig2_scgpt_housekeeping_boxplot_category_style.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_scgpt_housekeeping_boxplot_category_style.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    stats.to_csv(OUT_DIR / "fig2_scgpt_housekeeping_boxplot_stats_category_style.csv", index=False)
    print(f"Saved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
