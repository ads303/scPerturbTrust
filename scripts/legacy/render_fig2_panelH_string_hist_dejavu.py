from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


LINKS = Path("/Users/adityasriram/Downloads/9606.protein.links.detailed.v12.0.txt.gz")
ALIASES = Path("/Users/adityasriram/Downloads/9606.protein.aliases.v12.0.txt.gz")

OUT_PDF = Path("/Users/adityasriram/Downloads/Fig2_panelH_string_neighborhood_degree_DejaVuSans.pdf")
OUT_PNG = Path("/Users/adityasriram/Downloads/Fig2_panelH_string_neighborhood_degree_DejaVuSans.png")
PREVIEW = Path("/private/tmp/Fig2_panelH_string_neighborhood_degree_DejaVuSans_preview.png")


def build_string_to_gene() -> dict[str, str]:
    aliases = pd.read_csv(ALIASES, sep="\t")
    hgnc = aliases[aliases["source"] == "Ensembl_HGNC_symbol"]
    fallback = aliases[aliases["source"] == "UniProt_GN_Name"]

    string_to_gene = dict(zip(hgnc["#string_protein_id"], hgnc["alias"]))
    for pid, gene in zip(fallback["#string_protein_id"], fallback["alias"]):
        if pid not in string_to_gene:
            string_to_gene[pid] = gene
    return string_to_gene


def compute_string_degree(string_to_gene: dict[str, str]) -> pd.DataFrame:
    counts: Counter[str] = Counter()
    usecols = ["protein1", "protein2", "combined_score"]

    for chunk in pd.read_csv(
        LINKS,
        sep=" ",
        usecols=usecols,
        chunksize=1_000_000,
    ):
        # Notebook logic: combined_score was divided by 1000, then thresholded at >= 0.9.
        chunk = chunk.loc[chunk["combined_score"] >= 900, ["protein1", "protein2"]]
        if chunk.empty:
            continue

        gene1 = chunk["protein1"].map(string_to_gene)
        gene2 = chunk["protein2"].map(string_to_gene)
        mapped_gene1 = gene1[gene1.notna() & gene2.notna()]
        counts.update(mapped_gene1.astype(str))

    return pd.DataFrame(
        {"gene": list(counts.keys()), "string_neighborhood_degree": list(counts.values())}
    )


def main() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.sans-serif": ["DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )

    string_to_gene = build_string_to_gene()
    string_degree_df = compute_string_degree(string_to_gene)
    string_degree_df["log10_string_neighborhood_degree"] = np.log10(
        string_degree_df["string_neighborhood_degree"] + 1
    )

    fig, ax = plt.subplots(figsize=(5, 5), dpi=300)
    sns.histplot(
        data=string_degree_df,
        x="log10_string_neighborhood_degree",
        ax=ax,
        color="skyblue",
        kde=True,
        bins=30,
    )
    ax.set_title("STRING Neighborhood Degree (≥0.9)\nAll Human Genes", fontsize=12)
    ax.set_xlabel("log10(Degree + 1)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="both", labelsize=10)

    fig.tight_layout()
    fig.savefig(OUT_PDF, bbox_inches="tight", transparent=True)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", transparent=True)
    fig.savefig(PREVIEW, dpi=220, bbox_inches="tight", transparent=True)

    print(f"genes={len(string_degree_df)}")
    print(OUT_PDF)
    print(OUT_PNG)


if __name__ == "__main__":
    main()
