from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


OUT_DIR = Path("fig2_tf_target_count_dejavu")
OUT_DIR.mkdir(parents=True, exist_ok=True)

STRING_LINKS = Path("/Users/adityasriram/Downloads/9606.protein.links.detailed.v12.0.txt.gz")
STRING_ALIASES = Path("/Users/adityasriram/Downloads/9606.protein.aliases.v12.0.txt.gz")
STRING_THRESHOLD = 0.9


def load_collectri() -> pd.DataFrame:
    cache_path = OUT_DIR / "collectri_human_academic.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)

    import decoupler as dc

    collectri = dc.op.collectri(organism="human", license="academic", verbose=False)
    collectri.to_csv(cache_path, index=False)
    return collectri


def load_string_degree() -> pd.DataFrame:
    cache_path = OUT_DIR / "string_degree_human_thr_0.9.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)

    string_raw = pd.read_csv(
        STRING_LINKS,
        sep=" ",
        usecols=["protein1", "protein2", "combined_score"],
    )
    string_raw["combined_score"] = string_raw["combined_score"] / 1000.0

    aliases = pd.read_csv(
        STRING_ALIASES,
        sep="\t",
        usecols=["#string_protein_id", "alias", "source"],
    )
    hgnc = aliases[aliases["source"] == "Ensembl_HGNC_symbol"]
    fallback = aliases[aliases["source"] == "UniProt_GN_Name"]

    string_to_gene = dict(zip(hgnc["#string_protein_id"], hgnc["alias"]))
    for protein_id, gene in zip(fallback["#string_protein_id"], fallback["alias"]):
        if protein_id not in string_to_gene:
            string_to_gene[protein_id] = gene

    string_edges = string_raw[string_raw["combined_score"] >= STRING_THRESHOLD].copy()
    string_edges["gene1"] = string_edges["protein1"].map(string_to_gene)
    string_edges["gene2"] = string_edges["protein2"].map(string_to_gene)
    string_edges = string_edges.dropna(subset=["gene1", "gene2"])

    string_degree = string_edges.groupby("gene1").size().reset_index()
    string_degree.columns = ["gene", "string_neighborhood_degree"]
    string_degree.to_csv(cache_path, index=False)
    return string_degree


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.titlesize": 18,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "axes.linewidth": 1.2,
        }
    )
    sns.set_theme(style="white", rc={"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]})

    string_degree = load_string_degree()
    collectri = load_collectri()
    collectri["source"] = collectri["source"].astype(str).str.strip()
    tf_counts = (
        collectri["source"]
        .value_counts()
        .rename_axis("gene")
        .reset_index(name="tf_target_count")
    )

    all_human_genes = sorted(set(string_degree["gene"]).union(set(tf_counts["gene"])))
    plot_df = pd.DataFrame({"gene": all_human_genes})
    plot_df = plot_df.merge(string_degree, on="gene", how="left")
    plot_df = plot_df.merge(tf_counts, on="gene", how="left")
    plot_df["string_neighborhood_degree"] = plot_df["string_neighborhood_degree"].fillna(0).astype(float)
    plot_df["tf_target_count"] = plot_df["tf_target_count"].fillna(0).astype(float)
    plot_df["log10_string_neighborhood_degree"] = np.log10(plot_df["string_neighborhood_degree"] + 1)
    plot_df["log10_tf_target_count"] = np.log10(plot_df["tf_target_count"] + 1)
    plot_df.to_csv(OUT_DIR / "fig2_tf_target_count_all_human_genes_data.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=300)
    sns.histplot(
        data=plot_df,
        x="log10_tf_target_count",
        color="lightgreen",
        edgecolor="black",
        linewidth=1.2,
        kde=True,
        bins=30,
        ax=ax,
    )

    ax.set_title("TF Target Count (CollecTRI)\nAll Human Genes", pad=12)
    ax.set_xlabel("log10(Number of Targets + 1)", labelpad=8)
    ax.set_ylabel("Count", labelpad=8)
    ax.grid(axis="y", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", width=1.2, length=5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "Fig2_TF_target_count_CollecTRI_AllHumanGenes_DejaVuSans.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "Fig2_TF_target_count_CollecTRI_AllHumanGenes_DejaVuSans.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved outputs to {OUT_DIR.resolve()}")
    print(f"n genes: {len(plot_df):,}")
    print(f"n TFs with targets in CollecTRI among gene universe: {(plot_df['tf_target_count'] > 0).sum():,}")


if __name__ == "__main__":
    main()
