from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

ALL_HUMAN_FEATURES = Path("/Users/adityasriram/Documents/AIM3/all_human_genes_binary_feature_matrix.csv")
COLLECTRI = ROOT / "fig2_tf_target_count_dejavu" / "collectri_human_academic.csv"
STRING_LINKS = Path("/Users/adityasriram/Downloads/9606.protein.links.detailed.v12.0.txt.gz")
STRING_ALIASES = Path("/Users/adityasriram/Downloads/9606.protein.aliases.v12.0.txt.gz")
EXISTING_STRING_DEGREE = ROOT / "fig2_tf_target_count_dejavu" / "string_degree_human_thr_0.9.csv"

OUT_DIR = ROOT / "all_human_gene_connectivity"
OUT_XLSX = OUT_DIR / "all_human_gene_TF_STRING_connectivity.xlsx"
OUT_CSV = OUT_DIR / "all_human_gene_TF_STRING_connectivity_with_status.csv"


def clean_gene(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip()


def load_all_gene_universe() -> pd.DataFrame:
    features = pd.read_csv(ALL_HUMAN_FEATURES, usecols=["gene"])
    features["gene"] = clean_gene(features["gene"])
    features = features.loc[features["gene"].ne("")].drop_duplicates()

    collectri = pd.read_csv(COLLECTRI, usecols=["source", "target"])
    collectri_genes = pd.concat(
        [
            clean_gene(collectri["source"]),
            clean_gene(collectri["target"]),
        ],
        ignore_index=True,
    )

    existing_string = pd.read_csv(EXISTING_STRING_DEGREE, usecols=["gene"])
    string_genes = clean_gene(existing_string["gene"])

    genes = (
        pd.concat([features["gene"], collectri_genes, string_genes], ignore_index=True)
        .dropna()
        .astype(str)
        .str.strip()
    )
    genes = genes[genes.ne("")]
    return pd.DataFrame({"gene": sorted(genes.drop_duplicates())})


def compute_collectri_tf_target_counts() -> pd.DataFrame:
    collectri = pd.read_csv(COLLECTRI, usecols=["source", "target"])
    collectri["source"] = clean_gene(collectri["source"])
    collectri["target"] = clean_gene(collectri["target"])
    collectri = collectri.loc[collectri["source"].ne("") & collectri["target"].ne("")]

    counts = (
        collectri.drop_duplicates(subset=["source", "target"])
        .groupby("source")["target"]
        .nunique()
        .rename("tf_target_count_collectri")
        .reset_index()
        .rename(columns={"source": "gene"})
    )
    source_genes = pd.DataFrame({"gene": sorted(collectri["source"].drop_duplicates())})
    source_genes["in_collectri_as_tf_source"] = True

    target_genes = pd.DataFrame({"gene": sorted(collectri["target"].drop_duplicates())})
    target_genes["in_collectri_as_target"] = True

    roles = source_genes.merge(target_genes, on="gene", how="outer")
    return counts.merge(roles, on="gene", how="outer")


def build_string_to_gene() -> dict[str, str]:
    aliases = pd.read_csv(STRING_ALIASES, sep="\t")
    aliases["alias"] = clean_gene(aliases["alias"])
    aliases["#string_protein_id"] = clean_gene(aliases["#string_protein_id"])

    hgnc = aliases.loc[aliases["source"].eq("Ensembl_HGNC_symbol")]
    fallback = aliases.loc[aliases["source"].eq("UniProt_GN_Name")]

    string_to_gene = dict(zip(hgnc["#string_protein_id"], hgnc["alias"]))
    for pid, gene in zip(fallback["#string_protein_id"], fallback["alias"]):
        if pid not in string_to_gene and gene:
            string_to_gene[pid] = gene
    return string_to_gene


def compute_string_degree_thr_09(string_to_gene: dict[str, str]) -> pd.DataFrame:
    counts: Counter[str] = Counter()
    usecols = ["protein1", "protein2", "combined_score"]

    for chunk in pd.read_csv(
        STRING_LINKS,
        sep=" ",
        usecols=usecols,
        chunksize=1_000_000,
    ):
        chunk = chunk.loc[chunk["combined_score"] >= 900, ["protein1", "protein2"]]
        if chunk.empty:
            continue

        gene1 = chunk["protein1"].map(string_to_gene)
        gene2 = chunk["protein2"].map(string_to_gene)
        mapped = gene1[gene1.notna() & gene2.notna()].astype(str).str.strip()
        counts.update(mapped[mapped.ne("")])

    return pd.DataFrame(
        {
            "gene": list(counts.keys()),
            "string_degree_thr_0_9": list(counts.values()),
        }
    )


def describe_numeric(df: pd.DataFrame, col: str) -> dict[str, float | int | str]:
    values = pd.to_numeric(df[col], errors="coerce").fillna(0)
    nonzero = values[values > 0]
    return {
        "metric": col,
        "n_genes": int(values.shape[0]),
        "n_nonzero": int((values > 0).sum()),
        "percent_nonzero": float((values > 0).mean() * 100),
        "min": float(values.min()),
        "median": float(values.median()),
        "mean": float(values.mean()),
        "max": float(values.max()),
        "p90": float(values.quantile(0.90)),
        "p95": float(values.quantile(0.95)),
        "p99": float(values.quantile(0.99)),
        "nonzero_median": float(nonzero.median()) if len(nonzero) else 0.0,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    genes = load_all_gene_universe()
    tf_counts = compute_collectri_tf_target_counts()
    string_to_gene = build_string_to_gene()
    string_degree = compute_string_degree_thr_09(string_to_gene)

    out = genes.merge(tf_counts, on="gene", how="left").merge(string_degree, on="gene", how="left")
    out["tf_target_count_collectri"] = out["tf_target_count_collectri"].fillna(0).astype(int)
    out["in_collectri_as_tf_source"] = out["in_collectri_as_tf_source"].fillna(False).astype(bool)
    out["in_collectri_as_target"] = out["in_collectri_as_target"].fillna(False).astype(bool)
    out["in_collectri_any_role"] = out["in_collectri_as_tf_source"] | out["in_collectri_as_target"]
    out["tf_connectivity_status"] = np.select(
        [
            out["in_collectri_as_tf_source"] & out["tf_target_count_collectri"].gt(0),
            out["in_collectri_as_tf_source"] & out["tf_target_count_collectri"].eq(0),
            out["in_collectri_as_target"],
        ],
        [
            "tf_source_with_targets",
            "tf_source_with_zero_targets",
            "not_tf_source_present_as_target",
        ],
        default="not_in_collectri",
    )

    out["string_degree_thr_0_9"] = out["string_degree_thr_0_9"].fillna(0).astype(int)
    string_gene_symbols = {g for g in string_to_gene.values() if isinstance(g, str) and g.strip()}
    out["in_string_alias_map"] = out["gene"].isin(string_gene_symbols)
    out["string_connectivity_status"] = np.select(
        [
            out["string_degree_thr_0_9"].gt(0),
            out["in_string_alias_map"],
        ],
        [
            "high_confidence_partners_present",
            "in_string_mapping_no_high_confidence_partners",
        ],
        default="not_in_string_mapping",
    )

    out["log10_tf_target_count_collectri_plus1"] = np.log10(out["tf_target_count_collectri"] + 1)
    out["log10_string_degree_thr_0_9_plus1"] = np.log10(out["string_degree_thr_0_9"] + 1)
    out["has_collectri_tf_targets"] = out["tf_target_count_collectri"].gt(0)
    out["has_string_degree_thr_0_9"] = out["string_degree_thr_0_9"].gt(0)

    out = out[
        [
            "gene",
            "tf_target_count_collectri",
            "log10_tf_target_count_collectri_plus1",
            "has_collectri_tf_targets",
            "in_collectri_as_tf_source",
            "in_collectri_as_target",
            "in_collectri_any_role",
            "tf_connectivity_status",
            "string_degree_thr_0_9",
            "log10_string_degree_thr_0_9_plus1",
            "has_string_degree_thr_0_9",
            "in_string_alias_map",
            "string_connectivity_status",
        ]
    ].sort_values("gene")

    summary = pd.DataFrame(
        [
            describe_numeric(out, "tf_target_count_collectri"),
            describe_numeric(out, "string_degree_thr_0_9"),
        ]
    )

    source_notes = pd.DataFrame(
        {
            "field": [
                "gene_universe",
                "tf_target_count_collectri",
                "string_degree_thr_0_9",
                "tf_connectivity_status",
                "string_connectivity_status",
                "log_transform",
                "missing_resource_values",
            ],
            "definition": [
                "Union of the all-human-gene GO cellular-component feature matrix used for Fig. 2 and genes present in local CollecTRI/STRING resources.",
                "Number of unique CollecTRI target genes for which the listed gene appears as the transcription-factor source.",
                "Number of high-confidence STRING v12 human interaction partners, using combined_score >= 900, equivalent to STRING confidence >= 0.9.",
                "Role-aware interpretation of TF-target count. Genes with count 0 are labeled as not a TF source but present as target, not in CollecTRI, or source with zero targets if such rows exist.",
                "Role-aware interpretation of STRING degree. Genes with degree 0 are labeled as present in STRING mapping without high-confidence partners or absent from the local STRING gene mapping.",
                "log10(value + 1), matching the manuscript scatter/histogram convention.",
                "Genes absent from CollecTRI TF-source or high-confidence STRING mappings are assigned zero.",
            ],
        }
    )

    out.to_csv(OUT_CSV, index=False)

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name="connectivity_by_gene", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        source_notes.to_excel(writer, sheet_name="definitions", index=False)

        wb = writer.book
        for ws in wb.worksheets:
            ws.freeze_panes = "A2"
            for col_cells in ws.columns:
                max_len = max(len(str(cell.value)) if cell.value is not None else 0 for cell in col_cells)
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(max_len + 2, 12), 70)

    print(OUT_CSV.resolve())
    print(OUT_XLSX.resolve())
    print(f"n_genes={len(out)}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
