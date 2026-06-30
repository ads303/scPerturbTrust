#!/usr/bin/env python3
"""Process directly downloadable Systema datasets into GEARS format.

This covers the Systema processing notebooks whose raw files are public URLs:
Tian CRISPRa, Tian CRISPRi, and Xu kinetics. Replogle and Frangieh need separate
authenticated/manual raw-file access described in their notebooks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scanpy as sc
from gears import PertData


def process_tian(data_dir: Path, filename: str, dataset_name: str, replacements: dict[str, str]) -> None:
    out_dir = data_dir
    processed = out_dir / dataset_name.lower() / "perturb_processed.h5ad"
    if processed.exists():
        print(f"Already processed: {processed}")
        return

    adata = anndata.read_h5ad(out_dir / filename)
    adata.obs["perturbation"] = adata.obs["perturbation"].astype(str).replace(replacements)

    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=5000, subset=False)

    adata.var["gene_name"] = adata.var.index.astype(str)
    adata.obs["gene"] = adata.obs["perturbation"].astype(str)
    hvg_flag = adata.var["highly_variable"].values
    gene_flag = adata.var["gene_name"].isin(adata.obs["gene"].values).values
    select_flag = np.logical_or(hvg_flag, gene_flag)
    condition_flag = adata.obs["gene"].isin(adata.var["gene_name"].tolist() + ["control"]).values
    adata_subset = adata[condition_flag, select_flag].copy()

    pert_counts = adata_subset.obs["gene"].value_counts()
    keep_perts = pert_counts[pert_counts > 1].index.values
    adata_subset = adata_subset[adata_subset.obs["gene"].isin(keep_perts)].copy()

    adata_subset.obs["condition"] = [f"{gene}+ctrl" for gene in adata_subset.obs["gene"].values]
    adata_subset.obs["condition"] = adata_subset.obs["condition"].replace({"control+ctrl": "ctrl"})
    adata_subset.obs["cell_type"] = "iPSC"

    print(f"Processing {dataset_name}: {adata_subset.n_obs} cells, {adata_subset.n_vars} genes")
    PertData(str(out_dir)).new_data_process(dataset_name=dataset_name, adata=adata_subset)


def process_xu(data_dir: Path) -> None:
    processed = data_dir / "hek293" / "perturb_processed.h5ad"
    if processed.exists():
        print(f"Already processed: {processed}")
        return

    adata_raw = anndata.read_mtx(data_dir / "GSM6752591_on_target_whole_tx_count_matrix.mtx.gz")
    obs = pd.read_csv(data_dir / "GSM6752591_on_target_cell_metadata.csv.gz", sep=",", compression="gzip")
    var = pd.read_csv(data_dir / "GSM6752591_on_target_whole_tx.Genes.tsv.gz", sep=",", compression="gzip", header=None)
    var.columns = ["gene_name"]
    adata = anndata.AnnData(adata_raw.X.T, obs=obs, var=var)

    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=5000, subset=False)

    adata.obs["gene"] = adata.obs["target_genes"].astype(str)
    hvg_flag = adata.var["highly_variable"].values
    gene_flag = adata.var["gene_name"].isin(adata.obs["gene"].values).values
    select_flag = np.logical_or(hvg_flag, gene_flag)
    condition_flag = adata.obs["gene"].isin(adata.var["gene_name"].tolist() + ["NO-TARGET"]).values
    adata_subset = adata[condition_flag, select_flag].copy()

    adata_subset.obs["condition"] = [f"{gene}+ctrl" for gene in adata_subset.obs["gene"].values]
    adata_subset.obs["condition"] = adata_subset.obs["condition"].replace({"NO-TARGET+ctrl": "ctrl"})
    adata_subset.obs["cell_type"] = "HEK293"

    print(f"Processing HEK293: {adata_subset.n_obs} cells, {adata_subset.n_vars} genes")
    PertData(str(data_dir)).new_data_process(dataset_name="HEK293", adata=adata_subset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("systema/data"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["tian_CRISPRa_2021_scperturb", "tian_CRISPRi_2021_scperturb", "xu_kinetics_2024"],
    )
    args = parser.parse_args()

    if "tian_CRISPRa_2021_scperturb" in args.datasets:
        process_tian(
            args.data_root / "tian_CRISPRa_2021_scperturb",
            "TianKampmann2021_CRISPRa.h5ad",
            "CRISPRa",
            {"ATP5C1": "ATP5F1C", "SMEK1": "PPP4R3A"},
        )
    if "tian_CRISPRi_2021_scperturb" in args.datasets:
        process_tian(
            args.data_root / "tian_CRISPRi_2021_scperturb",
            "TianKampmann2021_CRISPRi.h5ad",
            "CRISPRi",
            {"TMEM55A": "PIP4P2", "ATP5C1": "ATP5F1C", "ATP5H": "ATP5PD"},
        )
    if "xu_kinetics_2024" in args.datasets:
        process_xu(args.data_root / "xu_kinetics_2024")


if __name__ == "__main__":
    main()
