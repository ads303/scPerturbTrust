#!/usr/bin/env python3
"""Process the Frangieh Perturb-CITE-seq SCP1064 raw bundle for Systema.

This follows systema/processing/frangieh_perturbciteseq_2021.ipynb, but reads
the very wide RNA_expression.csv.gz file in two streaming passes so the local
machine does not need to hold the dense gene-by-cell CSV in memory.
"""

from __future__ import annotations

import argparse
import gzip
import shutil
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from gears import PertData


SUPPORT_FILES = ("gene2go_all.pkl", "essential_all_data_pert_genes.pkl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("systema/data"))
    parser.add_argument("--min-genes", type=int, default=500)
    parser.add_argument("--min-cells", type=int, default=500)
    parser.add_argument("--hvg", type=int, default=5000)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-gears", action="store_true")
    return parser.parse_args()


def find_support_file(data_root: Path, filename: str, target_dir: Path) -> Path | None:
    target_dir = target_dir.resolve()
    for candidate in sorted(data_root.rglob(filename)):
        try:
            candidate.resolve().relative_to(target_dir)
            continue
        except ValueError:
            return candidate
    return None


def copy_support_files(data_root: Path, out_dir: Path, child_name: str | None = None) -> None:
    destinations = [out_dir]
    if child_name is not None:
        destinations.append(out_dir / child_name)
    for dest in destinations:
        dest.mkdir(parents=True, exist_ok=True)
        for filename in SUPPORT_FILES:
            src = find_support_file(data_root, filename, dest)
            if src is not None and not (dest / filename).exists():
                shutil.copy2(src, dest / filename)


def read_metadata(raw_dir: Path, expression_path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    metadata = pd.read_csv(raw_dir / "SCP1064/metadata/RNA_metadata.csv", index_col=0).iloc[1:, :].copy()
    guide_info = pd.read_csv(raw_dir / "SCP1064/documentation/all_sgRNA_assignments.txt", index_col=0)
    guide_info = guide_info.replace(np.nan, "", regex=True)

    with gzip.open(expression_path, "rt") as handle:
        header = handle.readline().rstrip("\n").split(",")
    cell_names = np.asarray(header[1:], dtype=object)

    metadata = metadata.reindex(cell_names)
    if metadata.isna().all(axis=1).any():
        missing = metadata.index[metadata.isna().all(axis=1)].tolist()[:5]
        raise ValueError(f"Metadata missing for expression cells, examples: {missing}")

    metadata["MOI"] = metadata["MOI"].astype(np.int32)
    metadata["UMI_count"] = metadata["UMI_count"].astype(np.float64)
    metadata["sgRNAs"] = guide_info.reindex(cell_names)["sgRNAs"].fillna("").astype(str).values
    metadata["sgRNA"] = metadata["sgRNA"].fillna("").astype(str)
    metadata["condition"] = metadata["condition"].astype(str)
    return metadata, cell_names


def count_nonzero_entries(
    expression_path: Path,
    norm_factor: np.ndarray,
    n_cells: int,
    min_cells: int,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    cell_nnz = np.zeros(n_cells, dtype=np.int32)
    gene_nnz: list[int] = []
    genes: list[str] = []

    with gzip.open(expression_path, "rt") as handle:
        handle.readline()
        for line_no, line in enumerate(handle, start=1):
            gene, values_text = line.rstrip("\n").split(",", 1)
            values = np.fromstring(values_text, sep=",", dtype=np.float32)
            if values.size != n_cells:
                raise ValueError(f"{gene} has {values.size} values; expected {n_cells}")
            nz = np.flatnonzero(values)
            if nz.size:
                counts = np.rint(np.expm1(values[nz]) * norm_factor[nz])
                nz = nz[counts > 0]
            genes.append(gene)
            gene_nnz.append(int(nz.size))
            if nz.size:
                cell_nnz[nz] += 1
            if line_no % 1000 == 0:
                kept_so_far = int(np.sum(np.asarray(gene_nnz) >= min_cells))
                print(f"Pass 1: {line_no:,} genes scanned; {kept_so_far:,} pass min_cells")

    return genes, np.asarray(gene_nnz, dtype=np.int32), cell_nnz


def build_sparse_matrix(
    expression_path: Path,
    norm_factor: np.ndarray,
    keep_cells: np.ndarray,
    keep_genes: np.ndarray,
    genes: list[str],
) -> tuple[sp.csr_matrix, list[str]]:
    cell_map = np.full(keep_cells.size, -1, dtype=np.int32)
    cell_map[keep_cells] = np.arange(int(keep_cells.sum()), dtype=np.int32)

    row_blocks: list[np.ndarray] = []
    col_blocks: list[np.ndarray] = []
    data_blocks: list[np.ndarray] = []
    kept_gene_names: list[str] = []
    out_gene_idx = 0

    with gzip.open(expression_path, "rt") as handle:
        handle.readline()
        for gene_idx, line in enumerate(handle):
            gene, values_text = line.rstrip("\n").split(",", 1)
            if not keep_genes[gene_idx]:
                continue
            if gene != genes[gene_idx]:
                raise ValueError(f"Gene-order mismatch at {gene_idx}: {gene} != {genes[gene_idx]}")

            values = np.fromstring(values_text, sep=",", dtype=np.float32)
            nz = np.flatnonzero(values)
            if nz.size:
                counts = np.rint(np.expm1(values[nz]) * norm_factor[nz]).astype(np.float32)
                keep = (counts > 0) & keep_cells[nz]
                nz = nz[keep]
                counts = counts[keep]
            if nz.size:
                row_blocks.append(cell_map[nz].astype(np.int32, copy=False))
                col_blocks.append(np.full(nz.size, out_gene_idx, dtype=np.int32))
                data_blocks.append(counts)
            kept_gene_names.append(gene)
            out_gene_idx += 1
            if out_gene_idx % 1000 == 0:
                nnz = sum(block.size for block in data_blocks)
                print(f"Pass 2: {out_gene_idx:,} retained genes emitted; nnz={nnz:,}")

    n_obs = int(keep_cells.sum())
    n_vars = int(keep_genes.sum())
    rows = np.concatenate(row_blocks) if row_blocks else np.array([], dtype=np.int32)
    cols = np.concatenate(col_blocks) if col_blocks else np.array([], dtype=np.int32)
    data = np.concatenate(data_blocks) if data_blocks else np.array([], dtype=np.float32)
    matrix = sp.coo_matrix((data, (rows, cols)), shape=(n_obs, n_vars), dtype=np.float32).tocsr()
    return matrix, kept_gene_names


def build_filtered_adata(raw_dir: Path, min_genes: int, min_cells: int, hvg: int) -> anndata.AnnData:
    expression_path = raw_dir / "SCP1064/other/RNA_expression.csv.gz"
    metadata, _ = read_metadata(raw_dir, expression_path)
    norm_factor = metadata["UMI_count"].to_numpy(dtype=np.float64) / 1.0e6

    genes, gene_nnz, cell_nnz = count_nonzero_entries(
        expression_path=expression_path,
        norm_factor=norm_factor,
        n_cells=metadata.shape[0],
        min_cells=min_cells,
    )
    keep_cells = cell_nnz >= min_genes
    keep_genes = gene_nnz >= min_cells
    print(
        "Filter summary:",
        f"{int(keep_cells.sum()):,}/{metadata.shape[0]:,} cells pass min_genes",
        f"{int(keep_genes.sum()):,}/{len(genes):,} genes pass min_cells",
    )

    matrix, kept_gene_names = build_sparse_matrix(
        expression_path=expression_path,
        norm_factor=norm_factor,
        keep_cells=keep_cells,
        keep_genes=keep_genes,
        genes=genes,
    )
    obs = metadata.iloc[np.flatnonzero(keep_cells)].copy()
    var = pd.DataFrame(index=pd.Index(kept_gene_names, name=None))
    adata = anndata.AnnData(X=matrix, obs=obs, var=var)

    targets = []
    obs_genes: dict[str, int] = {}
    unfound_genes: dict[str, int] = {}
    var_genes = set(adata.var.index)
    for sgRNAs in adata.obs["sgRNAs"].astype(str):
        current_target = []
        if sgRNAs:
            for guide in sgRNAs.split(","):
                gene = guide.rsplit("_", maxsplit=1)[0]
                if gene in var_genes:
                    current_target.append(gene)
                    obs_genes[gene] = obs_genes.get(gene, 0) + 1
                else:
                    unfound_genes[gene] = unfound_genes.get(gene, 0) + 1
        targets.append(",".join(current_target))

    adata.obs["targets"] = targets
    adata.obs["regimes"] = np.unique(targets, return_inverse=True)[1]
    adata.obs["culture"] = adata.obs["condition"]
    adata.obs["n_targets"] = adata.obs["targets"].str.split(",").str.len()
    adata.obs["control_nan_sgRNA"] = adata.obs["sgRNAs"] == ""
    adata.obs["control_nosite_sgRNA"] = adata.obs["sgRNAs"].str.startswith("NO_SITE")
    adata.obs["control"] = adata.obs["sgRNA"].astype(str).str.contains("_SITE_")

    adata = adata[adata.obs["n_targets"] <= 1].copy()
    adata.obs["targets"] = adata.obs["targets"].replace({"": "ctrl"})

    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=hvg, subset=False)

    condition_flag = []
    final_targets: set[str] = set()
    for target in adata.obs["targets"].astype(str):
        keep = True
        for gene in target.split(","):
            final_targets.add(gene)
            if gene != "ctrl" and gene not in adata.var.index:
                keep = False
                break
        condition_flag.append(keep)

    hvg_flag = adata.var["highly_variable"].values
    gene_flag = adata.var.index.isin(final_targets)
    select_flag = np.logical_or(hvg_flag, gene_flag)
    adata = adata[np.asarray(condition_flag), select_flag].copy()

    conditions = []
    for target in adata.obs["targets"].astype(str):
        cs = sorted(target.split(","))
        if len(cs) == 1 and cs[0] != "ctrl":
            cs.append("ctrl")
        conditions.append("+".join(cs))
    adata.obs["condition"] = conditions
    adata.obs["cell_type"] = "melanoma"
    adata.var["gene_name"] = adata.var.index.astype(str)

    print(
        "Prepared Frangieh AnnData:",
        f"{adata.n_obs:,} cells",
        f"{adata.n_vars:,} genes",
        f"{adata.obs['condition'].nunique():,} conditions",
        f"{len(obs_genes):,} observed target genes",
        f"{len(unfound_genes):,} target genes outside filtered expression matrix",
    )
    return adata


def discard_lonely_perts(adata: anndata.AnnData) -> anndata.AnnData:
    pert_counts = adata.obs["condition"].value_counts()
    keep_perts = pert_counts[pert_counts > 1].index.values
    return adata[adata.obs["condition"].isin(keep_perts)].copy()


def write_split(
    data_root: Path,
    adata: anndata.AnnData,
    out_name: str,
    dataset_name: str,
    force: bool,
    skip_gears: bool,
) -> None:
    out_dir = data_root / out_name
    processed = out_dir / dataset_name / "perturb_processed.h5ad"
    if processed.exists() and not force:
        print(f"Already processed: {processed}")
        return

    split_adata = discard_lonely_perts(adata).copy()
    print(
        f"Processing {out_name}/{dataset_name}:",
        f"{split_adata.n_obs:,} cells",
        f"{split_adata.n_vars:,} genes",
        f"{split_adata.obs['condition'].nunique():,} retained conditions",
    )
    copy_support_files(data_root, out_dir, dataset_name)
    if skip_gears:
        processed.parent.mkdir(parents=True, exist_ok=True)
        split_adata.write_h5ad(processed)
    else:
        PertData(str(out_dir)).new_data_process(dataset_name=dataset_name, adata=split_adata)
    copy_support_files(data_root, out_dir, dataset_name)


def main() -> None:
    args = parse_args()
    raw_dir = args.data_root / "frangieh_perturbciteseq_2021"
    cache_path = raw_dir / "frangieh_filtered_single_target_hvg.h5ad"

    if cache_path.exists() and not args.force:
        print(f"Loading cached Frangieh AnnData: {cache_path}")
        adata = anndata.read_h5ad(cache_path)
    else:
        adata = build_filtered_adata(raw_dir, args.min_genes, args.min_cells, args.hvg)
        adata.write_h5ad(cache_path)
        print(f"Cached filtered AnnData: {cache_path}")

    write_split(
        args.data_root,
        adata[adata.obs["culture"].astype(str) == "Control"].copy(),
        "frangieh_control_single_2021",
        "control",
        args.force,
        args.skip_gears,
    )
    write_split(
        args.data_root,
        adata[adata.obs["culture"].astype(str) == "Co-culture"].copy(),
        "frangieh_coculture_single_2021",
        "coculture",
        args.force,
        args.skip_gears,
    )
    write_split(
        args.data_root,
        adata[adata.obs["culture"].astype(str).str.startswith("IFN")].copy(),
        "frangieh_ifn_single_2021",
        "ifn",
        args.force,
        args.skip_gears,
    )


if __name__ == "__main__":
    main()
