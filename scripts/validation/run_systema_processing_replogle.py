#!/usr/bin/env python3
"""Process Replogle K562 GWPS and RPE1 raw h5ad files for Systema.

This mirrors the Replogle processing notebooks, but samples cells from
backed mode before loading the expression matrix into memory. The raw K562
GWPS file is too large to load in full on a local workstation.
"""

from __future__ import annotations

import argparse
import gc
import shutil
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from gears import PertData


SUPPORT_FILES = ("gene2go_all.pkl", "essential_all_data_pert_genes.pkl")


DATASET_CONFIG = {
    "k562_gwps": {
        "raw_name": "K562_gwps_raw_singlecell_01.h5ad",
        "out_name": "replogle_k562_gwps_2022",
        "dataset_name": "k562_1900_100",
        "cell_type": "K562",
    },
    "rpe1_v2": {
        "raw_name": "rpe1_raw_singlecell_01.h5ad",
        "out_name": "replogle_rpe1_v2_2022",
        "dataset_name": "rpe1_1900_100",
        "cell_type": "RPE1",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads-dir", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--data-root", type=Path, default=Path("systema/data"))
    parser.add_argument("--annotated-csv", type=Path, default=None)
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASET_CONFIG), default=sorted(DATASET_CONFIG))
    parser.add_argument("--target-cells", type=int, default=100)
    parser.add_argument("--control-cells", type=int, default=2500)
    parser.add_argument("--hvg", type=int, default=5000)
    parser.add_argument("--random-state", type=int, default=1)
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


def link_raw_inputs(out_dir: Path, raw_path: Path, annotated_csv: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for src in [raw_path, annotated_csv]:
        dest = out_dir / src.name
        if dest.exists() or dest.is_symlink():
            continue
        try:
            dest.symlink_to(src)
        except OSError:
            pass


def choose_cell_indices(
    adata: anndata.AnnData,
    target_genes: set[str],
    target_cells: int,
    control_cells: int,
    random_state: int,
) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    obs_gene = adata.obs["gene"].astype(str)
    categories = list(getattr(adata.obs["gene"], "cat", obs_gene).categories) if hasattr(adata.obs["gene"], "cat") else sorted(obs_gene.unique())

    chosen: list[np.ndarray] = []
    for gene in categories:
        gene = str(gene)
        if gene not in target_genes and gene != "non-targeting":
            continue
        idx = np.flatnonzero(obs_gene.values == gene)
        cap = control_cells if gene == "non-targeting" else target_cells
        if idx.size > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        chosen.append(idx.astype(np.int64, copy=False))

    if not chosen:
        raise ValueError("No cells matched annotated genes or non-targeting controls.")
    out = np.concatenate(chosen)
    out.sort()
    return out


def process_one(
    config_name: str,
    config: dict[str, str],
    downloads_dir: Path,
    data_root: Path,
    annotated_csv: Path,
    target_cells: int,
    control_cells: int,
    hvg: int,
    random_state: int,
    force: bool,
    skip_gears: bool,
) -> None:
    out_dir = data_root / config["out_name"]
    dataset_name = config["dataset_name"]
    processed = out_dir / dataset_name / "perturb_processed.h5ad"
    if processed.exists() and not force:
        print(f"Already processed: {processed}")
        return

    raw_path = downloads_dir / config["raw_name"]
    if not raw_path.exists():
        raise FileNotFoundError(raw_path)
    if not annotated_csv.exists():
        raise FileNotFoundError(annotated_csv)
    link_raw_inputs(out_dir, raw_path, annotated_csv)

    print(f"Reading metadata for {config_name}: {raw_path}")
    df_sub = pd.read_csv(annotated_csv)
    target_genes = set(df_sub["gene"].dropna().astype(str))
    adata_backed = anndata.read_h5ad(raw_path, backed="r")
    try:
        chosen_idx = choose_cell_indices(
            adata_backed,
            target_genes=target_genes,
            target_cells=target_cells,
            control_cells=control_cells,
            random_state=random_state,
        )
        print(f"{config_name}: loading {chosen_idx.size:,} sampled cells x {adata_backed.n_vars:,} genes")
        adata = adata_backed[chosen_idx, :].to_memory()
    finally:
        adata_backed.file.close()

    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=hvg, subset=False)

    hvg_flag = adata.var["highly_variable"].values
    gene_flag = adata.var["gene_name"].isin(adata.obs["gene"].astype(str).values).values
    select_flag = np.logical_or(hvg_flag, gene_flag)
    condition_flag = adata.obs["gene"].isin(adata.var["gene_name"].values.tolist() + ["non-targeting"]).values
    adata_subset = adata[condition_flag, select_flag].copy()

    adata_subset.obs["condition"] = [f"{gene}+ctrl" for gene in adata_subset.obs["gene"].astype(str).values]
    adata_subset.obs["condition"] = adata_subset.obs["condition"].replace({"non-targeting+ctrl": "ctrl"})
    adata_subset.obs["cell_type"] = config["cell_type"]
    adata_subset.X = sp.csr_matrix(adata_subset.X)

    print(
        f"Processing {config_name}:",
        f"{adata_subset.n_obs:,} cells",
        f"{adata_subset.n_vars:,} genes",
        f"{adata_subset.obs['condition'].nunique():,} conditions",
    )
    copy_support_files(data_root, out_dir, dataset_name)
    if skip_gears:
        processed.parent.mkdir(parents=True, exist_ok=True)
        adata_subset.write_h5ad(processed)
    else:
        PertData(str(out_dir)).new_data_process(dataset_name=dataset_name, adata=adata_subset)
    copy_support_files(data_root, out_dir, dataset_name)

    del adata_subset
    del adata
    gc.collect()


def main() -> None:
    args = parse_args()
    annotated_csv = args.annotated_csv or (args.downloads_dir / "annotated_embedding_coordinates.csv")
    for dataset in args.datasets:
        process_one(
            dataset,
            DATASET_CONFIG[dataset],
            downloads_dir=args.downloads_dir,
            data_root=args.data_root,
            annotated_csv=annotated_csv,
            target_cells=args.target_cells,
            control_cells=args.control_cells,
            hvg=args.hvg,
            random_state=args.random_state,
            force=args.force,
            skip_gears=args.skip_gears,
        )


if __name__ == "__main__":
    main()
