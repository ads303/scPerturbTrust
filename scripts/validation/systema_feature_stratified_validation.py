#!/usr/bin/env python3
"""
Feature-stratified Systema validation.

This script adapts Systema's benchmark_all.ipynb evaluation to ask whether
perturbations whose target genes carry the manuscript feature annotations have
different prediction performance.

Expected inputs are the same artifacts used by Systema:
  data/<dataset_name>/<dataset_name>_<seed>.h5ad
  results/<DatasetLabel>_<seed>_<method>_post-gt.csv
  results/<DatasetLabel>_<seed>_<method>_post-pred.csv

The script can also reuse a precomputed Systema results table via
--systema-results-csv, but computing the additional manuscript metrics requires
the h5ad and post-gt/post-pred artifacts.
"""

from __future__ import annotations

import argparse
import gzip
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    import anndata  # type: ignore
except Exception:  # pragma: no cover - optional until compute mode is used
    anndata = None

try:
    from scipy import stats as scipy_stats  # type: ignore
    from scipy.spatial.distance import cdist  # type: ignore
except Exception:  # pragma: no cover
    scipy_stats = None
    cdist = None


DATASETS = [
    "Adamson2016",
    "Norman2019",
    "ReplogleK562_gwps",
    "ReplogleRPE1_v2",
    "TianCRISPRa2021",
    "TianCRISPRi2021",
    "XuKinetics2024",
    "FrangiehControlSingle2021",
    "FrangiehCocultureSingle2021",
    "FrangiehIfnSingle2021",
]

DATASET_NAMES = [
    "adamson2016",
    "norman2019",
    "replogle_k562_gwps_2022",
    "replogle_rpe1_v2_2022",
    "tian_CRISPRa_2021_scperturb",
    "tian_CRISPRi_2021_scperturb",
    "xu_kinetics_2024",
    "frangieh_control_single_2021",
    "frangieh_coculture_single_2021",
    "frangieh_ifn_single_2021",
]

DATASET_LABELS = [
    "Adamson",
    "Norman",
    "Replogle (K562)",
    "Replogle (RPE1)",
    "Tian (CRISPRa)",
    "Tian (CRISPRi)",
    "Xu",
    "Frangieh (Control)",
    "Frangieh (Co-culture)",
    "Frangieh (IFN)",
]

DEFAULT_METHODS = ["cpa", "gears", "scgpt", "scgpt_ft", "nonctl-mean", "matching-mean"]
DEFAULT_SEEDS = [1, 2, 3]

COMP_PATTERNS = {
    "mitochondrial": r"\bmitochondri",
    "nucleus_chromatin": r"\b(nucleus|nucleoplasm|nuclear|chromatin|chromosome|histone|centromere|kinetochore|nuclear envelope|nuclear pore)\b",
    "nucleolus_nuclear_body": r"\b(nucleolus|nucleolar|cajal|paraspeckle|speckle|pml body|nuclear body|gem\b)\b",
    "rnp_translation_complex": r"\b(ribosome|ribosomal|polysome|translation|ribonucleoprotein|snrnp|spliceosome|spliceosomal|tri-snrnp|risc complex|sirna|mirna|srp|signal recognition particle|telomerase|exon junction complex)\b",
    "cytosol_cytoplasm": r"\b(cytosol|cytosolic|cytoplasm|cytoplasmic)\b",
    "cytoskeleton_centrosome": r"\b(cytoskeleton|actin|microtubule|intermediate filament|centrosome|centriole|spindle|axoneme|cilia|cilium|microvillus|lamellipodium|filopodium|myosin)\b",
    "plasma_membrane_surface": r"\b(plasma membrane|cell surface|membrane raft|cell junction|tight junction|adherens junction|focal adhesion|integrin complex|synapse|postsynaptic|presynaptic)\b",
    "endomembrane_vesicle": r"\b(endoplasmic reticulum|er\b|golgi|endosome|lysosome|vacuole|vesicle|secretory|clathrin|copi|copii|transport vesicle|peroxisome|autophagosome|phagosome|granule|lumen)\b",
    "extracellular_matrix": r"\b(extracellular|extracellular matrix|basement membrane|secreted|exosome|blood microparticle|collagen)\b",
    "other_component_or_complex": r".+",
}

GO_FEATURES = [f"is_{k}" for k in COMP_PATTERNS]
FEATURE_COLUMNS = (
    GO_FEATURES
    + [
        "cc_rich",
        "cc_compartment_diverse",
        "is_string_connected",
        "string_degree_high",
        "is_tf",
        "tf_target_count_high",
    ]
)

PLOT_EXCLUDED_FEATURES = {
    "is_other_component_or_complex",
    "is_string_connected",
    "string_degree_high",
    "is_tf",
    "tf_target_count_high",
}

FEATURE_LABELS = {
    "is_mitochondrial": "Mitochondrial",
    "is_nucleus_chromatin": "Nucleus / chromatin",
    "is_nucleolus_nuclear_body": "Nucleolus / nuclear body",
    "is_rnp_translation_complex": "RNP / translation",
    "is_cytosol_cytoplasm": "Cytosol / cytoplasm",
    "is_cytoskeleton_centrosome": "Cytoskeleton / centrosome",
    "is_plasma_membrane_surface": "Plasma membrane / surface",
    "is_endomembrane_vesicle": "Endomembrane / vesicle",
    "is_extracellular_matrix": "Extracellular matrix",
    "cc_rich": "CC rich",
    "cc_compartment_diverse": "Compartment diverse",
}

REFERENCE_METHOD_ORDER = ["matching-mean", "nonctl-mean", "scgpt", "scgpt_ft"]
REFERENCE_METHOD_LABELS = {
    "matching-mean": "Matching\nmean",
    "nonctl-mean": "Non-control\nmean",
    "scgpt": "scGPT\noverall",
    "scgpt_ft": "scGPT-ft\noverall",
}
REFERENCE_METHOD_SHORT = {
    "matching-mean": "M",
    "nonctl-mean": "N",
    "scgpt": "S",
    "scgpt_ft": "S-ft",
}
REFERENCE_METHOD_COLORS = {
    "matching-mean": "#4C78A8",
    "nonctl-mean": "#7C7C7C",
    "scgpt": "#222831",
    "scgpt_ft": "#222831",
}
BOX_COLORS = {
    "matching-mean": "#BFC7CF",
    "nonctl-mean": "#D6D6D6",
    "scgpt": "#ECECEC",
    "scgpt_ft": "#ECECEC",
    "In feature": "#B9D2E3",
    "Not in feature": "#E8D8A8",
}
POINT_COLORS = {
    "matching-mean": "#536170",
    "nonctl-mean": "#596069",
    "scgpt": "#596069",
    "scgpt_ft": "#596069",
    "In feature": "#1F77B4",
    "Not in feature": "#8A6E2F",
}

SYSTEMA_METRICS = [
    "corr_all",
    "corr_20de",
    "corr_all_allpert",
    "corr_20de_allpert",
    "mse_all",
    "mse_20de",
    "mse_all_allpert",
    "mse_20de_allpert",
    "rmse_all",
    "rmse_20de",
    "rmse_all_allpert",
    "rmse_20de_allpert",
    "jaccard",
    "jaccard_allpert",
    "train",
]

MANUSCRIPT_METRICS = [
    "spearman_corr",
    "spearman_20de",
    "sign_accuracy",
    "sign_accuracy_20de",
    "r2",
    "r2_20de",
    "precision_at_20",
    "precision_at_20_allpert",
    "centroid_accuracy",
]


@dataclass(frozen=True)
class DatasetSpec:
    dataset: str
    dataset_name: str
    label: str


DATASET_SPECS = [
    DatasetSpec(dataset=d, dataset_name=n, label=l)
    for d, n, l in zip(DATASETS, DATASET_NAMES, DATASET_LABELS)
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systema-root", type=Path, default=Path("systema"))
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("systema_feature_validation_outputs"))
    parser.add_argument("--go-csv", type=Path, default=Path("/Users/adityasriram/Documents/AIM3/gene_ontology_C.csv"))
    parser.add_argument("--string-links-gz", type=Path, default=Path("/Users/adityasriram/Downloads/9606.protein.links.detailed.v12.0.txt.gz"))
    parser.add_argument("--string-aliases-gz", type=Path, default=Path("/Users/adityasriram/Downloads/9606.protein.aliases.v12.0.txt.gz"))
    parser.add_argument("--collectri-csv", type=Path, default=None, help="Optional CollecTRI table with source/target columns.")
    parser.add_argument("--no-collectri-download", action="store_true", help="Disable automatic CollecTRI download via decoupler.")
    parser.add_argument("--systema-results-csv", type=Path, default=None, help="Optional precomputed all_results_*.csv.")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--methods", nargs="*", default=DEFAULT_METHODS)
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--string-threshold", type=float, default=0.9)
    parser.add_argument("--sign-eps", type=float, default=1e-3)
    parser.add_argument("--plot", action="store_true", help="Make a multi-page PDF of feature-stratified boxplots.")
    parser.add_argument(
        "--plot-orientation",
        choices=["vertical", "horizontal"],
        default="vertical",
        help="Orientation for feature-stratified boxplots.",
    )
    parser.add_argument("--skip-compute", action="store_true", help="Only annotate and summarize an existing --systema-results-csv.")
    return parser.parse_args()


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    if len(x) < 2 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    if len(x) < 2 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan
    if scipy_stats is not None:
        return float(scipy_stats.spearmanr(x, y).correlation)
    return safe_pearson(pd.Series(x).rank(method="average").values, pd.Series(y).rank(method="average").values)


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[m]
    y_pred = y_pred[m]
    if len(y_true) < 2:
        return np.nan
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan


def sign_accuracy(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-3) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y_true) & np.isfinite(y_pred) & (np.abs(y_true) > eps)
    if not np.any(m):
        return np.nan
    return float(np.mean(np.sign(y_true[m]) == np.sign(y_pred[m])))


def topk_by_abs(x: np.ndarray, k: int = 20) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.array([], dtype=int)
    k = min(k, len(x))
    return np.argsort(-np.abs(x))[:k]


def jaccard_similarity(idx1: Iterable[int], idx2: Iterable[int]) -> float:
    s1 = set(map(int, idx1))
    s2 = set(map(int, idx2))
    if not s1 and not s2:
        return np.nan
    return float(len(s1 & s2) / len(s1 | s2)) if (s1 | s2) else np.nan


def precision_at_k(true_idx: Iterable[int], pred_idx: Iterable[int], k: int = 20) -> float:
    s_true = set(map(int, true_idx))
    s_pred = set(map(int, pred_idx))
    denom = min(k, len(s_true)) if s_true else k
    return float(len(s_true & s_pred) / denom) if denom else np.nan


def parse_perturbation_genes(pert: str) -> list[str]:
    if pd.isna(pert):
        return []
    parts = [p.strip() for p in str(pert).split("+") if p and p.strip()]
    out: list[str] = []
    seen: set[str] = set()
    for gene in parts:
        if gene.lower() == "ctrl":
            continue
        if gene not in seen:
            out.append(gene)
            seen.add(gene)
    return out


def load_go_terms(go_csv: Path) -> dict[str, set[str]]:
    if not go_csv.exists():
        raise FileNotFoundError(f"Missing GO-C annotation file: {go_csv}")
    go = pd.read_csv(go_csv)
    required = {"gene", "direct_class_label"}
    missing = required - set(go.columns)
    if missing:
        raise ValueError(f"GO-C file missing columns: {sorted(missing)}")
    go["gene"] = go["gene"].astype(str).str.strip()
    go["term"] = go["direct_class_label"].astype(str).str.strip().str.lower()
    return go.groupby("gene")["term"].apply(lambda x: set(x)).to_dict()


def match_compartments(term_set: Iterable[str]) -> list[str]:
    terms = set(term_set or [])
    comps: list[str] = []
    for comp, pattern in COMP_PATTERNS.items():
        if comp == "other_component_or_complex":
            continue
        if any(re.search(pattern, t) for t in terms):
            comps.append(comp)
    if not comps and terms:
        comps = ["other_component_or_complex"]
    return sorted(comps)


def load_collectri_counts(path: Path | None, allow_download: bool = True) -> dict[str, int]:
    if path is None:
        if not allow_download:
            return {}
        try:
            import decoupler as dc  # type: ignore

            col = dc.op.collectri(organism="human", remove_complexes=False, license="academic")
            col = col.copy()
            if "source" not in col.columns:
                raise ValueError("Downloaded CollecTRI table does not contain a 'source' column.")
            return col["source"].astype(str).str.strip().value_counts().astype(int).to_dict()
        except Exception as exc:
            print(
                "Warning: could not download CollecTRI via decoupler. "
                "TF target-count features will be zero unless --collectri-csv is provided. "
                f"Reason: {exc}"
            )
            return {}
    if not path.exists():
        raise FileNotFoundError(f"Missing CollecTRI file: {path}")
    df = pd.read_csv(path)
    if "source" not in df.columns:
        raise ValueError("CollecTRI file must contain a 'source' column.")
    return df["source"].astype(str).str.strip().value_counts().astype(int).to_dict()


def load_string_gene_map(aliases_gz: Path) -> dict[str, str]:
    if not aliases_gz.exists():
        return {}
    aliases = pd.read_csv(aliases_gz, sep="\t", compression="gzip")
    preferred = aliases[aliases["source"].astype(str).isin(["Ensembl_HGNC_symbol", "Ensembl_HGNC"])]
    preferred = preferred.drop_duplicates("#string_protein_id", keep="first")
    return dict(zip(preferred["#string_protein_id"].astype(str), preferred["alias"].astype(str)))


def build_string_degree(links_gz: Path, aliases_gz: Path, threshold: float = 0.9) -> dict[str, int]:
    if not links_gz.exists() or not aliases_gz.exists():
        return {}
    id_to_gene = load_string_gene_map(aliases_gz)
    if not id_to_gene:
        return {}
    neighbors: dict[str, set[str]] = {}
    usecols = ["protein1", "protein2", "combined_score"]
    for chunk in pd.read_csv(links_gz, sep=" ", compression="gzip", usecols=usecols, chunksize=1_000_000):
        chunk["combined_score"] = pd.to_numeric(chunk["combined_score"], errors="coerce") / 1000.0
        chunk = chunk[chunk["combined_score"] >= threshold]
        if chunk.empty:
            continue
        chunk["gene1"] = chunk["protein1"].map(id_to_gene)
        chunk["gene2"] = chunk["protein2"].map(id_to_gene)
        chunk = chunk.dropna(subset=["gene1", "gene2"])
        for g1, g2 in zip(chunk["gene1"].astype(str), chunk["gene2"].astype(str)):
            if g1 == g2:
                continue
            neighbors.setdefault(g1, set()).add(g2)
            neighbors.setdefault(g2, set()).add(g1)
    return {gene: len(vals) for gene, vals in neighbors.items()}


def annotate_conditions(
    conditions: Iterable[str],
    go_terms: dict[str, set[str]],
    string_degree: dict[str, int],
    collectri_counts: dict[str, int],
) -> pd.DataFrame:
    rows = []
    for condition in sorted(set(map(str, conditions))):
        genes = parse_perturbation_genes(condition)
        term_union = set().union(*[go_terms.get(g, set()) for g in genes]) if genes else set()
        comps = match_compartments(term_union)
        row = {
            "pert": condition,
            "target_genes": "+".join(genes),
            "n_target_genes": len(genes),
            "is_combo": int(len(genes) > 1),
            "cc_term_count": len(term_union),
            "cc_compartment_count": len(comps),
            "cc_terms": "|".join(sorted(term_union)),
            "cc_compartments": "|".join(comps),
            "string_neighborhood_degree_sum": float(sum(string_degree.get(g, 0) for g in genes)),
            "tf_target_count_sum": float(sum(collectri_counts.get(g, 0) for g in genes)),
        }
        for comp in COMP_PATTERNS:
            row[f"is_{comp}"] = int(comp in comps)
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    term_med = float(np.nanmedian(out["cc_term_count"])) if len(out) else np.nan
    comp_med = float(np.nanmedian(out["cc_compartment_count"])) if len(out) else np.nan
    string_med = float(np.nanmedian(out["string_neighborhood_degree_sum"])) if len(out) else np.nan
    tf_med = float(np.nanmedian(out["tf_target_count_sum"])) if len(out) else np.nan

    out["cc_rich"] = (out["cc_term_count"] >= term_med).astype(int)
    out["cc_compartment_diverse"] = (out["cc_compartment_count"] >= comp_med).astype(int)
    out["is_string_connected"] = (out["string_neighborhood_degree_sum"] > 0).astype(int)
    out["string_degree_high"] = (out["string_neighborhood_degree_sum"] >= string_med).astype(int)
    out["is_tf"] = (out["tf_target_count_sum"] > 0).astype(int)
    out["tf_target_count_high"] = (out["tf_target_count_sum"] >= tf_med).astype(int)
    return out


def top20_de_indices(adata_obj, condition: str) -> np.ndarray:
    adata_condition = adata_obj[adata_obj.obs["condition"].astype(str) == condition]
    if len(adata_condition) == 0:
        return np.array([], dtype=int)
    cond_name = adata_condition.obs["condition_name"].values[0]
    top20_de_genes = adata_obj.uns["top_non_dropout_de_20"][cond_name]
    return np.argwhere(np.isin(adata_obj.var.index, top20_de_genes)).ravel()


def control_mean_for_dataset(adata_obj, dataset: str) -> np.ndarray:
    if "Frangieh" in dataset and "sgRNAs" in adata_obj.obs:
        return np.asarray(adata_obj[adata_obj.obs["sgRNAs"].astype(str).str.contains("_SITE_")].X.mean(axis=0)).ravel()
    train_adata = adata_obj[adata_obj.obs["split"] == "train"]
    control_adata = train_adata[train_adata.obs["control"] == 1]
    return np.asarray(control_adata.X.mean(axis=0)).ravel()


def average_perturbation_centroids(adata_obj) -> np.ndarray:
    pert_means = []
    pert_adata = adata_obj[adata_obj.obs["control"] == 0]
    for cond in pert_adata.obs["condition"].astype(str).unique():
        adata_cond = pert_adata[pert_adata.obs["condition"].astype(str) == cond]
        pert_means.append(np.asarray(adata_cond.X.mean(axis=0)).ravel())
    return np.mean(np.vstack(pert_means), axis=0)


def centroid_accuracy_scores(post_gt_df: pd.DataFrame, post_pred_df: pd.DataFrame) -> dict[str, float]:
    if cdist is None:
        return {}
    gt = post_gt_df.reset_index(level=1, drop=True)
    pred = post_pred_df.reset_index(level=1, drop=True)
    gt = gt[~gt.index.duplicated(keep="first")]
    pred = pred[~pred.index.duplicated(keep="first")]
    common = [c for c in pred.index if c in gt.index]
    if len(common) < 2:
        return {c: np.nan for c in common}
    pred = pred.loc[common]
    gt = gt.loc[common]
    distances = cdist(pred.values, gt.values, metric="euclidean")
    self_idx = np.arange(len(common))
    self_dist = distances[self_idx, self_idx]
    scores = (distances > self_dist[:, None]).sum(axis=1) / (distances.shape[1] - 1)
    return dict(zip(common, scores.astype(float)))


def compute_systema_results(
    specs: list[DatasetSpec],
    seeds: list[int],
    methods: list[str],
    data_dir: Path,
    results_dir: Path,
    sign_eps: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    missing_rows = []
    for spec in specs:
        for seed in seeds:
            h5ad_path = data_dir / spec.dataset_name / f"{spec.dataset_name}_{seed}.h5ad"
            if not h5ad_path.exists():
                missing_rows.append({"dataset": spec.dataset, "seed": seed, "method": "", "missing": str(h5ad_path)})
                continue
            if anndata is None:
                raise RuntimeError("anndata is required to compute Systema metrics from h5ad files.")
            adata_obj = anndata.read_h5ad(h5ad_path)
            control_mean = control_mean_for_dataset(adata_obj, spec.dataset)
            train_adata = adata_obj[adata_obj.obs["split"] == "train"]
            pert_mean = average_perturbation_centroids(train_adata[train_adata.obs["control"] == 0])

            for method in methods:
                gt_path = results_dir / f"{spec.dataset}_{seed}_{method}_post-gt.csv"
                pred_path = results_dir / f"{spec.dataset}_{seed}_{method}_post-pred.csv"
                if not gt_path.exists() or not pred_path.exists():
                    missing_rows.append({
                        "dataset": spec.dataset,
                        "seed": seed,
                        "method": method,
                        "missing": ";".join(str(p) for p in [gt_path, pred_path] if not p.exists()),
                    })
                    continue

                post_gt_df = pd.read_csv(gt_path, index_col=[0, 1])
                post_pred_df = pd.read_csv(pred_path, index_col=[0, 1])
                centroid_scores = centroid_accuracy_scores(post_gt_df, post_pred_df)
                conditions = post_gt_df.index.get_level_values("condition").astype(str).unique()

                for condition in conditions:
                    genes = parse_perturbation_genes(condition)
                    one_gene = "1-gene" if len(genes) == 1 else "2-gene"

                    X_true = post_gt_df.loc[condition].values[0].astype(float)
                    X_pred = post_pred_df.loc[condition].values[0].astype(float)
                    delta_true = X_true - control_mean
                    delta_pred = X_pred - control_mean
                    delta_true_allpert = X_true - pert_mean
                    delta_pred_allpert = X_pred - pert_mean

                    top20 = top20_de_indices(adata_obj, condition)
                    pred_top20 = topk_by_abs(delta_pred, 20)
                    pred_top20_allpert = topk_by_abs(delta_pred_allpert, 20)

                    n_train = post_gt_df.loc[condition].index.get_level_values("n_train").values[0]

                    rows.append({
                        "dataset": spec.dataset,
                        "dataset_name": spec.dataset_name,
                        "dataset_label": spec.label,
                        "method": method,
                        "pert": condition,
                        "target_genes": "+".join(genes),
                        "seed": seed,
                        "one gene": one_gene,
                        "train": n_train,
                        "corr_all": safe_pearson(delta_true, delta_pred),
                        "corr_20de": safe_pearson(delta_true[top20], delta_pred[top20]) if len(top20) else np.nan,
                        "corr_all_allpert": safe_pearson(delta_true_allpert, delta_pred_allpert),
                        "corr_20de_allpert": safe_pearson(delta_true_allpert[top20], delta_pred_allpert[top20]) if len(top20) else np.nan,
                        "mse_all": float(np.mean((delta_true - delta_pred) ** 2)),
                        "mse_20de": float(np.mean((delta_true[top20] - delta_pred[top20]) ** 2)) if len(top20) else np.nan,
                        "mse_all_allpert": float(np.mean((delta_true_allpert - delta_pred_allpert) ** 2)),
                        "mse_20de_allpert": float(np.mean((delta_true_allpert[top20] - delta_pred_allpert[top20]) ** 2)) if len(top20) else np.nan,
                        "jaccard": jaccard_similarity(top20, pred_top20),
                        "jaccard_allpert": jaccard_similarity(top20, pred_top20_allpert),
                        "spearman_corr": safe_spearman(delta_true, delta_pred),
                        "spearman_20de": safe_spearman(delta_true[top20], delta_pred[top20]) if len(top20) else np.nan,
                        "sign_accuracy": sign_accuracy(delta_true, delta_pred, eps=sign_eps),
                        "sign_accuracy_20de": sign_accuracy(delta_true[top20], delta_pred[top20], eps=sign_eps) if len(top20) else np.nan,
                        "r2": safe_r2(delta_true, delta_pred),
                        "r2_20de": safe_r2(delta_true[top20], delta_pred[top20]) if len(top20) else np.nan,
                        "precision_at_20": precision_at_k(top20, pred_top20, k=20),
                        "precision_at_20_allpert": precision_at_k(top20, pred_top20_allpert, k=20),
                        "centroid_accuracy": centroid_scores.get(condition, np.nan),
                    })

    results = pd.DataFrame(rows)
    if not results.empty:
        for base in ["mse_all", "mse_20de", "mse_all_allpert", "mse_20de_allpert"]:
            results[base.replace("mse", "rmse")] = np.sqrt(results[base])
    missing = pd.DataFrame(missing_rows)
    return results, missing


def load_or_compute_results(args: argparse.Namespace, specs: list[DatasetSpec]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if args.systema_results_csv is not None and args.skip_compute:
        return pd.read_csv(args.systema_results_csv), pd.DataFrame()
    return compute_systema_results(
        specs=specs,
        seeds=args.seeds,
        methods=args.methods,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        sign_eps=args.sign_eps,
    )


def feature_stats(
    df: pd.DataFrame,
    metrics: list[str],
    features: list[str],
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    group_cols = [c for c in (group_cols or []) if c in df.columns]
    rows = []
    if group_cols:
        grouped = df.groupby(group_cols, dropna=False)
    else:
        grouped = [((), df)]

    for group_key, group_df in grouped:
        if group_cols:
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            group_values = dict(zip(group_cols, group_key))
        else:
            group_values = {}

        for metric in metrics:
            if metric not in group_df.columns:
                continue
            for feature in features:
                if feature not in group_df.columns:
                    continue
                for method, sub_method in group_df.groupby("method", dropna=False):
                    sub = sub_method[[feature, metric]].dropna()
                    if sub.empty:
                        continue
                    g0 = sub.loc[sub[feature].astype(int) == 0, metric].astype(float).values
                    g1 = sub.loc[sub[feature].astype(int) == 1, metric].astype(float).values
                    if len(g0) >= 2 and len(g1) >= 2 and scipy_stats is not None:
                        t_stat, t_pval = scipy_stats.ttest_ind(g1, g0, equal_var=False)
                        u_stat, u_pval = scipy_stats.mannwhitneyu(
                            g1,
                            g0,
                            alternative="two-sided",
                            method="auto",
                        )
                        rank_biserial = (2.0 * u_stat / (len(g1) * len(g0))) - 1.0
                    else:
                        t_stat, t_pval = np.nan, np.nan
                        u_stat, u_pval = np.nan, np.nan
                        rank_biserial = np.nan
                    row = {
                        **group_values,
                        "metric": metric,
                        "feature": feature,
                        "method": method,
                        "n_not_in_feature": int(len(g0)),
                        "n_in_feature": int(len(g1)),
                        "mean_not_in_feature": float(np.nanmean(g0)) if len(g0) else np.nan,
                        "mean_in_feature": float(np.nanmean(g1)) if len(g1) else np.nan,
                        "median_not_in_feature": float(np.nanmedian(g0)) if len(g0) else np.nan,
                        "median_in_feature": float(np.nanmedian(g1)) if len(g1) else np.nan,
                        "mean_difference_in_minus_not": float(np.nanmean(g1) - np.nanmean(g0)) if len(g0) and len(g1) else np.nan,
                        "welch_t": t_stat,
                        "welch_p_value": t_pval,
                        "mannwhitney_u": u_stat,
                        "wilcoxon_p_value": u_pval,
                        "rank_biserial_rg": rank_biserial,
                        "p_value": u_pval,
                    }
                    rows.append(row)
    return pd.DataFrame(rows)


def select_scgpt_method(df: pd.DataFrame) -> str | None:
    present = set(df["method"].dropna().astype(str)) if "method" in df.columns else set()
    for method in ["scgpt", "scgpt_ft"]:
        if method in present:
            return method
    return None


def reference_methods_for_df(df: pd.DataFrame, scgpt_method: str | None = None) -> list[str]:
    present = set(df["method"].dropna().astype(str)) if "method" in df.columns else set()
    method_order = ["matching-mean", "nonctl-mean"]
    if scgpt_method is None:
        scgpt_method = select_scgpt_method(df)
    if scgpt_method is not None:
        method_order.append(scgpt_method)
    return [m for m in method_order if m in present]


def reference_feature_stats(
    df: pd.DataFrame,
    metrics: list[str],
    features: list[str],
    group_cols: list[str] | None = None,
    scgpt_method: str | None = None,
) -> pd.DataFrame:
    """
    Compare each scGPT feature-stratified distribution to each reference method.

    This intentionally does not test scGPT feature-positive versus feature-negative
    groups. It tests each of those boxes against matching mean, non-control mean,
    and scGPT overall, storing rank-biserial effect sizes in the CSV while keeping
    the plot annotation lighter.
    """
    group_cols = [c for c in (group_cols or []) if c in df.columns]
    features = plotted_features([f for f in features if f in df.columns])
    rows = []
    if group_cols:
        grouped = df.groupby(group_cols, dropna=False)
    else:
        grouped = [((), df)]

    for group_key, group_df in grouped:
        if group_cols:
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            group_values = dict(zip(group_cols, group_key))
        else:
            group_values = {}

        group_scgpt_method = scgpt_method or select_scgpt_method(group_df)
        if group_scgpt_method is None:
            continue
        reference_methods = reference_methods_for_df(group_df, scgpt_method=group_scgpt_method)
        if not reference_methods:
            continue

        scgpt_df = group_df[group_df["method"].astype(str) == group_scgpt_method]
        if scgpt_df.empty:
            continue

        for metric in metrics:
            if metric not in group_df.columns:
                continue
            reference_values = {
                method: pd.to_numeric(
                    group_df.loc[group_df["method"].astype(str) == method, metric],
                    errors="coerce",
                ).dropna().astype(float).values
                for method in reference_methods
            }
            for feature in features:
                if feature not in scgpt_df.columns:
                    continue
                for status_value, status_label in [(1, "In feature"), (0, "Not in feature")]:
                    feature_values = pd.to_numeric(
                        scgpt_df.loc[scgpt_df[feature].astype(int) == status_value, metric],
                        errors="coerce",
                    ).dropna().astype(float).values
                    for reference_method, ref_values in reference_values.items():
                        if len(feature_values) >= 2 and len(ref_values) >= 2 and scipy_stats is not None:
                            t_stat, t_pval = scipy_stats.ttest_ind(feature_values, ref_values, equal_var=False)
                            u_stat, u_pval = scipy_stats.mannwhitneyu(
                                feature_values,
                                ref_values,
                                alternative="two-sided",
                                method="auto",
                            )
                            rank_biserial = (2.0 * u_stat / (len(feature_values) * len(ref_values))) - 1.0
                        else:
                            t_stat, t_pval = np.nan, np.nan
                            u_stat, u_pval = np.nan, np.nan
                            rank_biserial = np.nan
                        rows.append(
                            {
                                **group_values,
                                "metric": metric,
                                "feature": feature,
                                "feature_label": feature_label(feature),
                                "feature_status": status_label,
                                "feature_status_value": status_value,
                                "scgpt_method": group_scgpt_method,
                                "reference_method": reference_method,
                                "reference_label": REFERENCE_METHOD_LABELS.get(reference_method, reference_method),
                                "reference_short": REFERENCE_METHOD_SHORT.get(reference_method, reference_method),
                                "n_reference": int(len(ref_values)),
                                "n_scgpt_feature": int(len(feature_values)),
                                "mean_reference": float(np.nanmean(ref_values)) if len(ref_values) else np.nan,
                                "mean_scgpt_feature": float(np.nanmean(feature_values)) if len(feature_values) else np.nan,
                                "median_reference": float(np.nanmedian(ref_values)) if len(ref_values) else np.nan,
                                "median_scgpt_feature": float(np.nanmedian(feature_values)) if len(feature_values) else np.nan,
                                "mean_difference_scgpt_feature_minus_reference": (
                                    float(np.nanmean(feature_values) - np.nanmean(ref_values))
                                    if len(feature_values) and len(ref_values)
                                    else np.nan
                                ),
                                "welch_t": t_stat,
                                "welch_p_value": t_pval,
                                "mannwhitney_u": u_stat,
                                "wilcoxon_p_value": u_pval,
                                "rank_biserial_rg": rank_biserial,
                                "p_value": u_pval,
                            }
                        )
    return pd.DataFrame(rows)


def plotted_features(features: list[str]) -> list[str]:
    return [f for f in features if f not in PLOT_EXCLUDED_FEATURES]


def feature_label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature.replace("is_", "").replace("_", " / "))


def p_value_stars(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value < 1e-4:
        return "****"
    if p_value < 1e-3:
        return "***"
    if p_value < 1e-2:
        return "**"
    if p_value < 5e-2:
        return "*"
    return ""


def format_p_value(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "NA"
    if p_value < 1e-3:
        return f"{p_value:.1e}"
    return f"{p_value:.3f}"


def add_vertical_boxplot_annotations(
    ax,
    sub: pd.DataFrame,
    stats_df: pd.DataFrame | None,
    feature_order: list[str],
    metric: str,
    method: str,
    dataset_label: str | None = None,
) -> None:
    values = pd.to_numeric(sub[metric], errors="coerce").dropna()
    if values.empty:
        return

    y_min = float(values.min())
    y_max = float(values.max())
    y_range = y_max - y_min
    if not np.isfinite(y_range) or y_range == 0:
        y_range = max(abs(y_max), 1.0)

    lower_pad = 0.38 * y_range
    upper_pad = 0.56 * y_range
    ax.set_ylim(y_min - lower_pad, y_max + upper_pad)

    from matplotlib.transforms import blended_transform_factory  # type: ignore

    n_transform = blended_transform_factory(ax.transData, ax.transAxes)
    y_n = 0.055
    y_bracket_base = y_max + 0.07 * y_range
    y_bracket_step = 0.16 * y_range
    bracket_h = 0.025 * y_range
    hue_offsets = {"In feature": -0.18, "Not in feature": 0.18}
    n_colors = {"In feature": "#2F5F7F", "Not in feature": "#7A642E"}

    if stats_df is not None and not stats_df.empty:
        stats_sub = stats_df[
            (stats_df["metric"] == metric)
            & (stats_df["method"] == method)
            & (stats_df["feature"].isin(feature_order))
        ].copy()
        if dataset_label is not None and "dataset_label" in stats_sub.columns:
            stats_sub = stats_sub[stats_sub["dataset_label"] == dataset_label]
    else:
        stats_sub = pd.DataFrame()

    stats_by_feature = {
        row["feature"]: row
        for _, row in stats_sub.iterrows()
    }

    for xpos, feature in enumerate(feature_order):
        stat_row = stats_by_feature.get(feature)
        if stat_row is not None:
            n_in = int(stat_row["n_in_feature"])
            n_not = int(stat_row["n_not_in_feature"])
        else:
            counts = (
                sub[sub["feature"] == feature]
                .groupby("feature_status")[metric]
                .count()
                .to_dict()
            )
            n_in = int(counts.get("In feature", 0))
            n_not = int(counts.get("Not in feature", 0))

        ax.text(
            xpos + hue_offsets["In feature"],
            y_n,
            f"n={n_in}",
            transform=n_transform,
            ha="center",
            va="bottom",
            fontsize=5.6,
            color=n_colors["In feature"],
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.2),
            clip_on=True,
        )
        ax.text(
            xpos + hue_offsets["Not in feature"],
            y_n,
            f"n={n_not}",
            transform=n_transform,
            ha="center",
            va="bottom",
            fontsize=5.6,
            color=n_colors["Not in feature"],
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.2),
            clip_on=True,
        )

        if stat_row is None:
            continue
        p_value = float(stat_row["wilcoxon_p_value"])
        stars = p_value_stars(p_value)
        if not stars:
            continue

        rank_biserial = float(stat_row["rank_biserial_rg"])
        y_bracket = y_bracket_base + (xpos % 2) * y_bracket_step
        x1 = xpos + hue_offsets["In feature"]
        x2 = xpos + hue_offsets["Not in feature"]
        ax.plot(
            [x1, x1, x2, x2],
            [y_bracket, y_bracket + bracket_h, y_bracket + bracket_h, y_bracket],
            color="#1B2530",
            lw=0.75,
            clip_on=False,
        )
        ax.text(
            xpos,
            y_bracket + 1.55 * bracket_h,
            f"{stars}\np={format_p_value(p_value)}\nr_g={rank_biserial:+.2f}",
            ha="center",
            va="bottom",
            fontsize=5.15,
            color="#1B2530",
            linespacing=0.92,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.25),
            clip_on=False,
        )


def make_boxplot_pdf(
    df: pd.DataFrame,
    metrics: list[str],
    features: list[str],
    out_pdf: Path,
    orientation: str = "vertical",
    stats_df: pd.DataFrame | None = None,
) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
        from matplotlib.backends.backend_pdf import PdfPages  # type: ignore
        import seaborn as sns  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Plotting requires matplotlib and seaborn.") from exc

    plot_df = df.copy()
    features = plotted_features([f for f in features if f in plot_df.columns])
    metrics = [m for m in metrics if m in plot_df.columns]
    pretty = {f: feature_label(f) for f in features}
    feature_order_labels = [pretty[f] for f in features]

    sns.set_theme(style="ticks", context="paper")
    with PdfPages(out_pdf) as pdf:
        for metric in metrics:
            metric_df = plot_df[["dataset_label", "method", "pert", metric] + features].dropna(subset=[metric])
            if metric_df.empty:
                continue
            long = metric_df.melt(
                id_vars=["dataset_label", "method", "pert", metric],
                value_vars=features,
                var_name="feature",
                value_name="in_feature",
            )
            long["feature_label"] = long["feature"].map(pretty)
            long["feature_status"] = long["in_feature"].astype(int).map({0: "Not in feature", 1: "In feature"})

            if orientation == "horizontal":
                fig_h = max(5.5, 0.42 * len(features))
                fig, ax = plt.subplots(figsize=(9.5, fig_h), dpi=300)
                sns.boxplot(
                    data=long,
                    x=metric,
                    y="feature_label",
                    order=feature_order_labels,
                    hue="feature_status",
                    hue_order=["In feature", "Not in feature"],
                    orient="h",
                    showfliers=False,
                    width=0.65,
                    linewidth=0.8,
                    ax=ax,
                    palette=["#B9D2E3", "#E8D8A8"],
                )
                sns.stripplot(
                    data=long.sample(min(len(long), 6000), random_state=1) if len(long) > 6000 else long,
                    x=metric,
                    y="feature_label",
                    order=feature_order_labels,
                    hue="feature_status",
                    hue_order=["In feature", "Not in feature"],
                    dodge=True,
                    orient="h",
                    size=1.6,
                    alpha=0.22,
                    linewidth=0,
                    ax=ax,
                    palette=["#1f77b4", "#8A6E2F"],
                )
                handles, labels = ax.get_legend_handles_labels()
                ax.legend(handles[:2], labels[:2], frameon=False, loc="lower right", title="")
                ax.axvline(0, color="0.75", lw=0.7, zorder=0)
                ax.set_ylabel("")
                ax.set_xlabel(metric)
                axes = [ax]
            else:
                methods = sorted(long["method"].dropna().unique())
                fig_h = max(6.0, 3.7 * len(methods))
                fig_w = max(14.0, 0.82 * len(features))
                fig, axs = plt.subplots(len(methods), 1, figsize=(fig_w, fig_h), dpi=300, squeeze=False, sharey=True)
                axes = axs.ravel().tolist()
                handles, labels = [], []
                for ax, method in zip(axes, methods):
                    sub = long[long["method"] == method]
                    draw_df = sub.sample(min(len(sub), 6000), random_state=1) if len(sub) > 6000 else sub
                    sns.boxplot(
                        data=sub,
                        x="feature_label",
                        y=metric,
                        order=feature_order_labels,
                        hue="feature_status",
                        hue_order=["In feature", "Not in feature"],
                        showfliers=False,
                        width=0.65,
                        linewidth=0.8,
                        ax=ax,
                        palette=["#B9D2E3", "#E8D8A8"],
                    )
                    sns.stripplot(
                        data=draw_df,
                        x="feature_label",
                        y=metric,
                        order=feature_order_labels,
                        hue="feature_status",
                        hue_order=["In feature", "Not in feature"],
                        dodge=True,
                        size=1.6,
                        alpha=0.22,
                        linewidth=0,
                        ax=ax,
                        palette=["#1f77b4", "#8A6E2F"],
                    )
                    handles, labels = ax.get_legend_handles_labels()
                    if ax.legend_ is not None:
                        ax.legend_.remove()
                    ax.axhline(0, color="0.75", lw=0.7, zorder=0)
                    ax.set_title(str(method), loc="left", fontsize=9.5, weight="bold")
                    ax.set_xlabel("")
                    ax.set_ylabel(metric)
                    ax.tick_params(axis="x", rotation=45, labelsize=7)
                    for label in ax.get_xticklabels():
                        label.set_horizontalalignment("right")
                    add_vertical_boxplot_annotations(
                        ax=ax,
                        sub=sub,
                        stats_df=stats_df,
                        feature_order=features,
                        metric=metric,
                        method=method,
                    )
                if handles:
                    axes[0].legend(handles[:2], labels[:2], frameon=False, loc="upper right", title="")
                axes[-1].set_xlabel("Feature")

            fig.suptitle(f"Systema validation: feature-stratified {metric}", x=0.01, ha="left", fontsize=11, weight="bold")
            for ax in axes:
                sns.despine(ax=ax)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def make_dataset_boxplot_pdf(
    df: pd.DataFrame,
    metrics: list[str],
    features: list[str],
    out_pdf: Path,
    orientation: str = "vertical",
    stats_df: pd.DataFrame | None = None,
) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
        from matplotlib.backends.backend_pdf import PdfPages  # type: ignore
        import seaborn as sns  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Plotting requires matplotlib and seaborn.") from exc

    plot_df = df.copy()
    features = plotted_features([f for f in features if f in plot_df.columns])
    metrics = [m for m in metrics if m in plot_df.columns]
    pretty = {f: feature_label(f) for f in features}
    feature_order_labels = [pretty[f] for f in features]
    method_order = ["matching-mean", "nonctl-mean"]

    sns.set_theme(style="ticks", context="paper")
    with PdfPages(out_pdf) as pdf:
        dataset_order = (
            plot_df[["dataset", "dataset_label"]]
            .drop_duplicates()
            .sort_values("dataset_label")["dataset_label"]
            .tolist()
        )
        for dataset_label in dataset_order:
            dataset_df = plot_df[plot_df["dataset_label"] == dataset_label]
            if dataset_df.empty:
                continue
            for metric in metrics:
                metric_df = dataset_df[["method", "pert", metric] + features].dropna(subset=[metric])
                if metric_df.empty:
                    continue
                long = metric_df.melt(
                    id_vars=["method", "pert", metric],
                    value_vars=features,
                    var_name="feature",
                    value_name="in_feature",
                ).dropna(subset=["in_feature"])
                if long.empty:
                    continue
                long["feature_label"] = long["feature"].map(pretty)
                long["feature_status"] = long["in_feature"].astype(int).map({0: "Not in feature", 1: "In feature"})
                methods = [m for m in method_order if m in set(long["method"])]
                methods += sorted([m for m in long["method"].dropna().unique() if m not in set(methods)])
                if not methods:
                    continue

                if orientation == "horizontal":
                    fig_w = max(8.5, 4.2 * len(methods))
                    fig_h = max(5.5, 0.42 * len(features))
                    fig, axs = plt.subplots(1, len(methods), figsize=(fig_w, fig_h), dpi=300, squeeze=False, sharex=True)
                    axes = axs.ravel().tolist()
                    for ax, method in zip(axes, methods):
                        sub = long[long["method"] == method]
                        draw_df = sub.sample(min(len(sub), 4500), random_state=1) if len(sub) > 4500 else sub
                        sns.boxplot(
                            data=sub,
                            x=metric,
                            y="feature_label",
                            order=feature_order_labels,
                            hue="feature_status",
                            hue_order=["In feature", "Not in feature"],
                            orient="h",
                            showfliers=False,
                            width=0.65,
                            linewidth=0.8,
                            ax=ax,
                            palette=["#B9D2E3", "#E8D8A8"],
                        )
                        sns.stripplot(
                            data=draw_df,
                            x=metric,
                            y="feature_label",
                            order=feature_order_labels,
                            hue="feature_status",
                            hue_order=["In feature", "Not in feature"],
                            dodge=True,
                            orient="h",
                            size=1.5,
                            alpha=0.22,
                            linewidth=0,
                            ax=ax,
                            palette=["#1f77b4", "#8A6E2F"],
                        )
                        if ax.legend_ is not None:
                            ax.legend_.remove()
                        ax.axvline(0, color="0.75", lw=0.7, zorder=0)
                        ax.set_title(method, fontsize=9.5, weight="bold")
                        ax.set_xlabel(metric)
                        ax.set_ylabel("")
                else:
                    fig_h = max(6.0, 3.7 * len(methods))
                    fig_w = max(14.0, 0.82 * len(features))
                    fig, axs = plt.subplots(len(methods), 1, figsize=(fig_w, fig_h), dpi=300, squeeze=False, sharey=True)
                    axes = axs.ravel().tolist()
                    for ax, method in zip(axes, methods):
                        sub = long[long["method"] == method]
                        draw_df = sub.sample(min(len(sub), 4500), random_state=1) if len(sub) > 4500 else sub
                        sns.boxplot(
                            data=sub,
                            x="feature_label",
                            y=metric,
                            order=feature_order_labels,
                            hue="feature_status",
                            hue_order=["In feature", "Not in feature"],
                            showfliers=False,
                            width=0.65,
                            linewidth=0.8,
                            ax=ax,
                            palette=["#B9D2E3", "#E8D8A8"],
                        )
                        sns.stripplot(
                            data=draw_df,
                            x="feature_label",
                            y=metric,
                            order=feature_order_labels,
                            hue="feature_status",
                            hue_order=["In feature", "Not in feature"],
                            dodge=True,
                            size=1.5,
                            alpha=0.22,
                            linewidth=0,
                            ax=ax,
                            palette=["#1f77b4", "#8A6E2F"],
                        )
                        if ax.legend_ is not None:
                            ax.legend_.remove()
                        ax.axhline(0, color="0.75", lw=0.7, zorder=0)
                        ax.set_title(method, loc="left", fontsize=9.5, weight="bold")
                        ax.set_xlabel("")
                        ax.set_ylabel(metric)
                        ax.tick_params(axis="x", rotation=45, labelsize=7)
                        for label in ax.get_xticklabels():
                            label.set_horizontalalignment("right")
                        add_vertical_boxplot_annotations(
                            ax=ax,
                            sub=sub,
                            stats_df=stats_df,
                            feature_order=features,
                            metric=metric,
                            method=method,
                            dataset_label=dataset_label,
                        )
                    axes[-1].set_xlabel("Feature")

                handles, labels = axes[0].get_legend_handles_labels()
                if handles:
                    fig.legend(handles[:2], labels[:2], frameon=False, loc="upper right", bbox_to_anchor=(0.98, 0.98), title="")
                fig.suptitle(
                    f"Systema validation: {dataset_label} feature-stratified {metric}",
                    x=0.01,
                    ha="left",
                    fontsize=11,
                    weight="bold",
                )
                for ax in axes:
                    sns.despine(ax=ax)
                fig.tight_layout(rect=[0, 0, 1, 0.95])
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)


def wrap_axis_label(label: str, width: int = 13) -> str:
    import textwrap

    label = label.replace(" / ", " /\n")
    if "\n" in label:
        return label
    return "\n".join(textwrap.wrap(label, width=width, break_long_words=False)) or label


def draw_box_points(ax, x: float, values: np.ndarray, color: str, rng: np.random.Generator, max_points: int = 350) -> None:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return
    if len(vals) > max_points:
        vals = rng.choice(vals, size=max_points, replace=False)
    jitter = rng.normal(0, 0.026, len(vals))
    ax.scatter(
        np.full_like(vals, x, dtype=float) + jitter,
        vals,
        s=5,
        c=color,
        alpha=0.18,
        linewidths=0,
        zorder=2,
    )


def make_reference_feature_boxplot_pdf(
    df: pd.DataFrame,
    metrics: list[str],
    features: list[str],
    out_pdf: Path,
    stats_df: pd.DataFrame,
    by_dataset: bool = False,
) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
        from matplotlib.backends.backend_pdf import PdfPages  # type: ignore
        from matplotlib.lines import Line2D  # type: ignore
        from matplotlib.patches import Patch  # type: ignore
        import seaborn as sns  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Plotting requires matplotlib and seaborn.") from exc

    plot_df = df.copy()
    features = plotted_features([f for f in features if f in plot_df.columns])
    metrics = [m for m in metrics if m in plot_df.columns]
    if not features or not metrics:
        return

    sns.set_theme(style="ticks", context="paper")
    rng = np.random.default_rng(3)

    if by_dataset:
        groups = (
            plot_df[["dataset", "dataset_label"]]
            .drop_duplicates()
            .sort_values("dataset_label")
            .itertuples(index=False)
        )
        plot_groups = [(label, plot_df[plot_df["dataset_label"] == label]) for _, label in groups]
    else:
        plot_groups = [("All datasets", plot_df)]

    with PdfPages(out_pdf) as pdf:
        for group_label, group_df in plot_groups:
            if group_df.empty:
                continue
            scgpt_method = select_scgpt_method(group_df)
            if scgpt_method is None:
                continue
            reference_methods = reference_methods_for_df(group_df, scgpt_method=scgpt_method)
            if not reference_methods:
                continue

            for metric in metrics:
                metric_df = group_df[["method", "pert", metric] + features].dropna(subset=[metric])
                if metric_df.empty:
                    continue
                scgpt_df = metric_df[metric_df["method"].astype(str) == scgpt_method]
                if scgpt_df.empty:
                    continue

                box_values: list[np.ndarray] = []
                box_positions: list[float] = []
                box_widths: list[float] = []
                box_colors: list[str] = []
                box_point_colors: list[str] = []
                n_labels: list[tuple[float, int, str]] = []
                ref_positions: dict[str, float] = {}
                feature_positions: dict[tuple[str, str], float] = {}

                x = 1.0
                for method in reference_methods:
                    vals = pd.to_numeric(
                        metric_df.loc[metric_df["method"].astype(str) == method, metric],
                        errors="coerce",
                    ).dropna().astype(float).values
                    if len(vals) == 0:
                        continue
                    ref_positions[method] = x
                    box_values.append(vals)
                    box_positions.append(x)
                    box_widths.append(0.48)
                    box_colors.append(BOX_COLORS.get(method, "#D9D9D9"))
                    box_point_colors.append(POINT_COLORS.get(method, "#565F69"))
                    n_labels.append((x, len(vals), "#565F69"))
                    x += 1.0

                feature_start = x + 0.35
                feature_step = 1.14
                feature_centers: dict[str, float] = {}
                for idx, feature in enumerate(features):
                    center = feature_start + idx * feature_step
                    feature_centers[feature] = center
                    for status_value, status_label, offset in [
                        (1, "In feature", -0.18),
                        (0, "Not in feature", 0.18),
                    ]:
                        vals = pd.to_numeric(
                            scgpt_df.loc[scgpt_df[feature].astype(int) == status_value, metric],
                            errors="coerce",
                        ).dropna().astype(float).values
                        xpos = center + offset
                        feature_positions[(feature, status_label)] = xpos
                        n_labels.append((xpos, len(vals), "#2F5F7F" if status_label == "In feature" else "#7A642E"))
                        if len(vals) == 0:
                            continue
                        box_values.append(vals)
                        box_positions.append(xpos)
                        box_widths.append(0.27)
                        box_colors.append(BOX_COLORS[status_label])
                        box_point_colors.append(POINT_COLORS[status_label])

                if not box_values:
                    continue

                all_values = np.concatenate([v[np.isfinite(v)] for v in box_values if len(v)])
                if len(all_values) == 0:
                    continue
                y_min = float(np.nanmin(all_values))
                y_max = float(np.nanmax(all_values))
                y_range = y_max - y_min
                if not np.isfinite(y_range) or y_range == 0:
                    y_range = max(abs(y_max), 1.0)

                if stats_df is not None and not stats_df.empty:
                    stats_sub = stats_df[(stats_df["metric"] == metric)].copy()
                    if by_dataset and "dataset_label" in stats_sub.columns:
                        stats_sub = stats_sub[stats_sub["dataset_label"] == group_label]
                    stats_sub = stats_sub[
                        (stats_sub["feature"].isin(features))
                        & (stats_sub["reference_method"].isin(reference_methods))
                        & (stats_sub["feature_status"].isin(["In feature", "Not in feature"]))
                    ]
                else:
                    stats_sub = pd.DataFrame()

                sig_counts: dict[tuple[str, str], int] = {}
                if not stats_sub.empty:
                    sig_only = stats_sub[np.isfinite(pd.to_numeric(stats_sub["wilcoxon_p_value"], errors="coerce"))].copy()
                    sig_only["stars"] = sig_only["wilcoxon_p_value"].map(p_value_stars)
                    sig_only = sig_only[sig_only["stars"] != ""]
                    sig_counts = (
                        sig_only.groupby(["feature", "feature_status"])
                        .size()
                        .to_dict()
                    )
                max_stack = max(sig_counts.values(), default=0)
                lower_pad = 0.24 * y_range
                upper_pad = (0.26 + 0.13 * max_stack) * y_range

                fig_w = max(14.5, 4.2 + 1.12 * len(features))
                fig_h = 6.2 + 0.18 * max_stack
                fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)

                bp = ax.boxplot(
                    box_values,
                    positions=box_positions,
                    widths=box_widths,
                    patch_artist=True,
                    showfliers=False,
                    medianprops=dict(color="#C23B30", linewidth=1.05),
                    boxprops=dict(linewidth=0.78, color="#222831"),
                    whiskerprops=dict(linewidth=0.7, color="#222831"),
                    capprops=dict(linewidth=0.7, color="#222831"),
                )
                for patch, color in zip(bp["boxes"], box_colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.96)
                for xpos, vals, color in zip(box_positions, box_values, box_point_colors):
                    draw_box_points(ax, xpos, vals, color, rng)

                # n annotations use an axes-relative y coordinate so they stay uniform.
                from matplotlib.transforms import blended_transform_factory  # type: ignore

                n_transform = blended_transform_factory(ax.transData, ax.transAxes)
                for xpos, n, color in n_labels:
                    ax.text(
                        xpos,
                        -0.085,
                        f"n={n}",
                        transform=n_transform,
                        ha="center",
                        va="top",
                        fontsize=5.65,
                        color=color,
                        clip_on=False,
                    )

                # Significant reference-vs-feature comparisons. Bracket color encodes
                # which reference method was tested; r_g remains in the CSV only.
                if not stats_sub.empty:
                    stats_plot = stats_sub.copy()
                    stats_plot["p_numeric"] = pd.to_numeric(stats_plot["wilcoxon_p_value"], errors="coerce")
                    stats_plot["stars"] = stats_plot["p_numeric"].map(p_value_stars)
                    stats_plot = stats_plot[stats_plot["stars"] != ""]
                    ref_rank = {m: i for i, m in enumerate(reference_methods)}
                    stats_plot["ref_rank"] = stats_plot["reference_method"].map(ref_rank).fillna(99)
                    stats_plot = stats_plot.sort_values(["feature", "feature_status", "ref_rank", "p_numeric"])

                    y_base = y_max + 0.08 * y_range
                    y_step = 0.125 * y_range
                    bracket_h = 0.025 * y_range
                    local_half_width = 0.13
                    stack_counts: dict[tuple[str, str], int] = {}

                    for _, stat_row in stats_plot.iterrows():
                        feature = str(stat_row["feature"])
                        status_label = str(stat_row["feature_status"])
                        xpos = feature_positions.get((feature, status_label))
                        if xpos is None:
                            continue
                        key = (feature, status_label)
                        stack_idx = stack_counts.get(key, 0)
                        stack_counts[key] = stack_idx + 1
                        ref_method = str(stat_row["reference_method"])
                        line_color = REFERENCE_METHOD_COLORS.get(ref_method, "#1B2530")
                        y = y_base + stack_idx * y_step
                        x1 = xpos - local_half_width
                        x2 = xpos + local_half_width
                        ax.plot(
                            [x1, x1, x2, x2],
                            [y, y + bracket_h, y + bracket_h, y],
                            color=line_color,
                            lw=0.72,
                            clip_on=False,
                        )
                        ax.text(
                            xpos,
                            y + bracket_h + 0.008 * y_range,
                            f"{stat_row['stars']}\np={format_p_value(float(stat_row['p_numeric']))}",
                            ha="center",
                            va="bottom",
                            fontsize=4.75,
                            color=line_color,
                            linespacing=0.86,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=0.84, pad=0.12),
                            clip_on=False,
                        )

                xticks = list(ref_positions.values()) + [feature_centers[f] for f in features]
                xticklabels = [
                    REFERENCE_METHOD_LABELS.get(method, method)
                    for method in ref_positions.keys()
                ] + [wrap_axis_label(feature_label(f)) for f in features]

                ax.set_xlim(0.35, (feature_centers[features[-1]] if features else x) + 0.6)
                ax.set_ylim(y_min - lower_pad, y_max + upper_pad)
                ax.set_xticks(xticks)
                ax.set_xticklabels(xticklabels, fontsize=6.6)
                ax.set_ylabel(metric, fontsize=9)
                ax.axhline(0, color="0.75", lw=0.65, zorder=0)
                if ref_positions and features:
                    ax.axvline(max(ref_positions.values()) + 0.55, color="#B8C0C8", lw=0.8)
                ax.grid(axis="y", color="#E6E9ED", lw=0.65)
                ax.set_title(
                    f"{group_label}: {metric}",
                    loc="left",
                    fontsize=11,
                    weight="bold",
                    pad=18,
                )
                ax.text(
                    0,
                    1.015,
                    "Reference methods are unstratified; feature boxes are scGPT only. Bracket color indicates the reference comparison.",
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=7.2,
                    color="#4C5967",
                )

                box_handles = [
                    Patch(facecolor=BOX_COLORS[m], edgecolor="#222831", label=REFERENCE_METHOD_LABELS.get(m, m).replace("\n", " "))
                    for m in ref_positions.keys()
                ]
                box_handles.extend(
                    [
                        Patch(facecolor=BOX_COLORS["In feature"], edgecolor="#222831", label="scGPT: in feature"),
                        Patch(facecolor=BOX_COLORS["Not in feature"], edgecolor="#222831", label="scGPT: not in feature"),
                    ]
                )
                bracket_handles = [
                    Line2D(
                        [0],
                        [0],
                        color=REFERENCE_METHOD_COLORS.get(m, "#1B2530"),
                        lw=1.0,
                        label=f"Bracket vs {REFERENCE_METHOD_LABELS.get(m, m).replace(chr(10), ' ')}",
                    )
                    for m in ref_positions.keys()
                ]
                ax.legend(
                    handles=box_handles + bracket_handles,
                    loc="upper left",
                    bbox_to_anchor=(0, 1.0),
                    frameon=False,
                    fontsize=6.4,
                    ncol=min(3, len(box_handles + bracket_handles)),
                    handlelength=1.4,
                    columnspacing=1.0,
                )
                sns.despine(ax=ax)
                fig.tight_layout(rect=[0.01, 0.07, 0.995, 0.94])
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)


def main() -> None:
    args = parse_args()
    args.data_dir = args.data_dir or (args.systema_root / "data")
    args.results_dir = args.results_dir or (args.systema_root / "results")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    specs = [s for s in DATASET_SPECS if s.dataset in set(args.datasets)]
    if not specs:
        raise ValueError("No requested datasets matched the Systema dataset list.")

    results_df, missing_df = load_or_compute_results(args, specs)
    missing_path = args.out_dir / "systema_missing_required_artifacts.csv"
    missing_df.to_csv(missing_path, index=False)
    if not missing_df.empty:
        print(f"Missing artifact report: {missing_path}")
    else:
        print(f"No missing required artifacts. Wrote empty report: {missing_path}")

    if results_df.empty:
        empty_path = args.out_dir / "systema_feature_validation_empty_results.txt"
        empty_path.write_text(
            "No Systema results were computed. Check systema_missing_required_artifacts.csv "
            "for missing h5ad and post-gt/post-pred files.\n"
        )
        print(f"No results available. Wrote: {empty_path}")
        return

    dataset_to_name = {s.dataset: s.dataset_name for s in DATASET_SPECS}
    dataset_to_label = {s.dataset: s.label for s in DATASET_SPECS}
    if "dataset_name" not in results_df.columns:
        results_df["dataset_name"] = results_df["dataset"].map(dataset_to_name)
    if "dataset_label" not in results_df.columns:
        results_df["dataset_label"] = results_df["dataset"].map(dataset_to_label).fillna(results_df["dataset"].astype(str))
    for base in ["mse_all", "mse_20de", "mse_all_allpert", "mse_20de_allpert"]:
        rmse = base.replace("mse", "rmse")
        if base in results_df.columns and rmse not in results_df.columns:
            results_df[rmse] = np.sqrt(pd.to_numeric(results_df[base], errors="coerce"))

    go_terms = load_go_terms(args.go_csv)
    collectri_counts = load_collectri_counts(args.collectri_csv, allow_download=not args.no_collectri_download)
    string_degree = build_string_degree(args.string_links_gz, args.string_aliases_gz, threshold=args.string_threshold)

    ann_parts = []
    for dataset, sub in results_df.groupby("dataset"):
        ann = annotate_conditions(sub["pert"].unique(), go_terms, string_degree, collectri_counts)
        ann["dataset"] = dataset
        ann_parts.append(ann)
    annotations = pd.concat(ann_parts, ignore_index=True) if ann_parts else pd.DataFrame()

    merged = results_df.merge(annotations, on=["dataset", "pert"], how="left", suffixes=("", "_feature"))
    metrics = [m for m in SYSTEMA_METRICS + MANUSCRIPT_METRICS if m in merged.columns]
    features = [f for f in FEATURE_COLUMNS if f in merged.columns]
    reference_stats_df = reference_feature_stats(merged, metrics=metrics, features=features)
    reference_stats_by_dataset_df = reference_feature_stats(
        merged,
        metrics=metrics,
        features=features,
        group_cols=["dataset", "dataset_label"],
    )

    results_path = args.out_dir / "systema_feature_stratified_results_with_manuscript_metrics.csv"
    ann_path = args.out_dir / "systema_perturbation_target_gene_features.csv"
    stats_path = args.out_dir / "systema_reference_vs_scgpt_feature_stats.csv"
    stats_by_dataset_path = args.out_dir / "systema_reference_vs_scgpt_feature_stats_by_dataset.csv"
    merged.to_csv(results_path, index=False)
    annotations.to_csv(ann_path, index=False)
    reference_stats_df.to_csv(stats_path, index=False)
    reference_stats_by_dataset_df.to_csv(stats_by_dataset_path, index=False)
    print(f"Saved annotated results: {results_path}")
    print(f"Saved perturbation feature annotations: {ann_path}")
    print(f"Saved reference-vs-scGPT feature stats: {stats_path}")
    print(f"Saved dataset-specific reference-vs-scGPT feature stats: {stats_by_dataset_path}")

    if args.plot:
        out_pdf = args.out_dir / "systema_reference_vs_scgpt_feature_metric_boxplots.pdf"
        make_reference_feature_boxplot_pdf(
            merged,
            metrics=metrics,
            features=features,
            out_pdf=out_pdf,
            stats_df=reference_stats_df,
            by_dataset=False,
        )
        print(f"Saved boxplot PDF: {out_pdf}")
        dataset_pdf = args.out_dir / "systema_reference_vs_scgpt_feature_metric_boxplots_by_dataset.pdf"
        make_reference_feature_boxplot_pdf(
            merged,
            metrics=metrics,
            features=features,
            out_pdf=dataset_pdf,
            stats_df=reference_stats_by_dataset_df,
            by_dataset=True,
        )
        print(f"Saved dataset-specific boxplot PDF: {dataset_pdf}")


if __name__ == "__main__":
    main()
