"""Query-level feature construction helpers.

These functions are intentionally lightweight. They cover the reusable pieces
needed by the manuscript analyses while leaving dataset-specific extraction
logic in scripts.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd


CONTROL_TOKENS = {"ctrl", "control", "non-targeting", "non_targeting", "ntc"}


GO_CC_PATTERNS: dict[str, tuple[str, ...]] = {
    "is_mitochondrial": ("mitochond",),
    "is_nucleus_chromatin": ("nucleus", "nuclear", "chromatin", "chromosome"),
    "is_nucleolus_nuclear_body": ("nucleolus", "nuclear body"),
    "is_rnp_translation_complex": (
        "ribonucleoprotein",
        "ribosome",
        "translation",
        "spliceosom",
        "rnp",
    ),
    "is_cytosol_cytoplasm": ("cytosol", "cytoplasm", "cytoplasmic"),
    "is_cytoskeleton_centrosome": (
        "cytoskeleton",
        "microtubule",
        "centrosome",
        "spindle",
    ),
    "is_plasma_membrane_surface": (
        "plasma membrane",
        "cell surface",
        "membrane raft",
        "external side of plasma membrane",
    ),
    "is_endomembrane_vesicle": (
        "endomembrane",
        "vesicle",
        "endosome",
        "lysosome",
        "golgi",
        "endoplasmic reticulum",
    ),
    "is_extracellular_matrix": ("extracellular matrix", "basement membrane"),
    "is_other_component_or_complex": ("protein-containing complex", "macromolecular complex"),
}


@dataclass(frozen=True)
class FeatureThresholds:
    """Median thresholds used for binary GO-CC summary features."""

    cc_rich: float
    cc_compartment_diverse: float


def parse_perturbation_genes(label: str, control_tokens: Iterable[str] | None = None) -> list[str]:
    """Return perturbed target genes from a perturbation-condition label.

    Examples
    --------
    ``"ctrl+MAP7D1"`` returns ``["MAP7D1"]`` and ``"PLK4+STIL"`` returns
    ``["PLK4", "STIL"]``. Control tokens are treated as non-targeting guide
    notation and are not counted as perturbed genes.
    """

    controls = {t.lower() for t in (control_tokens or CONTROL_TOKENS)}
    if not isinstance(label, str):
        return []

    genes: list[str] = []
    for token in re.split(r"[+,_;|\s]+", label.strip()):
        token = token.strip()
        if not token:
            continue
        if token.lower() in controls:
            continue
        genes.append(token)
    return genes


def unique_perturbed_genes(labels: Iterable[str]) -> list[str]:
    """Return sorted unique perturbed target genes from condition labels."""

    genes: set[str] = set()
    for label in labels:
        genes.update(parse_perturbation_genes(label))
    return sorted(genes)


def load_gene_to_go_terms(
    go_csv: str | Path,
    gene_col: str = "gene",
    term_col: str = "direct_class_label",
) -> dict[str, set[str]]:
    """Load a gene-to-GO-CC-term mapping from a CSV file."""

    df = pd.read_csv(go_csv)
    missing = {gene_col, term_col} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required GO columns: {sorted(missing)}")

    df = df[[gene_col, term_col]].dropna()
    df[gene_col] = df[gene_col].astype(str).str.strip()
    df[term_col] = df[term_col].astype(str).str.strip().str.lower()
    df = df.loc[df[gene_col].ne("") & df[term_col].ne("")]
    return df.groupby(gene_col)[term_col].apply(set).to_dict()


def match_go_compartments(terms: Iterable[str]) -> dict[str, int]:
    """Map GO-CC terms to reduced binary compartment features."""

    text = " | ".join(str(t).lower() for t in terms)
    out: dict[str, int] = {}
    for feature, patterns in GO_CC_PATTERNS.items():
        out[feature] = int(any(pattern in text for pattern in patterns))
    return out


def build_go_cc_features(
    perturbations: pd.Series,
    gene_to_terms: dict[str, set[str]],
    thresholds: FeatureThresholds | None = None,
) -> tuple[pd.DataFrame, FeatureThresholds]:
    """Construct GO-CC binary features for perturbation-condition labels."""

    rows: list[dict[str, object]] = []
    for perturbation in perturbations.astype(str):
        genes = parse_perturbation_genes(perturbation)
        terms: set[str] = set()
        for gene in genes:
            terms.update(gene_to_terms.get(gene, set()))
        compartments = match_go_compartments(terms)
        rows.append(
            {
                "perturbation": perturbation,
                "target_genes": ";".join(genes),
                "n_target_genes": len(genes),
                "cc_term_count": len(terms),
                "cc_compartment_count": int(sum(compartments.values())),
                **compartments,
            }
        )

    features = pd.DataFrame(rows)
    if thresholds is None:
        thresholds = FeatureThresholds(
            cc_rich=float(features["cc_term_count"].median()),
            cc_compartment_diverse=float(features["cc_compartment_count"].median()),
        )

    features["cc_rich"] = (features["cc_term_count"] > thresholds.cc_rich).astype(int)
    features["cc_compartment_diverse"] = (
        features["cc_compartment_count"] > thresholds.cc_compartment_diverse
    ).astype(int)
    return features, thresholds


def aggregate_gene_scores(
    perturbations: pd.Series,
    gene_scores: pd.DataFrame,
    score_col: str,
    gene_col: str = "gene",
    output_col: str | None = None,
) -> pd.DataFrame:
    """Sum gene-level scores across perturbed target genes."""

    output = output_col or f"{score_col}_sum"
    scores = gene_scores[[gene_col, score_col]].copy()
    scores[gene_col] = scores[gene_col].astype(str).str.strip()
    score_map = dict(zip(scores[gene_col], pd.to_numeric(scores[score_col], errors="coerce")))

    rows = []
    for perturbation in perturbations.astype(str):
        genes = parse_perturbation_genes(perturbation)
        values = [score_map.get(g, 0) for g in genes]
        rows.append(
            {
                "perturbation": perturbation,
                output: float(np.nansum(values)),
                f"{output}_log10_plus1": float(np.log10(np.nansum(values) + 1)),
            }
        )
    return pd.DataFrame(rows)
