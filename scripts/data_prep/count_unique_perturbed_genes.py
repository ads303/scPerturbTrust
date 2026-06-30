#!/usr/bin/env python
"""Count unique perturbed target genes in a perturbation table."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from scperturbtrust.features import unique_perturbed_genes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="CSV with perturbation labels.")
    parser.add_argument(
        "--perturbation-column",
        default="perturbation",
        help="Column containing labels such as ctrl+MAP7D1 or PLK4+STIL.",
    )
    parser.add_argument("--out", type=Path, help="Optional CSV for the unique gene list.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    if args.perturbation_column not in df.columns:
        raise ValueError(f"Column not found: {args.perturbation_column}")

    genes = unique_perturbed_genes(df[args.perturbation_column])
    print(f"n_perturbations={len(df)}")
    print(f"n_unique_perturbed_genes={len(genes)}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"gene": genes}).to_csv(args.out, index=False)
        print(args.out.resolve())


if __name__ == "__main__":
    main()
