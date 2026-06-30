#!/usr/bin/env python
"""Random-forest reliability calibration for matched query features.

This script implements the calibration analysis described in the Methods:
median-thresholded binary reliability labels, shared binary query features,
out-of-fold probabilities, ROC-AUC, Brier score and expected calibration error.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score

from scperturbtrust.modeling import (
    make_random_forest_calibration_pipeline,
    out_of_fold_probabilities,
)
from scperturbtrust.stats import bootstrap_ci, expected_calibration_error


DEFAULT_FEATURES = [
    "is_mitochondrial",
    "is_nucleus_chromatin",
    "is_nucleolus_nuclear_body",
    "is_rnp_translation_complex",
    "is_cytosol_cytoplasm",
    "is_cytoskeleton_centrosome",
    "is_plasma_membrane_surface",
    "is_endomembrane_vesicle",
    "is_extracellular_matrix",
    "cc_rich",
    "cc_compartment_diverse",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="CSV containing features and metric.")
    parser.add_argument("--metric", required=True, help="Continuous performance metric to threshold.")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--features",
        nargs="*",
        default=DEFAULT_FEATURES,
        help="Feature columns to use. Defaults to common binary GO-CC features.",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    missing = [c for c in [args.metric, *args.features] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df[[args.metric, *args.features]].dropna().copy()
    y = (data[args.metric] > data[args.metric].median()).astype(int).to_numpy()
    x = data[args.features].astype(float)

    model = make_random_forest_calibration_pipeline(random_state=args.random_state)
    repeated_cv = RepeatedStratifiedKFold(
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        random_state=args.random_state,
    )
    aucs = cross_val_score(model, x, y, cv=repeated_cv, scoring="roc_auc")

    y_prob = out_of_fold_probabilities(
        x,
        y,
        model=model,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )

    brier = brier_score_loss(y, y_prob)
    brier_ci = bootstrap_ci(
        np.arange(len(y)),
        statistic=lambda idx: brier_score_loss(y[idx.astype(int)], y_prob[idx.astype(int)]),
        random_state=args.random_state,
    )
    ece = expected_calibration_error(y, y_prob)
    oof_auc = roc_auc_score(y, y_prob)

    summary = pd.DataFrame(
        [
            {
                "n": len(y),
                "positive_class_fraction": y.mean(),
                "median_threshold": data[args.metric].median(),
                "repeated_cv_auc_mean": aucs.mean(),
                "repeated_cv_auc_sd": aucs.std(ddof=1),
                "out_of_fold_auc": oof_auc,
                "brier_score": brier,
                "brier_ci_low": brier_ci[0],
                "brier_ci_high": brier_ci[1],
                "ece": ece,
            }
        ]
    )
    summary.to_csv(args.out_dir / "calibration_summary.csv", index=False)

    pd.DataFrame(
        {
            "y_true": y,
            "y_prob": y_prob,
        }
    ).to_csv(args.out_dir / "out_of_fold_probabilities.csv", index=False)

    print(summary.to_string(index=False))
    print(args.out_dir.resolve())


if __name__ == "__main__":
    main()
