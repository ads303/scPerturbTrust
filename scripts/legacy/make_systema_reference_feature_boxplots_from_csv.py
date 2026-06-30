#!/usr/bin/env python3
"""
Create Systema reference-vs-feature boxplots from the annotated Colab CSV.

Layout per dataset/metric:
  Matching mean | Non-control mean | scGPT overall | feature-wise scGPT in/out boxes

Statistical tests:
  Each scGPT feature-stratified box is compared against each unstratified
  reference distribution by two-sided Mann-Whitney U. Significant comparisons
  are annotated with brackets, stars, and p-values. Rank-biserial effect sizes
  are saved to CSV, but not drawn on the figure.
"""

from __future__ import annotations

import argparse
import math
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats as scipy_stats


DEFAULT_INPUT = Path(
    "/Users/adityasriram/Downloads/systema_feature_validation_outputs_colab/"
    "systema_feature_stratified_results_with_manuscript_metrics.csv"
)

REFERENCE_METHODS = ["matching-mean", "nonctl-mean", "scgpt"]
REFERENCE_LABELS = {
    "matching-mean": "Matching\nmean",
    "nonctl-mean": "Non-control\nmean",
    "scgpt": "scGPT\noverall",
}
REFERENCE_COLORS = {
    "matching-mean": "#4C78A8",
    "nonctl-mean": "#7C7C7C",
    "scgpt": "#1B2530",
}
BOX_COLORS = {
    "matching-mean": "#BFC7CF",
    "nonctl-mean": "#D6D6D6",
    "scgpt": "#ECECEC",
    "In feature": "#B9D2E3",
    "Not in feature": "#E8D8A8",
}
POINT_COLORS = {
    "matching-mean": "#536170",
    "nonctl-mean": "#596069",
    "scgpt": "#596069",
    "In feature": "#1F77B4",
    "Not in feature": "#8A6E2F",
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
FEATURES = list(FEATURE_LABELS)
METRICS = [
    "one gene",
    "train",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=Path("systema_reference_feature_boxplots_from_csv"))
    parser.add_argument("--metrics", nargs="*", default=None)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--max-points", type=int, default=260)
    parser.add_argument("--preview", action="store_true")
    return parser.parse_args()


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


def clean_values(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").dropna().astype(float).values
    return values[np.isfinite(values)]


def wrapped_label(label: str) -> str:
    label = label.replace(" / ", " /\n")
    if "\n" in label:
        return label
    return "\n".join(textwrap.wrap(label, width=13, break_long_words=False)) or label


def compute_reference_feature_stats(df: pd.DataFrame, metrics: list[str], features: list[str]) -> pd.DataFrame:
    rows = []
    for dataset_label, dataset_df in df.groupby("dataset_label", dropna=False):
        scgpt_df = dataset_df[dataset_df["method"] == "scgpt"]
        if scgpt_df.empty:
            continue
        reference_methods = [m for m in REFERENCE_METHODS if m in set(dataset_df["method"])]
        for metric in metrics:
            if metric not in dataset_df.columns:
                continue
            reference_values = {
                method: clean_values(dataset_df.loc[dataset_df["method"] == method, metric])
                for method in reference_methods
            }
            for feature in features:
                if feature not in scgpt_df.columns:
                    continue
                for status_value, status_label in [(1, "In feature"), (0, "Not in feature")]:
                    feature_values = clean_values(scgpt_df.loc[scgpt_df[feature].astype(int) == status_value, metric])
                    for reference_method, ref_values in reference_values.items():
                        if len(feature_values) >= 2 and len(ref_values) >= 2:
                            u_stat, p_value = scipy_stats.mannwhitneyu(
                                feature_values,
                                ref_values,
                                alternative="two-sided",
                                method="auto",
                            )
                            rank_biserial = (2.0 * u_stat / (len(feature_values) * len(ref_values))) - 1.0
                        else:
                            u_stat, p_value, rank_biserial = np.nan, np.nan, np.nan
                        rows.append(
                            {
                                "dataset_label": dataset_label,
                                "metric": metric,
                                "feature": feature,
                                "feature_label": FEATURE_LABELS.get(feature, feature),
                                "feature_status": status_label,
                                "reference_method": reference_method,
                                "n_reference": int(len(ref_values)),
                                "n_scgpt_feature": int(len(feature_values)),
                                "median_reference": float(np.nanmedian(ref_values)) if len(ref_values) else np.nan,
                                "median_scgpt_feature": float(np.nanmedian(feature_values)) if len(feature_values) else np.nan,
                                "mean_reference": float(np.nanmean(ref_values)) if len(ref_values) else np.nan,
                                "mean_scgpt_feature": float(np.nanmean(feature_values)) if len(feature_values) else np.nan,
                                "mannwhitney_u": u_stat,
                                "p_value": p_value,
                                "rank_biserial_rg": rank_biserial,
                                "stars": p_value_stars(p_value),
                            }
                        )
    return pd.DataFrame(rows)


def draw_points(ax, x: float, values: np.ndarray, color: str, rng: np.random.Generator, max_points: int) -> None:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return
    if len(vals) > max_points:
        vals = rng.choice(vals, size=max_points, replace=False)
    jitter = rng.normal(0, 0.026, len(vals))
    ax.scatter(
        np.full(len(vals), x, dtype=float) + jitter,
        vals,
        s=5,
        c=color,
        alpha=0.18,
        linewidths=0,
        zorder=2,
    )


def build_plot_boxes(
    dataset_df: pd.DataFrame,
    metric: str,
    features: list[str],
) -> tuple[
    list[np.ndarray],
    list[float],
    list[float],
    list[str],
    list[str],
    dict[str, float],
    dict[str, float],
    dict[tuple[str, str], float],
    list[tuple[float, int, str]],
]:
    box_values = []
    positions = []
    widths = []
    box_colors = []
    point_colors = []
    ref_positions = {}
    feature_centers = {}
    feature_positions = {}
    n_labels = []

    x = 1.0
    for method in REFERENCE_METHODS:
        vals = clean_values(dataset_df.loc[dataset_df["method"] == method, metric])
        if len(vals) == 0:
            continue
        ref_positions[method] = x
        box_values.append(vals)
        positions.append(x)
        widths.append(0.48)
        box_colors.append(BOX_COLORS[method])
        point_colors.append(POINT_COLORS[method])
        n_labels.append((x, len(vals), "#565F69"))
        x += 1.0

    scgpt_df = dataset_df[dataset_df["method"] == "scgpt"]
    feature_start = x + 0.55
    feature_step = 1.42
    for i, feature in enumerate(features):
        center = feature_start + i * feature_step
        feature_centers[feature] = center
        for status_value, status_label, offset in [(1, "In feature", -0.24), (0, "Not in feature", 0.24)]:
            vals = clean_values(scgpt_df.loc[scgpt_df[feature].astype(int) == status_value, metric])
            xpos = center + offset
            feature_positions[(feature, status_label)] = xpos
            n_labels.append((xpos, len(vals), "#2F5F7F" if status_label == "In feature" else "#7A642E"))
            if len(vals) == 0:
                continue
            box_values.append(vals)
            positions.append(xpos)
            widths.append(0.30)
            box_colors.append(BOX_COLORS[status_label])
            point_colors.append(POINT_COLORS[status_label])

    return (
        box_values,
        positions,
        widths,
        box_colors,
        point_colors,
        ref_positions,
        feature_centers,
        feature_positions,
        n_labels,
    )


def plot_dataset_metric(
    ax,
    dataset_label: str,
    dataset_df: pd.DataFrame,
    metric: str,
    features: list[str],
    stats_df: pd.DataFrame,
    rng: np.random.Generator,
    max_points: int,
) -> bool:
    (
        box_values,
        positions,
        widths,
        box_colors,
        point_colors,
        ref_positions,
        feature_centers,
        feature_positions,
        n_labels,
    ) = build_plot_boxes(dataset_df, metric, features)

    if not box_values:
        return False
    finite_values = [v[np.isfinite(v)] for v in box_values if len(v)]
    if not finite_values:
        return False
    all_values = np.concatenate(finite_values)
    if len(all_values) == 0:
        return False

    y_min = float(np.nanmin(all_values))
    y_max = float(np.nanmax(all_values))
    y_range = y_max - y_min
    if not np.isfinite(y_range) or y_range == 0:
        y_range = max(abs(y_max), 1.0)

    stats_sub = stats_df[
        (stats_df["dataset_label"] == dataset_label)
        & (stats_df["metric"] == metric)
        & (stats_df["feature"].isin(features))
        & (stats_df["stars"] != "")
    ].copy()
    ref_rank = {method: i for i, method in enumerate(REFERENCE_METHODS)}
    stats_sub["ref_rank"] = stats_sub["reference_method"].map(ref_rank).fillna(99)
    stats_sub = stats_sub.sort_values(["feature", "feature_status", "ref_rank", "p_value"])

    sig_counts = stats_sub.groupby(["feature", "feature_status"]).size().to_dict() if not stats_sub.empty else {}
    max_stack = max(sig_counts.values(), default=0)
    y_step = 0.095 * y_range
    bracket_h = 0.022 * y_range
    lower_pad = 0.24 * y_range
    min_upper_pad = 0.16 * y_range

    bp = ax.boxplot(
        box_values,
        positions=positions,
        widths=widths,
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
    for xpos, vals, color in zip(positions, box_values, point_colors):
        draw_points(ax, xpos, vals, color, rng, max_points=max_points)

    n_transform = ax.get_xaxis_transform()
    for xpos, n, color in n_labels:
        ax.text(
            xpos,
            -0.088,
            f"n={n}",
            transform=n_transform,
            ha="center",
            va="top",
            fontsize=5.6,
            color=color,
            clip_on=False,
        )

    scgpt_df = dataset_df[dataset_df["method"] == "scgpt"]
    local_box_max: dict[tuple[str, str], float] = {}
    for feature in features:
        for status_value, status_label in [(1, "In feature"), (0, "Not in feature")]:
            vals = clean_values(scgpt_df.loc[scgpt_df[feature].astype(int) == status_value, metric])
            local_box_max[(feature, status_label)] = float(np.nanmax(vals)) if len(vals) else y_max

    stack_counts: dict[tuple[str, str], int] = {}
    max_annotation_y = y_max
    local_half_width = 0.15
    for _, row in stats_sub.iterrows():
        feature = str(row["feature"])
        status_label = str(row["feature_status"])
        xpos = feature_positions.get((feature, status_label))
        if xpos is None:
            continue
        key = (feature, status_label)
        stack_idx = stack_counts.get(key, 0)
        stack_counts[key] = stack_idx + 1
        y = local_box_max.get(key, y_max) + 0.06 * y_range + stack_idx * y_step
        color = REFERENCE_COLORS.get(str(row["reference_method"]), "#1B2530")
        x1 = xpos - local_half_width
        x2 = xpos + local_half_width
        ax.plot(
            [x1, x1, x2, x2],
            [y, y + bracket_h, y + bracket_h, y],
            color=color,
            lw=0.72,
            clip_on=False,
        )
        ax.text(
            xpos,
            y + bracket_h + 0.009 * y_range,
            f"{row['stars']}\np={format_p_value(float(row['p_value']))}",
            ha="center",
            va="bottom",
            fontsize=4.7,
            color=color,
            linespacing=0.86,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.12),
            clip_on=False,
        )
        max_annotation_y = max(max_annotation_y, y + bracket_h + 0.07 * y_range)

    xticks = list(ref_positions.values()) + [feature_centers[f] for f in features]
    xticklabels = [REFERENCE_LABELS[m] for m in ref_positions] + [wrapped_label(FEATURE_LABELS[f]) for f in features]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, fontsize=6.45)
    ax.set_xlim(0.35, feature_centers[features[-1]] + 0.62)
    ax.set_ylim(y_min - lower_pad, max(y_max + min_upper_pad, max_annotation_y))
    if ref_positions:
        ax.axvline(max(ref_positions.values()) + 0.72, color="#B8C0C8", lw=0.8)
    ax.axhline(0, color="0.75", lw=0.65, zorder=0)
    ax.grid(axis="y", color="#E6E9ED", lw=0.65)
    ax.set_ylabel(metric, fontsize=9)
    ax.set_title(f"{dataset_label}: {metric}", loc="left", fontsize=11, weight="bold", pad=16)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=7.5)
    return True


def make_pdf(df: pd.DataFrame, stats_df: pd.DataFrame, metrics: list[str], features: list[str], out_pdf: Path, max_points: int) -> None:
    rng = np.random.default_rng(9)
    dataset_order = (
        df[["dataset_label"]]
        .drop_duplicates()
        .sort_values("dataset_label")["dataset_label"]
        .tolist()
    )
    with PdfPages(out_pdf) as pdf:
        for dataset_label in dataset_order:
            dataset_df = df[df["dataset_label"] == dataset_label]
            for metric in metrics:
                if metric not in dataset_df.columns:
                    continue
                if dataset_df[metric].dropna().empty:
                    continue
                fig_w = max(18.0, 4.8 + 1.38 * len(features))
                fig, ax = plt.subplots(figsize=(fig_w, 6.8), dpi=300)
                ok = plot_dataset_metric(
                    ax=ax,
                    dataset_label=dataset_label,
                    dataset_df=dataset_df,
                    metric=metric,
                    features=features,
                    stats_df=stats_df,
                    rng=rng,
                    max_points=max_points,
                )
                if not ok:
                    plt.close(fig)
                    continue

                box_handles = [
                    Patch(facecolor=BOX_COLORS[m], edgecolor="#222831", label=REFERENCE_LABELS[m].replace("\n", " "))
                    for m in REFERENCE_METHODS
                    if m in set(dataset_df["method"])
                ]
                box_handles.extend(
                    [
                        Patch(facecolor=BOX_COLORS["In feature"], edgecolor="#222831", label="scGPT: in feature"),
                        Patch(facecolor=BOX_COLORS["Not in feature"], edgecolor="#222831", label="scGPT: not in feature"),
                    ]
                )
                bracket_handles = [
                    Line2D([0], [0], color=REFERENCE_COLORS[m], lw=1.1, label=f"Bracket vs {REFERENCE_LABELS[m].replace(chr(10), ' ')}")
                    for m in REFERENCE_METHODS
                    if m in set(dataset_df["method"])
                ]
                ax.legend(
                    handles=box_handles + bracket_handles,
                    loc="upper left",
                    bbox_to_anchor=(0.0, 1.0),
                    frameon=False,
                    fontsize=6.4,
                    ncol=3,
                    handlelength=1.4,
                    columnspacing=1.0,
                )
                fig.tight_layout(rect=[0.006, 0.08, 0.998, 0.95])
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    metrics = args.metrics or [m for m in METRICS if m in df.columns]
    features = [f for f in FEATURES if f in df.columns]
    if args.datasets:
        df = df[df["dataset_label"].isin(args.datasets) | df["dataset"].isin(args.datasets)]
    df = df[df["method"].isin(REFERENCE_METHODS)].copy()

    stats_df = compute_reference_feature_stats(df, metrics=metrics, features=features)
    stats_path = args.out_dir / "reference_vs_scgpt_feature_stats.csv"
    pdf_path = args.out_dir / "reference_vs_scgpt_feature_boxplots_by_dataset_metric.pdf"
    stats_df.to_csv(stats_path, index=False)
    make_pdf(df, stats_df, metrics=metrics, features=features, out_pdf=pdf_path, max_points=args.max_points)

    if args.preview:
        # A focused one-page preview for quick inspection.
        preview_df = df[df["dataset_label"] == sorted(df["dataset_label"].dropna().unique())[0]]
        preview_metric = metrics[0]
        fig, ax = plt.subplots(figsize=(18.0, 6.8), dpi=300)
        plot_dataset_metric(
            ax=ax,
            dataset_label=str(preview_df["dataset_label"].iloc[0]),
            dataset_df=preview_df,
            metric=preview_metric,
            features=features,
            stats_df=stats_df,
            rng=np.random.default_rng(11),
            max_points=args.max_points,
        )
        fig.tight_layout(rect=[0.006, 0.08, 0.998, 0.95])
        preview_path = args.out_dir / "preview_first_dataset_first_metric.png"
        fig.savefig(preview_path, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved stats: {stats_path}")
    print(f"Saved PDF: {pdf_path}")


if __name__ == "__main__":
    main()
