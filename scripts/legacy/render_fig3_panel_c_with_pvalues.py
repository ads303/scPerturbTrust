from __future__ import annotations

import base64
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.base import clone
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import matplotlib.pyplot as plt


ROOT = Path("/Users/adityasriram/Documents/AIM3")
SEED_DIR = ROOT / "FIG2_validations" / "fig2_validation_seed1"
EXPR_PATH = ROOT / "FIG1-2-3-AIM3-paper1" / "per_perturbation_mean_expression_counts.csv"
ORIGINAL_FIG3 = Path(
    "/Users/adityasriram/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "Park, HJ's files - C2S_GenAISHAP/figs/Fig3.svg"
)

OUT_DIR = Path(os.environ.get("FIG3_PANELC_OUT_DIR", "fig3_panel_c_pvalues"))
OUT_DIR.mkdir(exist_ok=True)


FEATURE_COLS = [
    "category_unseen_single",
    "category_combo_seen0",
    "category_combo_seen1",
    "category_combo_seen2",
    "cc_rich",
    "cc_compartment_diverse",
    "is_mitochondrial",
    "is_nucleus_chromatin",
    "is_nucleolus_nuclear_body",
    "is_rnp_translation_complex",
    "is_cytosol_cytoplasm",
    "is_cytoskeleton_centrosome",
    "is_plasma_membrane_surface",
    "is_endomembrane_vesicle",
    "is_extracellular_matrix",
    "is_other_component_or_complex",
    "tf_target_count_sum_collectri",
    "string_neighborhood_degree_sum",
]


LABEL_MAP = {
    "m_expr_baseline": "Baseline: Expression",
    "m1_all_variables": "m1: all variables",
    "m2_selected_variables": "m2: selected variables",
    "m3_selected_plus_interactions": "m3: + interactions",
}

ORDER = [
    "m_expr_baseline",
    "m1_all_variables",
    "m2_selected_variables",
    "m3_selected_plus_interactions",
]


def format_p(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "p=NA"
    if p_value < 0.001:
        return "p<0.001"
    if p_value < 0.01:
        return f"p={p_value:.3f}"
    return f"p={p_value:.2f}"


def cv_fold_scores(model, x_matrix: np.ndarray, target: np.ndarray, cv: KFold) -> pd.DataFrame:
    rows = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(x_matrix, target), start=1):
        estimator = clone(model)
        estimator.fit(x_matrix[train_idx], target[train_idx])
        pred = estimator.predict(x_matrix[test_idx])
        rows.append(
            {
                "fold": fold,
                "r2": r2_score(target[test_idx], pred),
                "rmse": float(np.sqrt(mean_squared_error(target[test_idx], pred))),
            }
        )
    return pd.DataFrame(rows)


def add_baseline_brackets(ax, means, errs, pvalues, metric: str) -> None:
    ymax = float(np.nanmax(means + errs))
    ymin = float(np.nanmin(means - errs))
    span = max(ymax - ymin, 1e-6)
    step = 0.105 * span
    base_y = ymax + 0.12 * span
    tick = 0.035 * span

    for i, model_name in enumerate(ORDER[1:], start=1):
        y = base_y + (i - 1) * step
        ax.plot([0, 0, i, i], [y, y + tick, y + tick, y], color="0.2", lw=0.85, clip_on=False)
        ax.text(
            i / 2,
            y + tick + 0.012 * span,
            format_p(pvalues[(model_name, metric)]),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="0.18",
        )

    ax.set_ylim(ymin - 0.18 * span, base_y + len(ORDER[1:]) * step + 0.12 * span)


def make_panel_c(summary_df: pd.DataFrame, pvalue_df: pd.DataFrame) -> plt.Figure:
    plot_df = summary_df.set_index("model").loc[ORDER].reset_index()
    x = np.arange(len(plot_df))
    labels = [LABEL_MAP[m] for m in plot_df["model"]]

    pvalues = {
        (row["comparison_model"], row["metric"]): row["paired_t_p"]
        for _, row in pvalue_df[pvalue_df["reference_model"].eq("m_expr_baseline")].iterrows()
    }

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.35), dpi=300)

    r2_means = plot_df["cv_R2_mean"].to_numpy(float)
    r2_errs = plot_df["cv_R2_std"].to_numpy(float)
    rmse_means = plot_df["cv_RMSE_mean"].to_numpy(float)
    rmse_errs = plot_df["cv_RMSE_std"].to_numpy(float)

    axes[0].errorbar(
        x,
        r2_means,
        yerr=r2_errs,
        fmt="o",
        capsize=4,
        linewidth=1.5,
        markersize=6,
        color="#1f77b4",
        ecolor="#1f77b4",
    )
    axes[0].axhline(0, color="0.75", linestyle="--", linewidth=1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha="right")
    axes[0].set_ylabel("Cross-validated R²")
    axes[0].set_title("Model Comparison (R²)")
    axes[0].grid(axis="y", alpha=0.25)
    add_baseline_brackets(axes[0], r2_means, r2_errs, pvalues, "r2")

    axes[1].errorbar(
        x,
        rmse_means,
        yerr=rmse_errs,
        fmt="o",
        capsize=4,
        linewidth=1.5,
        markersize=6,
        color="#1f77b4",
        ecolor="#1f77b4",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=25, ha="right")
    axes[1].set_ylabel("Cross-validated RMSE")
    axes[1].set_title("Model Comparison (RMSE)")
    axes[1].grid(axis="y", alpha=0.25)
    add_baseline_brackets(axes[1], rmse_means, rmse_errs, pvalues, "rmse")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", pad=2)

    fig.text(
        0.5,
        0.02,
        "P values compare each model with the expression baseline across matched cross-validation folds.",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="0.35",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 1), w_pad=2.4)
    return fig


def write_svg_overlay(panel_png: Path) -> Path:
    if not ORIGINAL_FIG3.exists():
        raise FileNotFoundError(
            f"Composite source SVG not found: {ORIGINAL_FIG3}. "
            "Standalone panel outputs were still written."
        )
    svg_text = ORIGINAL_FIG3.read_text()
    encoded = base64.b64encode(panel_png.read_bytes()).decode("ascii")
    overlay = f"""
  <g id="panel-c-pvalue-overlay">
    <rect x="0" y="392" width="574" height="268" fill="#ffffff"/>
    <text x="10" y="420" font-family="DejaVu Sans" font-size="28" font-weight="700" fill="#000000">C</text>
    <image x="40" y="408" width="520" height="232" preserveAspectRatio="xMidYMid meet" href="data:image/png;base64,{encoded}"/>
  </g>
"""
    out_svg = OUT_DIR / "Fig3_with_panelC_pvalues.svg"
    out_svg.write_text(svg_text.replace("</svg>", overlay + "\n</svg>"))
    return out_svg


def main() -> None:
    df = pd.read_csv(SEED_DIR / "df_analysis_network_scores_seed1.csv")
    df = df.rename(columns={"tf_target_count_sum": "tf_target_count_sum_collectri"})

    x_all = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
    target = np.arctanh(np.clip(pd.to_numeric(df["pearson_corr"]).to_numpy(), -0.999999, 0.999999))
    n_splits = int(os.environ.get("FIG3_PANELC_N_SPLITS", "5"))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    expression = pd.read_csv(EXPR_PATH)
    expression = expression.rename(columns={expression.columns[0]: "perturbation"})
    gene_cols = [c for c in expression.columns if c != "perturbation"]
    expression["sum_expression"] = expression[gene_cols].sum(axis=1)
    expression_aligned = df[["perturbation"]].merge(
        expression[["perturbation", "sum_expression"]],
        on="perturbation",
        how="left",
        validate="many_to_one",
    )
    if expression_aligned["sum_expression"].isna().any():
        missing = expression_aligned.loc[expression_aligned["sum_expression"].isna(), "perturbation"].tolist()
        raise ValueError(f"Missing expression baseline values for perturbations: {missing[:10]}")
    x_expression = expression_aligned[["sum_expression"]].to_numpy()

    selected_features = pd.read_csv(SEED_DIR / "selected_features.csv")["selected_feature"].tolist()
    x_selected = df[selected_features].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()

    baseline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lasso", LassoCV(cv=cv, max_iter=50000, random_state=42)),
        ]
    )
    m1 = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lasso", LassoCV(cv=cv, max_iter=50000, random_state=42)),
        ]
    )
    m2 = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lasso", LassoCV(cv=cv, max_iter=50000, random_state=42)),
        ]
    )
    m3 = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
            ("scaler", StandardScaler()),
            ("lasso", LassoCV(cv=cv, max_iter=50000, random_state=42)),
        ]
    )

    model_specs = {
        "m_expr_baseline": (baseline, x_expression, 1),
        "m1_all_variables": (m1, x_all, len(FEATURE_COLS)),
        "m2_selected_variables": (m2, x_selected, len(selected_features)),
        "m3_selected_plus_interactions": (m3, x_selected, x_selected.shape[1] + x_selected.shape[1] * (x_selected.shape[1] - 1) // 2),
    }

    fold_frames = []
    for model_name, (model, x_matrix, n_features) in model_specs.items():
        scores = cv_fold_scores(model, x_matrix, target, cv)
        scores["model"] = model_name
        scores["n_features"] = n_features
        fold_frames.append(scores)

    fold_df = pd.concat(fold_frames, ignore_index=True)
    fold_df.to_csv(OUT_DIR / "Fig3_panelC_fold_metrics_seed1.csv", index=False)

    summary_rows = []
    for model_name, group in fold_df.groupby("model", sort=False):
        summary_rows.append(
            {
                "model": model_name,
                "label": LABEL_MAP[model_name],
                "n_features": int(group["n_features"].iloc[0]),
                "cv_R2_mean": group["r2"].mean(),
                "cv_R2_std": group["r2"].std(ddof=0),
                "cv_RMSE_mean": group["rmse"].mean(),
                "cv_RMSE_std": group["rmse"].std(ddof=0),
            }
        )
    summary_df = pd.DataFrame(summary_rows).set_index("model").loc[ORDER].reset_index()
    summary_df.to_csv(OUT_DIR / "Fig3_panelC_summary_seed1.csv", index=False)

    pvalue_rows = []
    reference = fold_df[fold_df["model"].eq("m_expr_baseline")].sort_values("fold")
    for model_name in ORDER[1:]:
        comparison = fold_df[fold_df["model"].eq(model_name)].sort_values("fold")
        for metric in ["r2", "rmse"]:
            paired_t = ttest_rel(comparison[metric].to_numpy(), reference[metric].to_numpy())
            signed_rank = wilcoxon(comparison[metric].to_numpy(), reference[metric].to_numpy())
            pvalue_rows.append(
                {
                    "reference_model": "m_expr_baseline",
                    "comparison_model": model_name,
                    "metric": metric,
                    "paired_t_statistic": paired_t.statistic,
                    "paired_t_p": paired_t.pvalue,
                    "wilcoxon_statistic": signed_rank.statistic,
                    "wilcoxon_p": signed_rank.pvalue,
                    "mean_difference_vs_baseline": comparison[metric].mean() - reference[metric].mean(),
                }
            )
    pvalue_df = pd.DataFrame(pvalue_rows)
    pvalue_df.to_csv(OUT_DIR / "Fig3_panelC_pvalues_vs_expression_baseline_seed1.csv", index=False)

    fig = make_panel_c(summary_df, pvalue_df)
    panel_svg = OUT_DIR / "Fig3_panelC_model_performance_with_pvalues.svg"
    panel_pdf = OUT_DIR / "Fig3_panelC_model_performance_with_pvalues.pdf"
    panel_png = OUT_DIR / "Fig3_panelC_model_performance_with_pvalues.png"
    fig.savefig(panel_svg)
    fig.savefig(panel_pdf)
    fig.savefig(panel_png, dpi=600)
    plt.close(fig)

    print("Wrote:")
    for path in [
        panel_svg,
        panel_pdf,
        panel_png,
        OUT_DIR / "Fig3_panelC_pvalues_vs_expression_baseline_seed1.csv",
    ]:
        print(path.resolve())
    if ORIGINAL_FIG3.exists():
        composite_svg = write_svg_overlay(panel_png)
        print(composite_svg.resolve())


if __name__ == "__main__":
    main()
