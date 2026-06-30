from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parent
PERFORMANCE_FEATURES_PATH = Path(
    "/Users/adityasriram/Documents/AIM3/df_scgpt_with_string_thresholds_and_genaishap_features_FULL.csv"
)
EXPRESSION_PATH = Path(
    "/Users/adityasriram/Documents/AIM3/FIG1-2-3-AIM3-paper1/"
    "per_perturbation_mean_expression_counts.csv"
)
OUT_DIR = ROOT / "fig2_scgpt_scatter_strip_network_expression"

METRIC = "pearson_corr"
STRING_COL = "string_neighborhood_degree_sum_thr_0.9"
TF_COL = "tf_target_count_sum_collectri"


def fit_and_plot_linear_regression(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    title: str,
    xlabel: str,
    ylabel: str = "",
):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    ax.scatter(x, y, alpha=0.58, s=22, color="steelblue")

    x_grid = np.linspace(x.min(), x.max(), 200)

    # OLS needs at least two distinct x values; all three requested predictors satisfy this,
    # but this keeps the helper robust if the input table changes.
    if len(np.unique(x)) > 1:
        x_design = sm.add_constant(x)
        lm = sm.OLS(y, x_design).fit()

        x_pred = sm.add_constant(x_grid)
        pred = lm.get_prediction(x_pred)
        pred_mean = pred.predicted_mean
        ci_lower, ci_upper = pred.conf_int().T

        ax.plot(x_grid, pred_mean, linewidth=1.8, color="steelblue")
        ax.fill_between(x_grid, ci_lower, ci_upper, color="steelblue", alpha=0.18)
    else:
        lm = None

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)

    return lm, len(x)


def add_lm_annotation(ax, lm, n: int) -> None:
    if lm is None:
        annot_text = ""
    else:
        slope = lm.params[1]
        slope_p = lm.pvalues[1]
        r2 = lm.rsquared
        annot_text = (
            f"Slope = {slope:.3f}\n"
            f"$p$ = {slope_p:.2e}\n"
            f"$R^2$ = {r2:.3f}"
        )

    if not annot_text:
        return

    ax.text(
        0.98,
        0.98,
        annot_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="0.5",
            alpha=0.9,
        ),
    )


def build_plot_table() -> pd.DataFrame:
    perf_df = pd.read_csv(PERFORMANCE_FEATURES_PATH)
    perf_df = perf_df[perf_df["model_name"].astype(str) == "scgpt"].copy()

    for col in [METRIC, STRING_COL, TF_COL]:
        perf_df[col] = pd.to_numeric(perf_df[col], errors="coerce")

    expr_df = pd.read_csv(EXPRESSION_PATH)
    first_col = expr_df.columns[0]
    expr_df = expr_df.rename(columns={first_col: "perturbation"})

    gene_cols = [c for c in expr_df.columns if c != "perturbation"]
    expr_df[gene_cols] = expr_df[gene_cols].apply(pd.to_numeric, errors="coerce")
    expr_df["sum_expression"] = expr_df[gene_cols].sum(axis=1)
    expr_df["log10_sum_expression"] = np.where(
        expr_df["sum_expression"] > 0,
        np.log10(expr_df["sum_expression"]),
        np.nan,
    )

    plot_df = perf_df.merge(
        expr_df[["perturbation", "sum_expression", "log10_sum_expression"]],
        on="perturbation",
        how="inner",
    )

    plot_df["log10_string_connectivity"] = np.log10(plot_df[STRING_COL].fillna(0) + 1)
    plot_df["log10_tf_targets"] = np.log10(plot_df[TF_COL].fillna(0) + 1)

    return plot_df


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    plot_df = build_plot_table()

    sns.set(style="whitegrid", context="paper", font_scale=1.15)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=300, sharey=True)

    panels = [
        (
            "log10_string_connectivity",
            "STRING connectivity",
            "log10(STRING connectivity + 1)",
        ),
        (
            "log10_tf_targets",
            "TF targets",
            "log10(TF targets + 1)",
        ),
        (
            "log10_sum_expression",
            "Total expression",
            "log10(total expression\nper perturbation)",
        ),
    ]

    stats_rows = []
    for i, (ax, (x_col, title, xlabel)) in enumerate(zip(axes, panels)):
        sub = plot_df[[x_col, METRIC]].dropna()
        lm, n = fit_and_plot_linear_regression(
            ax=ax,
            x=sub[x_col].to_numpy(),
            y=sub[METRIC].to_numpy(),
            title=title,
            xlabel=xlabel,
            ylabel="Pearson correlation" if i == 0 else "",
        )
        add_lm_annotation(ax, lm, n)

        if lm is None:
            stats_rows.append(
                {
                    "panel": title,
                    "x_col": x_col,
                    "n": n,
                    "intercept": np.nan,
                    "slope": np.nan,
                    "slope_p_value": np.nan,
                    "r_squared": np.nan,
                }
            )
        else:
            stats_rows.append(
                {
                    "panel": title,
                    "x_col": x_col,
                    "n": n,
                    "intercept": float(lm.params[0]),
                    "slope": float(lm.params[1]),
                    "slope_p_value": float(lm.pvalues[1]),
                    "r_squared": float(lm.rsquared),
                }
            )

    sns.despine(fig=fig)
    fig.tight_layout(w_pad=2.0)

    fig.savefig(OUT_DIR / "fig2_scgpt_scatter_strip_network_expression.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_scgpt_scatter_strip_network_expression.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    plot_df.to_csv(OUT_DIR / "fig2_scgpt_scatter_strip_plot_table.csv", index=False)
    pd.DataFrame(stats_rows).to_csv(OUT_DIR / "fig2_scgpt_scatter_strip_regression_stats.csv", index=False)

    print(f"Saved outputs to: {OUT_DIR}")
    print(f"Rows after expression merge: {len(plot_df)}")


if __name__ == "__main__":
    main()
