from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parent
C2S_RESULTS_CSV = Path(
    "/Users/adityasriram/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "Park, HJ's files - C2S_GenAISHAP/results/4_out/4_out/"
    "results_PearsonR_allAvailFeatures_62genes_pointEst_top200.csv"
)
OUT_DIR = ROOT / "figure5_c2s_connectivity_scatters_fig2_style"

METRIC = "r_all"


def set_style() -> None:
    sns.set(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "0.2",
            "axes.linewidth": 1.0,
        }
    )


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

    ax.scatter(
        x,
        y,
        alpha=0.58,
        s=34,
        color="steelblue",
        edgecolor="steelblue",
        linewidth=0.8,
    )

    lm = None
    if len(np.unique(x)) > 1:
        x_grid = np.linspace(x.min(), x.max(), 200)
        x_design = sm.add_constant(x)
        lm = sm.OLS(y, x_design).fit()

        x_pred = sm.add_constant(x_grid)
        pred = lm.get_prediction(x_pred)
        pred_mean = pred.predicted_mean
        ci_lower, ci_upper = pred.conf_int().T

        ax.plot(x_grid, pred_mean, linewidth=2.4, color="steelblue")
        ax.fill_between(x_grid, ci_lower, ci_upper, color="steelblue", alpha=0.18)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)

    return lm, len(x)


def add_lm_annotation(ax, lm) -> None:
    if lm is None:
        return

    annot_text = (
        f"Slope = {lm.params[1]:.4f}\n"
        f"$p$ = {lm.pvalues[1]:.2e}\n"
        f"$R^2$ = {lm.rsquared:.3f}"
    )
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


def render_panel(df: pd.DataFrame, x_col: str, title: str, xlabel: str, out_stem: str) -> dict:
    fig, ax = plt.subplots(figsize=(4.4, 4.2), dpi=300)
    sub = df[[x_col, METRIC]].dropna()
    lm, n = fit_and_plot_linear_regression(
        ax=ax,
        x=sub[x_col].to_numpy(),
        y=sub[METRIC].to_numpy(),
        title=title,
        xlabel=xlabel,
        ylabel="Pearson correlation",
    )
    add_lm_annotation(ax, lm)
    sns.despine(fig=fig)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{out_stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{out_stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "panel": title,
        "x_col": x_col,
        "n": n,
        "intercept": float(lm.params[0]),
        "slope": float(lm.params[1]),
        "slope_p_value": float(lm.pvalues[1]),
        "r_squared": float(lm.rsquared),
    }


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    set_style()

    df = pd.read_csv(C2S_RESULTS_CSV)
    for col in [METRIC, "string_degree", "tf_target_count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["log10_string_degree"] = np.log10(df["string_degree"].clip(lower=0) + 1)
    df["log10_tf_target_count"] = np.log10(df["tf_target_count"].clip(lower=0) + 1)

    panels = [
        (
            "log10_string_degree",
            "STRING connectivity",
            "log10(STRING connectivity + 1)",
            "fig5C_c2s_string_connectivity_scatter_LOG",
        ),
        (
            "log10_tf_target_count",
            "TF targets",
            "log10(TF target count + 1)",
            "fig5D_c2s_tf_target_scatter_LOG",
        ),
    ]

    stats_rows = []
    for x_col, title, xlabel, out_stem in panels:
        stats_rows.append(render_panel(df, x_col, title, xlabel, out_stem))

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.2), dpi=300, sharey=True)
    for i, (ax, (x_col, title, xlabel, _)) in enumerate(zip(axes, panels)):
        sub = df[[x_col, METRIC]].dropna()
        lm, _ = fit_and_plot_linear_regression(
            ax=ax,
            x=sub[x_col].to_numpy(),
            y=sub[METRIC].to_numpy(),
            title=title,
            xlabel=xlabel,
            ylabel="Pearson correlation" if i == 0 else "",
        )
        add_lm_annotation(ax, lm)

    sns.despine(fig=fig)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig5C_D_c2s_connectivity_scatter_strip_LOG.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig5C_D_c2s_connectivity_scatter_strip_LOG.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(stats_rows).to_csv(
        OUT_DIR / "fig5C_D_c2s_connectivity_scatter_stats.csv",
        index=False,
    )
    df.to_csv(OUT_DIR / "fig5C_D_c2s_connectivity_scatter_plot_table.csv", index=False)
    print(f"Saved outputs to: {OUT_DIR}")
    print(pd.DataFrame(stats_rows).to_string(index=False))


if __name__ == "__main__":
    main()
