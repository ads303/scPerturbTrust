from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


SEED_DIR = Path("/Users/adityasriram/Documents/AIM3/FIG2_validations/fig2_validation_seed1")
OUT_DIR = Path("/Users/adityasriram/Downloads")
CV_RANDOM_STATE = 20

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


def main() -> None:
    df = pd.read_csv(SEED_DIR / "df_analysis_network_scores_seed1.csv")
    df = df.rename(columns={"tf_target_count_sum": "tf_target_count_sum_collectri"})

    selected_features = pd.read_csv(SEED_DIR / "selected_features.csv")["selected_feature"].tolist()
    x_selected = df[selected_features].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
    y_actual = np.arctanh(np.clip(pd.to_numeric(df["pearson_corr"]).to_numpy(), -0.999999, 0.999999))

    cv = KFold(n_splits=5, shuffle=True, random_state=CV_RANDOM_STATE)
    m3 = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
            ("scaler", StandardScaler()),
            ("lasso", LassoCV(cv=cv, max_iter=50000, random_state=42)),
        ]
    )

    y_pred = cross_val_predict(m3, x_selected, y_actual, cv=cv, method="predict")
    r2_m3 = r2_score(y_actual, y_pred)
    rmse_m3 = np.sqrt(mean_squared_error(y_actual, y_pred))

    color_values = np.log10(pd.to_numeric(df["tf_target_count_sum_collectri"], errors="coerce").fillna(0) + 1)

    plot_df = pd.DataFrame(
        {
            "y_pred_m3": y_pred,
            "y_actual": y_actual,
            "log_tf_connectivity": color_values,
        }
    )
    plot_df.to_csv(OUT_DIR / "fig4b_m3_pred_vs_obs_tf_x_symlog_plot_data.csv", index=False)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(6, 6.2), dpi=300)

    sc = ax.scatter(
        plot_df["y_pred_m3"],
        plot_df["y_actual"],
        c=plot_df["log_tf_connectivity"],
        cmap="coolwarm",
        s=28,
        alpha=0.75,
    )

    xy_min = min(plot_df["y_pred_m3"].min(), plot_df["y_actual"].min())
    xy_max = max(plot_df["y_pred_m3"].max(), plot_df["y_actual"].max())
    pad = 0.03 * (xy_max - xy_min)
    line_x = np.linspace(xy_min - pad, xy_max + pad, 500)
    ax.plot(line_x, line_x, color="black", linewidth=1.2, alpha=0.8)

    ax.set_xscale("symlog", linthresh=0.1, linscale=0.8, base=10)
    ax.set_xlim(xy_min - pad, xy_max + pad)
    ax.set_ylim(xy_min - pad, xy_max + pad)
    ax.set_xticks([-0.1, 0.0, 0.1, 1.0])
    ax.set_xticklabels(["-0.1", "0", "0.1", "1"])

    ax.set_xlabel("Predicted z(R), symlog x-axis")
    ax.set_ylabel("Observed z(R)")
    ax.set_title("m3 pred. vs obs.")

    annot_text = f"$R^2$ = {r2_m3:.3f}\nRMSE = {rmse_m3:.3f}"
    ax.text(
        0.03,
        0.97,
        annot_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.9),
    )

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("log10(TF target count + 1)")

    ax.grid(alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    for suffix in ["pdf", "png", "svg"]:
        fig.savefig(OUT_DIR / f"fig4b_m3_pred_vs_obs_tf_x_symlog.{suffix}", bbox_inches="tight")
    plt.close(fig)

    print("Saved:")
    for suffix in ["pdf", "png", "svg"]:
        print(OUT_DIR / f"fig4b_m3_pred_vs_obs_tf_x_symlog.{suffix}")
    print(OUT_DIR / "fig4b_m3_pred_vs_obs_tf_x_symlog_plot_data.csv")


if __name__ == "__main__":
    main()
