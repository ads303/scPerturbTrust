from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from sklearn.base import clone
from sklearn.linear_model import LassoCV
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


DATA_PATH = Path(
    "/Users/adityasriram/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "Park, HJ's files - C2S_GenAISHAP/results/4_out/4_out/"
    "results_PearsonR_allAvailFeatures_62genes_pointEst_top200.csv"
)
OUT_DIR = Path(
    "/Users/adityasriram/Documents/Codex/2026-05-08/"
    "files-mentioned-by-the-user-editforgithub/jurkat_c2s_figure_outputs"
)

TARGET_R = "r_all"
RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 1
N_BOOT = 500


def model_font_setup() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
        }
    )


def get_feature_matrix(results_df: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    feature_cols = [
        c for c in results_df.columns if c.startswith("is_") and c != "is_tf"
    ] + [
        "string_degree",
        "tf_target_count",
        "category_unseen_single",
    ]
    feature_cols = [c for c in feature_cols if results_df[c].std() > 0]
    df_numeric = results_df[feature_cols].copy()
    return df_numeric.values, df_numeric.columns.astype(str).tolist(), df_numeric


def make_lasso(random_state: int = RANDOM_STATE) -> Pipeline:
    inner_cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=random_state)
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LassoCV(
                    cv=inner_cv,
                    max_iter=50000,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def make_interaction_lasso(random_state: int = RANDOM_STATE) -> Pipeline:
    inner_cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=random_state)
    return Pipeline(
        [
            (
                "poly",
                PolynomialFeatures(
                    degree=2, interaction_only=True, include_bias=False
                ),
            ),
            ("scale", StandardScaler()),
            (
                "model",
                LassoCV(
                    cv=inner_cv,
                    max_iter=50000,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def run_models(results_df: pd.DataFrame) -> dict:
    r = np.clip(results_df[TARGET_R].values.astype(float), -0.999999, 0.999999)
    y = np.arctanh(r)
    y_binary = (results_df[TARGET_R] > 0).astype(int).values

    x_all, feature_names, df_numeric = get_feature_matrix(results_df)
    m1 = make_lasso()
    m1.fit(x_all, y)

    imp1 = pd.DataFrame(
        {
            "feature": feature_names,
            "coef": m1.named_steps["model"].coef_,
        }
    )
    imp1["importance"] = imp1["coef"].abs()
    imp1 = imp1.sort_values("importance", ascending=False)
    selected_features = imp1.loc[imp1["importance"] > 1e-6, "feature"].tolist()
    if not selected_features:
        selected_features = imp1.head(min(25, len(imp1)))["feature"].tolist()

    x_sel = df_numeric[selected_features].values
    m2 = make_lasso()
    m3 = make_interaction_lasso()

    outer_cv = RepeatedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
    )

    def cv_stats(estimator: Pipeline, x: np.ndarray) -> dict:
        auc_list: list[float] = []
        y_pred_all: list[float] = []
        y_binary_all: list[int] = []
        for train_idx, test_idx in outer_cv.split(x):
            est = clone(estimator)
            est.fit(x[train_idx], y[train_idx])
            y_pred = est.predict(x[test_idx])
            y_pred_all.extend(y_pred)
            y_binary_all.extend(y_binary[test_idx])
            if len(np.unique(y_binary[test_idx])) == 2:
                auc_list.append(roc_auc_score(y_binary[test_idx], y_pred))
        return {
            "auc_mean": float(np.mean(auc_list)),
            "auc_std": float(np.std(auc_list)),
            "y_pred_pooled": np.array(y_pred_all),
            "y_binary_pooled": np.array(y_binary_all),
            "auc_list": auc_list,
        }

    cv_results = {
        "m1": cv_stats(m1, x_all),
        "m2": cv_stats(m2, x_sel),
        "m3": cv_stats(m3, x_sel),
    }

    m3.fit(x_sel, y)
    expanded_names = m3.named_steps["poly"].get_feature_names_out(selected_features)
    imp3 = pd.DataFrame(
        {
            "feature": expanded_names,
            "coef": m3.named_steps["model"].coef_,
        }
    )
    imp3["importance"] = imp3["coef"].abs()
    imp3["is_interaction"] = imp3["feature"].astype(str).str.contains(" ")
    imp3 = imp3.sort_values("importance", ascending=False)

    return {
        "y": y,
        "x_all": x_all,
        "x_sel": x_sel,
        "selected_features": selected_features,
        "imp1": imp1,
        "imp3": imp3,
        "cv_results": cv_results,
    }


def bootstrap_m3_coefficients(
    x_sel: np.ndarray,
    y: np.ndarray,
    selected_features: list[str],
    keep_features: list[str],
) -> pd.DataFrame:
    rng = np.random.default_rng(20260531)
    n = len(y)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final_model = make_interaction_lasso()
        final_model.fit(x_sel, y)
    expanded = final_model.named_steps["poly"].get_feature_names_out(selected_features)
    coef = pd.Series(final_model.named_steps["model"].coef_, index=expanded)

    boot_rows = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        x_b = x_sel[idx]
        y_b = y[idx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_b = make_interaction_lasso()
            model_b.fit(x_b, y_b)
        boot_rows.append(model_b.named_steps["model"].coef_)

    boot = pd.DataFrame(boot_rows, columns=expanded)
    out = pd.DataFrame({"feature": keep_features})
    out["estimate"] = out["feature"].map(coef).astype(float)
    out["ci_low"] = [float(np.percentile(boot[f], 2.5)) for f in keep_features]
    out["ci_high"] = [float(np.percentile(boot[f], 97.5)) for f in keep_features]
    out["importance"] = out["estimate"].abs()
    out["is_interaction"] = out["feature"].str.contains(" ")
    return out.sort_values("importance", ascending=True).reset_index(drop=True)


def prettify_feature_name(name: str) -> str:
    label = name.replace(" ", " x ")
    replacements = {
        "is_": "",
        "nucleolus_nuclear_body": "Nucleolus / nuclear body",
        "cytosol_cytoplasm": "Cytosol / cytoplasm",
        "nucleus_chromatin": "Nucleus / chromatin",
        "mitochondrial": "Mitochondrial",
        "string_degree": "STRING degree",
        "cytoskeleton_centrosome": "Cytoskeleton / centrosome",
    }
    parts = []
    for part in label.split(" x "):
        p = part
        for old, new in replacements.items():
            p = p.replace(old, new)
        parts.append(p)
    return " x\n".join(parts) if len(parts) > 1 else parts[0]


def plot_roc(cv_results: dict, out_dir: Path) -> None:
    model_font_setup()
    colors = {"m1": "#2176AE", "m2": "#E87D2F", "m3": "#2CA02C"}
    labels = {
        "m1": "m1: all variables",
        "m2": "m2: selected variables",
        "m3": "m3: + interactions",
    }

    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    for key in ["m1", "m2", "m3"]:
        res = cv_results[key]
        fpr, tpr, _ = roc_curve(res["y_binary_pooled"], res["y_pred_pooled"])
        ax.plot(
            fpr,
            tpr,
            color=colors[key],
            lw=2.0,
            label=(
                f"{labels[key]} "
                f"(AUC = {res['auc_mean']:.3f} +/- {res['auc_std']:.3f})"
            ),
        )

    ax.plot([0, 1], [0, 1], "--", color="#9A9A9A", lw=1.2)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC comparison of models - r_all", pad=8)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(True, color="#D7D7D7", lw=0.6, alpha=0.7)
    ax.legend(loc="lower right", frameon=True, edgecolor="#CFCFCF")
    fig.tight_layout()
    fig.savefig(out_dir / "jurkat_c2s_r_all_ROC_models.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "jurkat_c2s_r_all_ROC_models.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_coefficients(coef_ci: pd.DataFrame, out_dir: Path) -> None:
    model_font_setup()
    main_color = "#B7D7F0"
    interaction_color = "#F2B7BB"
    edge = "#111111"

    df = coef_ci.copy()
    df["label"] = df["feature"].map(prettify_feature_name)
    y = np.arange(len(df))

    x_min = min(df["ci_low"].min(), df["estimate"].min(), 0.0)
    x_max = max(df["ci_high"].max(), df["estimate"].max(), 0.0)
    pad = 0.12 * (x_max - x_min if x_max > x_min else 1)
    x_left, x_right = x_min - pad, x_max + pad

    fig = plt.figure(figsize=(7.8, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[4.2, 1.55], wspace=0.04)
    ax = fig.add_subplot(gs[0, 0])
    ax_text = fig.add_subplot(gs[0, 1], sharey=ax)

    for i, row in df.iterrows():
        color = interaction_color if row["is_interaction"] else main_color
        x0 = min(0, row["estimate"])
        width = abs(row["estimate"])
        rect = Rectangle(
            (x0, i - 0.31),
            width,
            0.62,
            facecolor=color,
            edgecolor=edge,
            linewidth=0.9,
            zorder=2,
        )
        ax.add_patch(rect)
        ax.errorbar(
            row["estimate"],
            i,
            xerr=[
                [row["estimate"] - row["ci_low"]],
                [row["ci_high"] - row["estimate"]],
            ],
            fmt="o",
            color=edge,
            ecolor=edge,
            elinewidth=1.4,
            capsize=4,
            markersize=4.2,
            zorder=3,
        )

    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"].tolist())
    ax.set_xlabel("Coefficient estimate")
    ax.set_title("Coefficient estimates with 95% CIs", pad=10)
    ax.set_xlim(x_left, x_right)
    ax.grid(True, axis="x", color="#D7D7D7", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax_text.set_xlim(0, 1)
    ax_text.set_xticks([])
    ax_text.set_yticks(y)
    ax_text.tick_params(left=False, labelleft=False)
    for spine in ax_text.spines.values():
        spine.set_visible(False)
    ax_text.set_title("Estimate [95% CI]", fontsize=8, fontweight="bold", pad=10)

    def fmt(v: float) -> str:
        return f"{v:+.3f}"

    for i, row in df.iterrows():
        ax_text.text(
            0.02,
            i,
            f"{fmt(row['estimate'])} [{fmt(row['ci_low'])}, {fmt(row['ci_high'])}]",
            va="center",
            ha="left",
            fontsize=8,
        )

    ax.legend(
        handles=[
            Patch(facecolor=main_color, edgecolor=edge, label="Main effect"),
            Patch(facecolor=interaction_color, edgecolor=edge, label="Interaction"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.54, -0.20),
        ncol=2,
        frameon=False,
    )

    fig.subplots_adjust(left=0.30, right=0.98, bottom=0.18, top=0.88)
    fig.savefig(
        out_dir / "jurkat_c2s_r_all_m3_coefficient_CIs.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        out_dir / "jurkat_c2s_r_all_m3_coefficient_CIs.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df = pd.read_csv(DATA_PATH)
    out = run_models(results_df)

    keep = (
        out["imp3"]
        .loc[out["imp3"]["importance"] > 1e-6, "feature"]
        .tolist()
    )
    coef_ci = bootstrap_m3_coefficients(
        out["x_sel"], out["y"], out["selected_features"], keep
    )

    auc_summary = pd.DataFrame(
        [
            {
                "model": key,
                "auc_mean": out["cv_results"][key]["auc_mean"],
                "auc_std": out["cv_results"][key]["auc_std"],
                "auc_per_fold": ";".join(
                    f"{v:.6f}" for v in out["cv_results"][key]["auc_list"]
                ),
            }
            for key in ["m1", "m2", "m3"]
        ]
    )
    selected = pd.DataFrame({"selected_feature": out["selected_features"]})

    auc_summary.to_csv(OUT_DIR / "jurkat_c2s_r_all_auc_summary.csv", index=False)
    selected.to_csv(OUT_DIR / "jurkat_c2s_r_all_selected_features.csv", index=False)
    coef_ci.to_csv(OUT_DIR / "jurkat_c2s_r_all_m3_coefficient_CIs.csv", index=False)

    plot_roc(out["cv_results"], OUT_DIR)
    plot_coefficients(coef_ci, OUT_DIR)
    print(f"Saved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
