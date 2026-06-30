import copy
import json
from pathlib import Path


NOTEBOOK = Path("/Users/adityasriram/Documents/AIM3/editforgithub_scgpt_finetuning.ipynb")
OUTPUT = Path("editforgithub_scgpt_finetuning.with_fig3b.ipynb")


def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code_cell(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


fig3b_md = md_cell(
    "### Figure 3B: m3 Predicted vs Observed\n"
    "This cell generates the Fig. 3B predicted-vs-observed plots for the m3 interaction model, colored by TF target count and STRING connectivity. "
    "The companion SHAP notebook generates Fig. 3A beeswarm and Fig. 3C/3D waterfall plots."
)

fig3b_code = code_cell(
    r'''# Figure 3B - m3 predicted vs observed, colored by connectivity features
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error

# --------------------------------------------------
# Inputs
# --------------------------------------------------
# y = Fisher-z transformed target already defined
# X_sel = selected feature matrix already defined
# m3 = interaction model already defined
# df_merged contains the coloring variables from the Fig. 2 feature table

tf_col = "tf_target_count_sum_collectri"
string_col = "string_neighborhood_degree_sum_thr_0.9"

required_fig3b_vars = ["m3", "X_sel", "y", "cv", "df_analysis", "df_merged"]
missing_fig3b_vars = [name for name in required_fig3b_vars if name not in globals()]
if missing_fig3b_vars:
    raise NameError(f"Run the preceding notebook cells first. Missing: {missing_fig3b_vars}")

# --------------------------------------------------
# Out-of-fold predictions for m3
# --------------------------------------------------
pred_m3 = cross_val_predict(
    m3,
    X_sel,
    y,
    cv=cv,
    method="predict"
)

# pooled metrics for annotation
r2_m3 = r2_score(y, pred_m3)
rmse_m3 = np.sqrt(mean_squared_error(y, pred_m3))

# --------------------------------------------------
# Pull coloring variables and align to model rows
# --------------------------------------------------
color_source = df_merged.copy().reset_index(drop=True)
if "model_name" in color_source.columns:
    color_source = color_source[
        color_source["model_name"].astype(str).isin(["scgpt", "scGPT", "scGPT_finetuned"])
    ].copy()

required_color_cols = ["perturbation", tf_col, string_col]
missing_color_cols = [c for c in required_color_cols if c not in color_source.columns]
if missing_color_cols:
    raise KeyError(f"df_merged is missing required Fig. 3B columns: {missing_color_cols}")

if "perturbation" not in df_analysis.columns:
    raise KeyError("df_analysis must contain 'perturbation' so Fig. 3B colors can align to X_sel/y.")

plot_df = (
    df_analysis[["perturbation"]]
    .reset_index(drop=True)
    .merge(
        color_source[required_color_cols].drop_duplicates(subset=["perturbation"]),
        on="perturbation",
        how="left",
        validate="m:1",
    )
)

if len(plot_df) != len(y):
    raise ValueError(
        f"Fig. 3B row mismatch: plot_df has {len(plot_df)} rows but y has {len(y)} rows."
    )

plot_df["y_actual"] = y
plot_df["y_pred_m3"] = pred_m3

plot_df[tf_col] = pd.to_numeric(plot_df[tf_col], errors="coerce").fillna(0)
plot_df[string_col] = pd.to_numeric(plot_df[string_col], errors="coerce").fillna(0)

# log-scaled coloring variables for readability
plot_df["log_tf_connectivity"] = np.log10(plot_df[tf_col] + 1)
plot_df["log_string_connectivity"] = np.log10(plot_df[string_col] + 1)

# --------------------------------------------------
# Helper to make the plot
# --------------------------------------------------
def plot_predicted_vs_actual_colored(df, color_col, color_label, outfile):
    fig, ax = plt.subplots(figsize=(6, 6.2), dpi=300)

    sc = ax.scatter(
        df["y_pred_m3"],
        df["y_actual"],
        c=df[color_col],
        cmap="coolwarm",
        s=28,
        alpha=0.75
    )

    # identity line
    xy_min = min(df["y_pred_m3"].min(), df["y_actual"].min())
    xy_max = max(df["y_pred_m3"].max(), df["y_actual"].max())
    ax.plot([xy_min, xy_max], [xy_min, xy_max], color="black", linewidth=1.2, alpha=0.8)

    # Add padding
    pad = 0.03 * (xy_max - xy_min)

    ax.set_xlim(xy_min - pad, xy_max + pad)
    ax.set_ylim(xy_min - pad, xy_max + pad)

    ax.set_xlabel("Predicted z(R)")
    ax.set_ylabel("Observed z(R)")
    ax.set_title("m3 pred. vs obs.")

    # annotation box
    annot_text = (
        f"$R^2$ = {r2_m3:.3f}\n"
        f"RMSE = {rmse_m3:.3f}"
    )
    ax.text(
        0.03, 0.97,
        annot_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="white",
            edgecolor="gray",
            alpha=0.9
        )
    )

    # colorbar
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label(color_label)

    # clean style
    ax.grid(alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_aspect("equal", adjustable="box")

    plt.tight_layout()
    plt.savefig(outfile, bbox_inches="tight")
    plt.show()

    print(f"Saved: {outfile}")

# --------------------------------------------------
# Plot 1: colored by TF connectivity
# --------------------------------------------------
plot_predicted_vs_actual_colored(
    plot_df,
    color_col="log_tf_connectivity",
    color_label="log10(TF target count + 1)",
    outfile=f"fig3b_m3_predicted_vs_actual_colored_by_tf_seed{seed}.pdf"
)

# --------------------------------------------------
# Plot 2: colored by STRING connectivity
# --------------------------------------------------
plot_predicted_vs_actual_colored(
    plot_df,
    color_col="log_string_connectivity",
    color_label="log10(STRING connectivity + 1)",
    outfile=f"fig3b_m3_predicted_vs_actual_colored_by_string_seed{seed}.pdf"
)
'''
)


nb = json.loads(NOTEBOOK.read_text())
cells = copy.deepcopy(nb["cells"])

# Drop a prior inserted Fig. 3B block if the script is re-run.
filtered = []
skip = False
for cell in cells:
    src = "".join(cell.get("source", []))
    if src.startswith("### Figure 3B: m3 Predicted vs Observed"):
        skip = True
        continue
    if skip and (
        src.startswith("# Figure 3B - m3 predicted vs observed")
        or src.startswith("from sklearn.utils import resample")
    ):
        if src.startswith("from sklearn.utils import resample"):
            skip = False
            filtered.append(cell)
        continue
    if not skip:
        filtered.append(cell)
cells = filtered

for cell in cells:
    src = "".join(cell.get("source", []))
    if src.startswith("## Figure 3: Correlation Heatmap and Interaction Modeling"):
        src = (
            "## Figure 3: m3 Interaction Modeling and Fig. 3B\n"
            "Use the annotated feature matrix to generate the feature-correlation heatmap, expression baseline, "
            "m1-m2-m3 Lasso interaction analysis, Fig. 3B predicted-vs-observed plots, ROC/AUC summaries, "
            "and cross-seed feature-intersection table.\n\n"
            "Note: the companion SHAP notebook currently named `fig3_4_5_project1_aim3.ipynb` contains Fig. 3A "
            "beeswarm and Fig. 3C/3D waterfall plots."
        )
        cell["source"] = src.splitlines(keepends=True)

insert_idx = next(
    i for i, cell in enumerate(cells)
    if "Top interactions (m3):" in "".join(cell.get("source", []))
)
cells[insert_idx + 1:insert_idx + 1] = [fig3b_md, fig3b_code]

nb["cells"] = cells
OUTPUT.write_text(json.dumps(nb, indent=1))
print(OUTPUT)
print("cells", len(nb["cells"]))
