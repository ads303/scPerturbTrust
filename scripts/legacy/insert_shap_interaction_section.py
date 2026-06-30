import copy
import json
from pathlib import Path


NOTEBOOK = Path("/Users/adityasriram/Documents/AIM3/editforgithub_scgpt_finetuning.ipynb")
OUTPUT = Path("editforgithub_scgpt_finetuning.with_shap_interactions.ipynb")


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


shap_md = md_cell(
    "### Figure 3: SHAP Interaction Plots\n"
    "This subsection trains the XGBoost model used for the SHAP interaction plots and saves the interaction dependence plots with `fig3_*` filenames."
)


shap_setup_code = code_cell(
    r'''# Figure 3 - SHAP interaction model setup
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import shap
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", "shap"])
    import shap

try:
    import xgboost as xgb
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", "xgboost"])
    import xgboost as xgb

FIG3_SHAP_FEATURES_CSV = globals().get("FIG2_FEATURES_CSV", "perturbations+features_scgpt.csv")
FIG3_SHAP_METRICS_CSV = globals().get("FIG2_METRICS_CSV", "perturbations+metrics_scgpt.csv")
FIG3_SHAP_INTERACTION_DIR = Path("./fig3_shap_interaction_plots")
FIG3_SHAP_INTERACTION_DIR.mkdir(exist_ok=True)

# Reuse the Fig. 2 merged table when it is already available; otherwise load
# the same source CSVs directly so this section can be rerun on its own.
if "df_merged" in globals():
    fig3_shap_df = df_merged.copy()
else:
    fig3_shap_features = pd.read_csv(FIG3_SHAP_FEATURES_CSV)
    fig3_shap_metrics = pd.read_csv(FIG3_SHAP_METRICS_CSV)

    join_key = None
    for k in ["perturbation", "query_token"]:
        if k in fig3_shap_features.columns and k in fig3_shap_metrics.columns:
            join_key = k
            break

    if join_key is None:
        raise KeyError("No common join key found. Need 'perturbation' or 'query_token' in both SHAP source tables.")

    fig3_shap_df = fig3_shap_features.merge(
        fig3_shap_metrics[[join_key, "pearson_corr"]].copy(),
        on=join_key,
        how="left",
        validate="m:1",
    )

exclude_cols = [
    "user_input",
    "model_name",
    "perturbation",
    "category",
    "n_genes",
    "query_token",
    "pearson_corr",
    "model_is_go_c",
    "string_neighborhood_degree_sum_thr_0.4",
    "string_neighborhood_degree_sum_thr_0.5",
    "string_neighborhood_degree_sum_thr_0.6",
    "string_neighborhood_degree_sum_thr_0.7",
    "string_neighborhood_degree_sum_thr_0.8",
    "tf_target_count_sum",
]

target_col = "pearson_corr"
start_col = "category_unseen_single"
end_col = "string_neighborhood_degree_sum_thr_0.9"

missing_required_cols = [
    c for c in [target_col, start_col, end_col] if c not in fig3_shap_df.columns
]
if missing_required_cols:
    raise KeyError(f"Missing required SHAP columns: {missing_required_cols}")

start_idx = fig3_shap_df.columns.get_loc(start_col)
end_idx = fig3_shap_df.columns.get_loc(end_col)

# Get all columns between start and end (inclusive)
candidate_cols = fig3_shap_df.columns[start_idx : end_idx + 1].tolist()
fig3_shap_feature_cols = [c for c in candidate_cols if c not in exclude_cols]

X_shap = fig3_shap_df[fig3_shap_feature_cols].copy()
y_shap = pd.to_numeric(fig3_shap_df[target_col], errors="coerce")

for c in X_shap.columns:
    X_shap[c] = pd.to_numeric(X_shap[c], errors="coerce")

X_shap = X_shap.fillna(0)

# keep only rows with non-missing target
keep = y_shap.notna()
X_shap = X_shap.loc[keep].reset_index(drop=True)
y_shap = y_shap.loc[keep].reset_index(drop=True)

print("X_shap shape:", X_shap.shape)
print("y_shap shape:", y_shap.shape)
print("SHAP features used:")
print(X_shap.columns.tolist())

fig3_shap_xgb_model = xgb.XGBRegressor(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.8,
    random_state=42,
    tree_method="hist",
)

fig3_shap_xgb_model.fit(X_shap, y_shap)

fig3_shap_explainer = shap.TreeExplainer(fig3_shap_xgb_model)

# This can take a little time depending on the number of features and rows.
fig3_shap_interaction_values = fig3_shap_explainer.shap_interaction_values(X_shap)
'''
)


shap_plot_code = code_cell(
    r'''# Figure 3 - SHAP interaction dependence plots
def save_shap_interaction_plot(interaction_pair, outfile_stem, *, symlog_x=False, left_xlim=None):
    print("Interaction:", " vs ".join(interaction_pair))
    shap.dependence_plot(
        interaction_pair,
        fig3_shap_interaction_values,
        X_shap,
        show=False,
    )
    plt.gca().set_ylabel("SHAP interaction value")
    if symlog_x:
        plt.gca().set_xscale("symlog")
    if left_xlim is not None:
        plt.gca().set_xlim(left=left_xlim)

    pdf_file = FIG3_SHAP_INTERACTION_DIR / f"{outfile_stem}.pdf"
    png_file = FIG3_SHAP_INTERACTION_DIR / f"{outfile_stem}.png"
    plt.savefig(pdf_file, bbox_inches="tight")
    plt.savefig(png_file, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()
    print("Saved:", pdf_file)
    print("Saved:", png_file)

save_shap_interaction_plot(
    ("tf_target_count_sum_collectri", "is_plasma_membrane_surface"),
    "fig3_shap_interaction_tf_target_vs_plasma_membrane",
    symlog_x=True,
    left_xlim=-0.5,
)

save_shap_interaction_plot(
    ("category_unseen_single", "is_plasma_membrane_surface"),
    "fig3_shap_interaction_unseen_single_vs_plasma_membrane",
)

print("Saved SHAP interaction plots to:", FIG3_SHAP_INTERACTION_DIR.resolve())
'''
)


nb = json.loads(NOTEBOOK.read_text())
cells = copy.deepcopy(nb["cells"])

# Remove a prior inserted SHAP interaction section if this script is rerun.
filtered = []
skip = False
for cell in cells:
    src = "".join(cell.get("source", []))
    if src.startswith("### Figure 3: SHAP Interaction Plots"):
        skip = True
        continue
    if skip and src.startswith("from sklearn.utils import resample"):
        skip = False
        filtered.append(cell)
        continue
    if not skip:
        filtered.append(cell)
cells = filtered

for cell in cells:
    src = "".join(cell.get("source", []))
    if src.startswith("## Figure 3: m3 Interaction Modeling and Fig. 3B"):
        src = (
            "## Figure 3: m3 Interaction Modeling, Fig. 3B, and SHAP Interactions\n"
            "Use the annotated feature matrix to generate the feature-correlation heatmap, expression baseline, "
            "m1-m2-m3 Lasso interaction analysis, Fig. 3B predicted-vs-observed plots, SHAP interaction plots, "
            "ROC/AUC summaries, and cross-seed feature-intersection table.\n\n"
            "Note: the companion SHAP notebook currently named `fig3_4_5_project1_aim3.ipynb` contains Fig. 3A "
            "beeswarm and Fig. 3C/3D waterfall plots."
        )
        cell["source"] = src.splitlines(keepends=True)

insert_idx = next(
    i for i, cell in enumerate(cells)
    if "# Figure 3B - m3 predicted vs observed" in "".join(cell.get("source", []))
)
cells[insert_idx + 1:insert_idx + 1] = [shap_md, shap_setup_code, shap_plot_code]

nb["cells"] = cells
OUTPUT.write_text(json.dumps(nb, indent=1))
print(OUTPUT)
print("cells", len(nb["cells"]))
