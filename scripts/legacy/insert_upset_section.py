import copy
import json
from pathlib import Path


NOTEBOOK = Path("/Users/adityasriram/Documents/AIM3/editforgithub_scgpt_finetuning.ipynb")
OUTPUT = Path("editforgithub_scgpt_finetuning.with_upset.ipynb")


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


upset_intro = md_cell(
    "### Figure 2: UpSet and Feature-Distribution Plots\n"
    "This subsection builds the perturbation-level and gene-level boolean feature matrices used for the Fig. 2 UpSet plots and distribution checks. "
    "Outputs are written under `fig2_upset_distribution/` with `fig2_*` filenames."
)

upset_features_code = code_cell(
    r'''# Figure 2 - UpSet/distribution feature matrix
import pandas as pd
import numpy as np
import re
from pathlib import Path

FIG2_GO_C_CSV = "gene_ontology_C.csv"
FIG2_UPSET_MODELS_KEEP = ["scgpt", "scgenept_go_c_gpt_concat"]

# Reuse GO_C_annotations_df from the feature-annotation section when available.
if "GO_C_annotations_df" not in globals():
    gene_annotations_dir = Path("scGenePT/models/gene_embeddings/gene_annotations/")
    go_c_path = gene_annotations_dir / FIG2_GO_C_CSV
    if not go_c_path.exists():
        go_c_path = Path(FIG2_GO_C_CSV)
    GO_C_annotations_df = pd.read_csv(go_c_path)

print("GO-C annotation rows:", GO_C_annotations_df.shape[0])

df_eval_for_upset = df_eval.copy()
df_eval_for_upset["model_name"] = df_eval_for_upset["model_name"].replace({
    "scGPT_finetuned": "scgpt",
    "scGPT": "scgpt",
})

print("models present:", sorted(df_eval_for_upset["model_name"].unique().tolist()))
df_eval_2 = df_eval_for_upset[
    df_eval_for_upset["model_name"].isin(FIG2_UPSET_MODELS_KEEP)
].reset_index(drop=True)

if df_eval_2.empty:
    raise ValueError(
        "No rows matched FIG2_UPSET_MODELS_KEEP. Check df_eval['model_name'] or update "
        "FIG2_UPSET_MODELS_KEEP for this run."
    )

display(df_eval_2[["model_name", "perturbation", "category"]].head())

# ==========================================================
# Distribution check: ALL boolean features
# categories + GO + cc_* + combo + model flag
# ==========================================================

# -----------------------------
# 1) Build GO-C term lookup: gene -> set(terms)
# -----------------------------
GO_C = GO_C_annotations_df.copy()
GO_C["gene"] = GO_C["gene"].astype(str).str.strip()
GO_C["term"] = GO_C["direct_class_label"].astype(str).str.strip().str.lower()
goC_terms = GO_C.groupby("gene")["term"].apply(lambda x: set(x)).to_dict()

# -----------------------------
# 2) Parse perturbation string -> perturbed genes
# -----------------------------
def parse_perturbation_genes(pert: str):
    if pd.isna(pert):
        return []
    parts = str(pert).split("+")
    genes = [p.strip() for p in parts if p.strip() and p.strip().lower() != "ctrl"]
    return genes

COMP_PATTERNS = {
    "mitochondrial": r"\bmitochondri",
    "nucleus_chromatin": r"\b(nucleus|nucleoplasm|nuclear|chromatin|chromosome|histone|centromere|kinetochore|nuclear envelope|nuclear pore)\b",
    "nucleolus_nuclear_body": r"\b(nucleolus|nucleolar|cajal|paraspeckle|speckle|pml body|nuclear body|gem\b)\b",
    "rnp_translation_complex": r"\b(ribosome|ribosomal|polysome|translation|ribonucleoprotein|snrnp|spliceosome|spliceosomal|tri-snrnp|risc complex|sirna|mirna|srp|signal recognition particle|telomerase|exon junction complex)\b",
    "cytosol_cytoplasm": r"\b(cytosol|cytosolic|cytoplasm|cytoplasmic)\b",
    "cytoskeleton_centrosome": r"\b(cytoskeleton|actin|microtubule|intermediate filament|centrosome|centriole|spindle|axoneme|cilia|cilium|microvillus|lamellipodium|filopodium|myosin)\b",
    "plasma_membrane_surface": r"\b(plasma membrane|cell surface|membrane raft|cell junction|tight junction|adherens junction|focal adhesion|integrin complex|synapse|postsynaptic|presynaptic)\b",
    "endomembrane_vesicle": r"\b(endoplasmic reticulum|er\b|golgi|endosome|lysosome|vacuole|vesicle|secretory|clathrin|copi|copii|transport vesicle|peroxisome|autophagosome|phagosome|granule|lumen)\b",
    "extracellular_matrix": r"\b(extracellular|extracellular matrix|basement membrane|secreted|exosome|blood microparticle|collagen)\b",
    "other_component_or_complex": r".+",
}

def _match_compartments(term_set):
    """
    Return list[str] of GO-C group labels present in term_set.
    Ensures ALL terms are accounted for by assigning 'other_component_or_complex'
    ONLY if nothing else matched (and term_set is non-empty).
    """
    if term_set is None:
        term_set = set()
    term_set = set(term_set)

    comps = []
    specific_keys = [k for k in COMP_PATTERNS.keys() if k != "other_component_or_complex"]
    for comp in specific_keys:
        pat = COMP_PATTERNS[comp]
        if any(re.search(pat, t) for t in term_set):
            comps.append(comp)

    if (len(comps) == 0) and (len(term_set) > 0):
        comps = ["other_component_or_complex"]

    return sorted(comps)

# -----------------------------
# 4) Build GO-C-based features (bool + list[str])
# -----------------------------
def build_go_c_features(df_in: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame(index=df_in.index)

    feats["is_combo"] = df_in["perturbation"].astype(str).str.contains(r"\+")
    feats["category_unseen_single"] = (df_in["category"] == "unseen_single")
    feats["category_combo_seen0"] = (df_in["category"] == "combo_seen0")
    feats["category_combo_seen1"] = (df_in["category"] == "combo_seen1")
    feats["category_combo_seen2"] = (df_in["category"] == "combo_seen2")

    feats["model_is_go_c"] = (df_in["model_name"] == "scgenept_go_c_gpt_concat")

    gene_lists = df_in["perturbation"].apply(parse_perturbation_genes)

    cc_terms_list = []
    cc_compartments_list = []
    cc_term_counts = []
    cc_comp_counts = []

    for k in COMP_PATTERNS.keys():
        feats[f"is_{k}"] = False

    for i, genes in gene_lists.items():
        term_union = set().union(*[goC_terms.get(g, set()) for g in genes]) if genes else set()
        comps = _match_compartments(term_union)

        cc_terms_list.append(sorted(term_union))
        cc_compartments_list.append(comps)
        cc_term_counts.append(len(term_union))
        cc_comp_counts.append(len(comps))

        for comp in COMP_PATTERNS.keys():
            feats.at[i, f"is_{comp}"] = (comp in comps)

    feats["cc_terms"] = cc_terms_list
    feats["cc_compartments"] = cc_compartments_list

    cc_term_counts = np.array(cc_term_counts)
    cc_comp_counts = np.array(cc_comp_counts)

    feats["cc_rich"] = cc_term_counts >= np.nanmedian(cc_term_counts)
    feats["cc_compartment_diverse"] = cc_comp_counts >= np.nanmedian(cc_comp_counts)

    return feats.reset_index(drop=True)

df_features_dist = build_go_c_features(df_eval_2)
display(df_features_dist.head())
'''
)

distribution_code = code_cell(
    r'''# Figure 2 - perturbation/gene distribution tables and barplots
import seaborn as sns
import matplotlib.pyplot as plt
import gzip
import pickle

FIG2_UPSET_OUT_DIR = Path("./fig2_upset_distribution")
FIG2_UPSET_OUT_DIR.mkdir(exist_ok=True)

# ==========================================================
# A) Perturbation distribution across ALL boolean features
# ==========================================================

df_perts = df_eval_2[["perturbation", "category", "model_name"]].copy().reset_index(drop=True)
df_perts = pd.concat([df_perts, df_features_dist.reset_index(drop=True)], axis=1)

bool_feature_cols = (
    ["is_combo", "model_is_go_c",
     "category_unseen_single", "category_combo_seen0", "category_combo_seen1", "category_combo_seen2"] +
    [f"is_{k}" for k in COMP_PATTERNS.keys()] +
    ["cc_rich", "cc_compartment_diverse"]
)

rows = []
for _, r in df_perts.iterrows():
    pert = r["perturbation"]
    for f in bool_feature_cols:
        if f in r and bool(r[f]):
            rows.append({"perturbation": pert, "feature": f})

df_pert_long = pd.DataFrame(rows)

pert_counts = (
    df_pert_long.drop_duplicates()
    .groupby("feature")["perturbation"].nunique()
    .reindex(bool_feature_cols, fill_value=0)
    .reset_index(name="n_unique_perturbations")
)
pert_counts["feature"] = pd.Categorical(pert_counts["feature"], categories=bool_feature_cols, ordered=True)

# ==========================================================
# B) Gene distribution across ALL features
# ==========================================================

perturbed_genes = sorted({
    g for pert in df_eval_2["perturbation"].astype(str).tolist()
    for g in parse_perturbation_genes(pert)
})

gene_termset = {g: goC_terms.get(g, set()) for g in perturbed_genes}
gene_comps = {g: _match_compartments(gene_termset[g]) for g in perturbed_genes}

term_counts = np.array([len(gene_termset[g]) for g in perturbed_genes], dtype=float)
comp_counts = np.array([len(set(gene_comps[g])) for g in perturbed_genes], dtype=float)

term_med = np.nanmedian(term_counts) if len(term_counts) else np.nan
comp_med = np.nanmedian(comp_counts) if len(comp_counts) else np.nan

cat_gene_sets = {
    "category_unseen_single": set(),
    "category_combo_seen0": set(),
    "category_combo_seen1": set(),
    "category_combo_seen2": set(),
}

for pert, cat in df_eval_2[["perturbation", "category"]].drop_duplicates().itertuples(index=False):
    genes = parse_perturbation_genes(pert)
    key = f"category_{cat}" if f"category_{cat}" in cat_gene_sets else None
    if key is not None:
        cat_gene_sets[key].update(genes)

gene_rows = []
for g in perturbed_genes:
    comps = set(gene_comps[g])

    for k in COMP_PATTERNS.keys():
        if k in comps:
            gene_rows.append({"gene": g, "feature": f"is_{k}"})

    if np.isfinite(term_med) and len(gene_termset[g]) >= term_med:
        gene_rows.append({"gene": g, "feature": "cc_rich"})
    if np.isfinite(comp_med) and len(comps) >= comp_med:
        gene_rows.append({"gene": g, "feature": "cc_compartment_diverse"})

    for cat_feat, gset in cat_gene_sets.items():
        if g in gset:
            gene_rows.append({"gene": g, "feature": cat_feat})

gene_feature_cols = (
    ["category_unseen_single", "category_combo_seen0", "category_combo_seen1", "category_combo_seen2"] +
    [f"is_{k}" for k in COMP_PATTERNS.keys()] +
    ["cc_rich", "cc_compartment_diverse"]
)

df_gene_long = pd.DataFrame(gene_rows)

gene_counts = (
    df_gene_long.drop_duplicates()
    .groupby("feature")["gene"].nunique()
    .reindex(gene_feature_cols, fill_value=0)
    .reset_index(name="n_unique_genes")
)
gene_counts["feature"] = pd.Categorical(gene_counts["feature"], categories=gene_feature_cols, ordered=True)

# ==========================================================
# Plotting (horizontal barplots to avoid overlap)
# ==========================================================
sns.set(style="whitegrid", context="paper", font_scale=1.0)

fig, axes = plt.subplots(2, 1, figsize=(10, 12), dpi=200)

sns.barplot(
    data=pert_counts.sort_values("n_unique_perturbations"),
    y="feature",
    x="n_unique_perturbations",
    color="steelblue",
    ax=axes[0]
)
axes[0].set_title("Unique perturbations by feature (ALL boolean features)")
axes[0].set_ylabel("")
axes[0].set_xlabel("Number of unique perturbations")

sns.barplot(
    data=gene_counts.sort_values("n_unique_genes"),
    y="feature",
    x="n_unique_genes",
    color="darkorange",
    ax=axes[1]
)
axes[1].set_title("Unique perturbed genes by feature (category + GO + cc_*)")
axes[1].set_ylabel("")
axes[1].set_xlabel("Number of unique genes")

plt.tight_layout()
plt.show()

# ==========================================================
# Save tables and plots
# ==========================================================
df_features_dist.to_csv(FIG2_UPSET_OUT_DIR / "fig2_df_features_distribution.csv", index=False)
pert_counts.to_csv(FIG2_UPSET_OUT_DIR / "fig2_perturbation_feature_counts.csv", index=False)
gene_counts.to_csv(FIG2_UPSET_OUT_DIR / "fig2_gene_feature_counts.csv", index=False)

df_perts.to_csv(FIG2_UPSET_OUT_DIR / "fig2_perturbation_features_with_flags.csv", index=False)
df_pert_long.to_csv(FIG2_UPSET_OUT_DIR / "fig2_perturbation_feature_long.csv", index=False)
df_gene_long.to_csv(FIG2_UPSET_OUT_DIR / "fig2_gene_feature_long.csv", index=False)

with pd.ExcelWriter(FIG2_UPSET_OUT_DIR / "fig2_distribution_summary.xlsx", engine="openpyxl") as writer:
    df_features_dist.to_excel(writer, sheet_name="features_dist", index=False)
    pert_counts.to_excel(writer, sheet_name="pert_counts", index=False)
    gene_counts.to_excel(writer, sheet_name="gene_counts", index=False)

bundle = {
    "df_features_dist": df_features_dist,
    "pert_counts": pert_counts,
    "gene_counts": gene_counts,
    "df_perts": df_perts,
    "df_pert_long": df_pert_long,
    "df_gene_long": df_gene_long,
}

with gzip.open(FIG2_UPSET_OUT_DIR / "fig2_distribution_objects.pkl.gz", "wb") as f:
    pickle.dump(bundle, f)

fig.savefig(FIG2_UPSET_OUT_DIR / "fig2_feature_distribution_plots.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG2_UPSET_OUT_DIR / "fig2_feature_distribution_plots.pdf", bbox_inches="tight")

fig1, ax1 = plt.subplots(figsize=(10, 8), dpi=300)
sns.barplot(
    data=pert_counts.sort_values("n_unique_perturbations"),
    y="feature",
    x="n_unique_perturbations",
    color="steelblue",
    ax=ax1
)
ax1.set_title("Unique perturbations by feature (ALL boolean features)")
ax1.set_ylabel("")
ax1.set_xlabel("Number of unique perturbations")
fig1.tight_layout()
fig1.savefig(FIG2_UPSET_OUT_DIR / "fig2_perturbation_feature_distribution.png", dpi=300, bbox_inches="tight")
fig1.savefig(FIG2_UPSET_OUT_DIR / "fig2_perturbation_feature_distribution.pdf", bbox_inches="tight")

fig2, ax2 = plt.subplots(figsize=(10, 8), dpi=300)
sns.barplot(
    data=gene_counts.sort_values("n_unique_genes"),
    y="feature",
    x="n_unique_genes",
    color="darkorange",
    ax=ax2
)
ax2.set_title("Unique perturbed genes by feature (category + GO + cc_*)")
ax2.set_ylabel("")
ax2.set_xlabel("Number of unique genes")
fig2.tight_layout()
fig2.savefig(FIG2_UPSET_OUT_DIR / "fig2_gene_feature_distribution.png", dpi=300, bbox_inches="tight")
fig2.savefig(FIG2_UPSET_OUT_DIR / "fig2_gene_feature_distribution.pdf", bbox_inches="tight")

try:
    from google.colab import files
    for f in FIG2_UPSET_OUT_DIR.iterdir():
        files.download(str(f))
except Exception:
    print(f"Files saved to: {FIG2_UPSET_OUT_DIR.resolve()}")
'''
)

upset_plot_code = code_cell(
    r'''# Figure 2 - UpSet plots
try:
    from upsetplot import UpSet, from_indicators
except ImportError:
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", "upsetplot"])
    from upsetplot import UpSet, from_indicators

# -------------------------------------------------
# Ensure unique perturbation-level boolean matrix
# -------------------------------------------------
df_perts_unique = (
    df_perts
    .drop_duplicates(subset=["perturbation"])
    .reset_index(drop=True)
)

df_perts_unique[bool_feature_cols] = (
    df_perts_unique[bool_feature_cols]
    .fillna(False)
    .astype(bool)
)

# -------------------------------------------------
# Build gene-level boolean indicator matrix
# -------------------------------------------------
df_gene_ind = (
    df_gene_long
    .drop_duplicates()
    .assign(present=True)
    .pivot_table(index="gene",
                 columns="feature",
                 values="present",
                 aggfunc="any",
                 fill_value=False)
)

df_gene_ind.columns = df_gene_ind.columns.get_level_values(0)

for col in gene_feature_cols:
    if col not in df_gene_ind.columns:
        df_gene_ind[col] = False

df_gene_ind = df_gene_ind[gene_feature_cols].astype(bool)

# ==========================================================
# UpSet A: Perturbations
# ==========================================================
upset_perts = from_indicators(bool_feature_cols, df_perts_unique[bool_feature_cols])

u1 = UpSet(
    upset_perts,
    show_counts=True,
    sort_by="cardinality",
    min_subset_size=1
)
u1.plot()
plt.suptitle("UpSet: Perturbations by ALL boolean features", y=1.02)
plt.gcf().savefig(FIG2_UPSET_OUT_DIR / "fig2_upset_perturbations.png", dpi=300, bbox_inches="tight")
plt.gcf().savefig(FIG2_UPSET_OUT_DIR / "fig2_upset_perturbations.pdf", bbox_inches="tight")
plt.show()

# ==========================================================
# UpSet B: Genes
# ==========================================================
upset_genes = from_indicators(gene_feature_cols, df_gene_ind[gene_feature_cols])

u2 = UpSet(
    upset_genes,
    show_counts=True,
    sort_by="cardinality",
    min_subset_size=1
)
u2.plot()
plt.suptitle("UpSet: Genes by gene-level features (category + GO + cc_*)", y=1.02)
plt.gcf().savefig(FIG2_UPSET_OUT_DIR / "fig2_upset_genes.png", dpi=300, bbox_inches="tight")
plt.gcf().savefig(FIG2_UPSET_OUT_DIR / "fig2_upset_genes.pdf", bbox_inches="tight")
plt.show()

print("Saved UpSet plots to:", FIG2_UPSET_OUT_DIR.resolve())

try:
    from google.colab import files
    files.download(str(FIG2_UPSET_OUT_DIR / "fig2_upset_perturbations.png"))
    files.download(str(FIG2_UPSET_OUT_DIR / "fig2_upset_perturbations.pdf"))
    files.download(str(FIG2_UPSET_OUT_DIR / "fig2_upset_genes.png"))
    files.download(str(FIG2_UPSET_OUT_DIR / "fig2_upset_genes.pdf"))
except Exception:
    pass
'''
)

unique_genes_code = code_cell(
    r'''# Figure 2 - perturbed gene inventory used by UpSet/distribution plots
def parse_perturbation_genes(pert):
    return [
        g for g in pert.split("+")
        if g.lower() != "ctrl"
    ]

all_genes = []
for p in df_eval_2["perturbation"].unique():
    all_genes.extend(parse_perturbation_genes(p))

unique_genes = sorted(set(all_genes))

print("Number of unique perturbed genes:", len(unique_genes))
print("Example genes:", unique_genes[:60])
'''
)


nb = json.loads(NOTEBOOK.read_text())
cells = copy.deepcopy(nb["cells"])

# Remove a previous copy of this inserted section if present.
filtered = []
skip = False
for cell in cells:
    src = "".join(cell.get("source", []))
    if src.startswith("### Figure 2: UpSet and Feature-Distribution Plots"):
        skip = True
        continue
    if skip and src.startswith("## Figure 3:"):
        skip = False
    if not skip:
        filtered.append(cell)
cells = filtered

label_replacements = {
    "## Figure 2A - housekeeping-gene perturbations": "## Figure 2 - housekeeping-gene perturbations",
    "## Figure 2B - perturbation category boxplots": "## Figure 2 - perturbation category boxplots",
    "## Figure 2C - cytosol/cytoplasm localization boxplot": "## Figure 2 - cytosol/cytoplasm localization boxplot",
    "## Figure 2C - additional feature-level boxplots": "## Figure 2 - additional feature-level boxplots",
    "## Figure 2D - all feature-level boxplots and Welch tests": "## Figure 2 - all feature-level boxplots and Welch tests",
    "## Figure 2E - TF binding scatter plot": "## Figure 2 - TF binding scatter plot",
    "## Figure 2F - STRING connectivity scatter plot at threshold 0.9": "## Figure 2 - STRING connectivity scatter plot at threshold 0.9",
    "### Figure 2G Input": "### Figure 2 Total-Expression Input",
}

for cell in cells:
    src = "".join(cell.get("source", []))
    for old, new in label_replacements.items():
        src = src.replace(old, new)
    if src.startswith("## Figure 2: Feature-Level Plots"):
        src = (
            "## Figure 2: UpSet, Feature-Level Boxplots, and Scatter Plots\n"
            "These cells generate the Fig. 2 UpSet/distribution checks, feature-level boxplots, and scatter plots. "
            "Fig. 2 outputs use `fig2_*` filenames; the UpSet/distribution bundle is saved under `fig2_upset_distribution/`.\n\n"
            "Expected inputs in the runtime are `df_eval`, `gene_ontology_C.csv`, `perturbations+features_scgpt.csv`, "
            "`perturbations+metrics_scgpt.csv`, `housekeeping_gene_symbols.csv`, and the seeded expression-count table "
            "generated earlier as `per_perturbation_mean_expression_counts_seed{seed}.csv`."
        )
    cell["source"] = src.splitlines(keepends=True)

insert_idx = next(
    i for i, cell in enumerate(cells)
    if "".join(cell.get("source", [])).startswith("## Figure 2: UpSet")
)

cells[insert_idx + 1:insert_idx + 1] = [
    upset_intro,
    upset_features_code,
    distribution_code,
    upset_plot_code,
    unique_genes_code,
]

nb["cells"] = cells
OUTPUT.write_text(json.dumps(nb, indent=1))
print(OUTPUT)
print("cells", len(nb["cells"]))
