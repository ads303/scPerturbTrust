# scPerturbTrust

Code for reproducing the scPerturbTrust analyses and figures from the
dissertation/manuscript project:

**scPerturbTrust informs query-level reliability in single-cell perturbation
foundation models.**

scPerturbTrust is a query-level reliability layer for perturbation-prediction
models. It estimates whether an individual perturbation prediction is likely to
be reliable from features available before evaluating the experimental outcome,
including model exposure, Gene Ontology Cellular Component annotations,
CollecTRI regulatory target burden, STRING high-confidence connectivity and
selected biological annotations.

This repository contains code only. Large datasets, model checkpoints, external
resources and rendered manuscript figures are intentionally not tracked.

## Repository Layout

```text
src/scperturbtrust/        Reusable feature, modeling, statistics and plotting utilities
scripts/figures/           Figure-specific rendering scripts
scripts/validation/        Jurkat C2S, Systema and cross-system validation scripts
scripts/data_prep/         Data-preparation and resource-summary utilities
scripts/notebooks/         Cleaned scGPT/Norman notebook snapshot
scripts/legacy/            Original project scripts preserved for provenance
configs/                   Example config file for local paths
docs/                      Data requirements, figure map and reproduction notes
```

## Installation

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate scperturbtrust
```

Or install into an existing Python environment:

```bash
pip install -e ".[figures]"
```

The scGPT/GEARS portions may require model-specific dependency pinning. The
Colab notebook used for GPU-based Systema/scGPT execution is included under
`scripts/notebooks/`.

## Data Setup

Copy `configs/example_config.yaml` to `configs/local.yaml` and update the paths:

```bash
cp configs/example_config.yaml configs/local.yaml
```

Expected external inputs include:

- GEARS-processed Norman Perturb-seq data and scGPT prediction outputs.
- Query-level feature and metric CSVs, including
  `perturbations+features_scgpt.csv` and `perturbations+metrics_scgpt.csv`.
- GO Cellular Component annotations used to build query features.
- CollecTRI human regulatory interactions.
- STRING v12 human links and aliases files.
- Jurkat C2S prediction/feature tables for independent validation.
- Optional Systema processed data/results for multi-dataset validation.

See `docs/DATA_REQUIREMENTS.md` for details.

## Figure Reproduction

The figure scripts are organized by manuscript figure in `scripts/figures/`.
Several scripts were developed while finalizing manuscript panels and preserve
the exact local path constants used at the time of rendering. For exact
reproduction on a new machine, edit those constants at the top of the script or
replace them with paths from `configs/local.yaml`. The reusable functions in
`src/scperturbtrust/` are path-neutral.

For a map from manuscript panels to scripts, see `docs/FIGURE_MAP.md`.

Examples:

```bash
python scripts/figures/render_fig3_panel_c_with_pvalues.py
python scripts/figures/render_fig3_panel_d_spaced.py
python scripts/validation/systema_feature_stratified_validation.py --help
```

## Primary Analysis Summary

The primary scGPT analysis uses held-out perturbation conditions from the
GEARS-processed Norman Perturb-seq benchmark. Perturbation reliability is
measured as Pearson correlation between predicted and observed delta-expression
profiles over the top 20 observed differentially expressed genes for each
perturbation. Query-level features are defined before evaluating model
performance and include:

- GEARS exposure categories: `unseen_single`, `combo_seen0`, `combo_seen1`,
  and `combo_seen2`.
- GO Cellular Component-derived binary features and summary annotations.
- CollecTRI TF-target burden.
- STRING v12 high-confidence protein-interaction degree at confidence >= 0.9.

Reliability models include an expression-only baseline, an all-feature model
(`m1`), a selected-feature model (`m2`) and a selected-feature interaction model
(`m3`). SHAP analyses use a tree-based reliability model to decompose predicted
query reliability into signed feature contributions.

## Notes on Outputs

Generated outputs should be written to `outputs/`, `results/` or another local
directory ignored by Git. This keeps the GitHub repository lightweight while
making the full code path available for regeneration.
