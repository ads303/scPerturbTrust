# Reproduction Notes

The project was developed from a mixture of notebook analysis, manuscript
figure re-rendering scripts and validation scripts. The repository is organized
so that all source code is available, while data and rendered outputs remain
local.

## Recommended Workflow

1. Create the environment.

   ```bash
   conda env create -f environment.yml
   conda activate scperturbtrust
   ```

2. Copy and edit the configuration file.

   ```bash
   cp configs/example_config.yaml configs/local.yaml
   ```

3. Place required data/resources under `data/` or point `configs/local.yaml` to
   the appropriate paths.

4. Run figure or validation scripts from the repository root. Many scripts
   write outputs to a folder next to the script or to a path specified near the
   top of the file.

## Primary Norman scGPT Analysis

The cleaned notebook in `scripts/notebooks/` contains the primary scGPT/Norman
analysis workflow, including perturbation prediction, query-level metrics,
feature construction, reliability modeling and SHAP interpretation.

Primary reliability metric:

- Pearson correlation between predicted and observed delta-expression profiles.
- Evaluation restricted to the top 20 observed differentially expressed genes
  for each perturbation.

Regression reliability models:

- Expression-only baseline.
- `m1`: all query-level features.
- `m2`: selected dominant features.
- `m3`: selected features plus pairwise interaction terms.

Regression performance in Fig. 3C used five-fold cross-validation. The Fig. 4B
predicted-versus-observed panel uses Fisher-z-transformed Pearson correlation.
SHAP analyses use raw Pearson correlation as the reliability target.

## Validation Analyses

Jurkat C2S validation scripts are under `scripts/figures/` and
`scripts/validation/`. These analyses use the same broad query-feature
framework but model coefficients are interpreted within the C2S-specific
setting.

Systema validation code is contained in:

```bash
scripts/validation/systema_feature_stratified_validation.py
```

This script exposes a command-line interface and can be run with:

```bash
python scripts/validation/systema_feature_stratified_validation.py --help
```

## Legacy Scripts

The `scripts/legacy/` folder contains the original scripts used during figure
development. These are preserved so that no analysis detail is lost. Some of
them contain absolute paths from the development machine; use them as provenance
or edit the path constants before rerunning.
