# Systema Validation Checkpoint

Last updated: 2026-05-21

## Current State

- Systema repo/workspace is in:
  `/Users/adityasriram/Documents/Codex/2026-05-08/files-mentioned-by-the-user-editforgithub/systema`
- Frangieh SCP1064 raw bundle was downloaded into:
  `systema/data/frangieh_perturbciteseq_2021/SCP1064`
- Frangieh processing script added:
  `run_systema_processing_frangieh.py`
- Frangieh processed outputs were created for:
  - `systema/data/frangieh_control_single_2021/control/perturb_processed.h5ad`
  - `systema/data/frangieh_coculture_single_2021/coculture/perturb_processed.h5ad`
  - `systema/data/frangieh_ifn_single_2021/ifn/perturb_processed.h5ad`
- GEARS/pyg artifacts were created for all three Frangieh splits.
- Frangieh benchmark outputs were generated for:
  - datasets: `FrangiehControlSingle2021`, `FrangiehCocultureSingle2021`, `FrangiehIfnSingle2021`
  - seeds: `1 2 3`
  - methods: `nonctl-mean`, `matching-mean`
- Feature-stratified validation outputs were refreshed with CollecTRI available.
- Replogle raw inputs were found in `~/Downloads`:
  - `K562_gwps_raw_singlecell_01.h5ad`
  - `rpe1_raw_singlecell_01.h5ad`
  - `annotated_embedding_coordinates.csv`
- Replogle processing script added:
  `run_systema_processing_replogle.py`
- Replogle processed outputs were created for:
  - `systema/data/replogle_k562_gwps_2022/k562_1900_100/perturb_processed.h5ad`
  - `systema/data/replogle_rpe1_v2_2022/rpe1_1900_100/perturb_processed.h5ad`
- Replogle benchmark outputs were generated for:
  - datasets: `ReplogleK562_gwps`, `ReplogleRPE1_v2`
  - seeds: `1 2 3`
  - methods: `nonctl-mean`, `matching-mean`
- The Systema `matching-mean` and `nonctl-mean` baseline scripts were given mean-cache optimizations that preserve the baseline logic while avoiding repeated large h5ad slicing.
- Final feature-stratified validation outputs now include all 10 requested datasets and the new dataset-specific boxplot PDF.

## Current Outputs

- Boxplot PDF:
  `systema_feature_validation_outputs/systema_feature_stratified_metric_boxplots.pdf`
- Dataset-specific boxplot PDF:
  `systema_feature_validation_outputs/systema_feature_stratified_metric_boxplots_by_dataset.pdf`
- Per-perturbation/metric table:
  `systema_feature_validation_outputs/systema_feature_stratified_results_with_manuscript_metrics.csv`
- Wilcoxon/rank-biserial feature stats:
  `systema_feature_validation_outputs/systema_feature_stratified_metric_stats.csv`
- Dataset-specific Wilcoxon/rank-biserial feature stats:
  `systema_feature_validation_outputs/systema_feature_stratified_metric_stats_by_dataset.csv`
- Target-gene feature annotations:
  `systema_feature_validation_outputs/systema_perturbation_target_gene_features.csv`
- Missing-artifact report:
  `systema_feature_validation_outputs/systema_missing_required_artifacts.csv`

## Still Missing

No required artifacts are missing for the current `nonctl-mean`/`matching-mean`, seeds `1 2 3`, all-10-dataset validation run. The missing-artifact report is intentionally empty.

## Environment

Use the existing conda environment:

```bash
conda run -n systema_py310 python ...
```

Recommended environment variables for runs:

```bash
NUMBA_CACHE_DIR=/private/tmp/numba_cache
MPLCONFIGDIR=/private/tmp/mpl_cache
```

## Re-run Commands

Run Systema baselines for Replogle if the result files need to be regenerated:

```bash
cd /Users/adityasriram/Documents/Codex/2026-05-08/files-mentioned-by-the-user-editforgithub/systema

for dataset in ReplogleK562_gwps ReplogleRPE1_v2; do
  for seed in 1 2 3; do
    for method in nonctl-mean matching-mean; do
      env NUMBA_CACHE_DIR=/private/tmp/numba_cache MPLCONFIGDIR=/private/tmp/mpl_cache \
        conda run --live-stream -n systema_py310 \
        python src/run_${method}.py \
          --dataset "${dataset}" \
          --seed "${seed}" \
          --data_dir data \
          --outdir results
    done
  done
done
```

Refresh feature-stratified validation:

```bash
cd /Users/adityasriram/Documents/Codex/2026-05-08/files-mentioned-by-the-user-editforgithub

env PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/private/tmp/numba_cache MPLCONFIGDIR=/private/tmp/mpl_cache \
  conda run --live-stream -n systema_py310 \
  python systema_feature_stratified_validation.py \
    --systema-root systema \
    --data-dir systema/data \
    --results-dir systema/results \
    --out-dir systema_feature_validation_outputs \
    --methods nonctl-mean matching-mean \
    --seeds 1 2 3 \
    --plot \
    --plot-orientation vertical
```

## Notes For Later Figure Tweaks

- Current plots are vertical boxplots with Wilcoxon/Mann-Whitney testing and rank-biserial effect size.
- Current plotted features exclude `is_other_component_or_complex`, STRING-derived features, and TF-derived features.
- Current plotted significant comparisons show p-value, `r_g`, significance stars for Wilcoxon/Mann-Whitney p < 0.05, and per-box `n`.
- Per-box `n` labels are placed in a fixed lower annotation band inside each subplot; significance labels use staggered heights on dense pages to avoid text collisions.
- `one gene` is retained as Systema's categorical `1-gene`/`2-gene` annotation in the results table, not plotted as a continuous metric.
- User may request visual changes tonight; keep code logic stable unless explicitly asked otherwise.
- Current validation includes manuscript-style features and Systema metrics plus added manuscript metrics.
