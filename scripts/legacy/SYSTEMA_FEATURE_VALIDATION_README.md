# Systema Feature-Stratified Validation

This workflow adapts Systema's `evaluation/benchmark_all.ipynb` to ask whether
Systema perturbation targets carrying the manuscript query features have
different prediction performance.

It does **not** run the manuscript `m1/m2/m3` modeling. It uses the target gene
feature annotations as stratifying variables for boxplots and summary tables.

## Validation Question

For each Systema dataset, seed, method, perturbation, and metric:

> Are perturbations whose target gene(s) are in a given feature group different
> from perturbations whose target gene(s) are not in that feature group?

For combinatorial perturbations, a perturbation is feature-positive if **any**
target gene in the perturbation has that feature.

## Required Systema Artifacts

The script expects the same files used by Systema's benchmark notebook:

```text
systema/data/<dataset_name>/<dataset_name>_<seed>.h5ad
systema/results/<DatasetLabel>_<seed>_<method>_post-gt.csv
systema/results/<DatasetLabel>_<seed>_<method>_post-pred.csv
```

The current local dry run did not find these artifacts. The missing-file report is:

```text
systema_feature_validation_outputs/systema_missing_required_artifacts.csv
```

## Feature Sets

The feature annotations are built from perturbation target gene(s), using the
same GO-C compartment vocabulary as the manuscript:

```text
is_mitochondrial
is_nucleus_chromatin
is_nucleolus_nuclear_body
is_rnp_translation_complex
is_cytosol_cytoplasm
is_cytoskeleton_centrosome
is_plasma_membrane_surface
is_endomembrane_vesicle
is_extracellular_matrix
is_other_component_or_complex
cc_rich
cc_compartment_diverse
```

The wrapper also supports network features when the input files are available:

```text
is_string_connected
string_degree_high
is_tf
tf_target_count_high
```

STRING degree uses the local `9606.protein.links.detailed.v12.0.txt.gz` and
`9606.protein.aliases.v12.0.txt.gz` files with threshold `combined_score >= 0.9`.

CollecTRI TF target counts are fetched automatically with `decoupler`, matching
the manuscript notebook logic:

```python
dc.op.collectri(organism="human", remove_complexes=False, license="academic")
```

If the run environment does not have network access or `decoupler`, you can
instead provide a local CSV with a `source` column:

```bash
--collectri-csv /path/to/collectri.csv
```

To explicitly disable CollecTRI download:

```bash
--no-collectri-download
```

If neither download nor local CSV is available, TF features are computed as
zero/negative and the script prints a warning.

## Dataset Availability

Systema's datasets are available from the sources described in the manuscript:

```text
Adamson: GSE90546
Norman: GSE146194
Xu: GSE218566
Replogle: https://doi.org/10.25452/figshare.plus.20022944
Replogle annotations: https://doi.org/10.25452/figshare.plus.21632564
Frangieh: SCP1064 at the Broad Single Cell Portal
Tian CRISPRa/CRISPRi via scPerturb: https://doi.org/10.5281/zenodo.13350497
```

Those sources help with recreating the Systema `data/` directory, but this
wrapper still expects the processed `.h5ad` files and method prediction CSVs
that `benchmark_all.ipynb` consumes.

## Metrics

The script reproduces or extends the Systema metrics:

```text
corr_all
corr_20de
corr_all_allpert
corr_20de_allpert
mse_all
mse_20de
mse_all_allpert
mse_20de_allpert
rmse_all
rmse_20de
rmse_all_allpert
rmse_20de_allpert
jaccard
jaccard_allpert
```

It also adds the manuscript-style evaluation metrics:

```text
spearman_corr
spearman_20de
sign_accuracy
sign_accuracy_20de
r2
r2_20de
precision_at_20
precision_at_20_allpert
centroid_accuracy
```

The main manuscript-compatible Pearson metric is the control-reference
delta-expression correlation:

```text
corr_all     = Pearson(predicted expression - control mean,
                       observed expression - control mean)
corr_20de    = the same calculation on the top 20 DE genes
```

Systema's perturbed-reference version is:

```text
corr_all_allpert
corr_20de_allpert
```

## Run Command

From this workspace:

```bash
python systema_feature_stratified_validation.py \
  --systema-root systema \
  --go-csv /Users/adityasriram/Documents/AIM3/gene_ontology_C.csv \
  --string-links-gz /Users/adityasriram/Downloads/9606.protein.links.detailed.v12.0.txt.gz \
  --string-aliases-gz /Users/adityasriram/Downloads/9606.protein.aliases.v12.0.txt.gz \
  --plot
```

If the data/results are stored elsewhere:

```bash
python systema_feature_stratified_validation.py \
  --data-dir /path/to/systema/data \
  --results-dir /path/to/systema/results \
  --out-dir /path/to/output \
  --plot
```

## Outputs

```text
systema_feature_stratified_results_with_manuscript_metrics.csv
systema_perturbation_target_gene_features.csv
systema_feature_stratified_metric_stats.csv
systema_feature_stratified_metric_boxplots.pdf
systema_missing_required_artifacts.csv
```

The stats table is computed per `metric × feature × method` and compares
feature-positive versus feature-negative perturbations.
