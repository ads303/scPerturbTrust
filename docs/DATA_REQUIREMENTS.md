# Data Requirements

This repository does not track primary data, model checkpoints or generated
outputs. Place local files under `data/`, `models/` and `outputs/`, or edit
`configs/local.yaml` to point to another location.

## Primary Norman scGPT Analysis

Required inputs:

- GEARS-processed Norman Perturb-seq AnnData object.
- scGPT model checkpoint or trained model object compatible with the project
  notebook.
- `perturbations+features_scgpt.csv`: query-level feature table.
- `perturbations+metrics_scgpt.csv`: perturbation-level performance metrics.
- Optional merged table with both features and metrics.

The analysis treats `ctrl` in labels such as `ctrl+MAP7D1` as non-targeting
guide notation, not as a perturbed target gene.

## Query Feature Resources

Required inputs:

- `gene_ontology_C.csv` or equivalent GO Cellular Component annotation table.
- CollecTRI human regulatory interaction table.
- STRING v12 human protein links:
  `9606.protein.links.detailed.v12.0.txt.gz`.
- STRING v12 aliases:
  `9606.protein.aliases.v12.0.txt.gz`.
- Optional all-human gene feature matrices for transcriptome-wide summaries.
- Optional Hsiao et al. housekeeping gene list used for targeted housekeeping
  analyses.

## Jurkat C2S Validation

Required inputs:

- Jurkat C2S prediction-performance table.
- Jurkat perturbation target annotations and binary query-feature table.
- Shared GO-CC, CollecTRI and STRING-derived features.

## Systema Validation

Required inputs:

- Local clone or copy of the Systema repository.
- Processed Systema data and results artifacts for selected datasets.
- scGPT prediction CSVs rendered by the Systema evaluation workflow.

The main script is:

```bash
python scripts/validation/systema_feature_stratified_validation.py --help
```

## External Data Availability

The project used public perturbation datasets documented in the manuscript,
including Norman, Adamson, Replogle, Tian, Xu and Frangieh resources. Users
should download those datasets from the original sources and process them with
the corresponding benchmark workflows before running validation scripts.
