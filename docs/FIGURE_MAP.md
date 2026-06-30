# Figure-to-Code Map

This file maps manuscript panels to the scripts that generated or re-rendered
them during figure assembly. Some scripts are exact provenance scripts with
local path constants at the top of the file; update those constants or adapt
them to `configs/local.yaml` for a new machine.

## Figure 1

- **Fig. 1A, graphical abstract**:
  `scripts/figures/render_fig1_scperturbtrust_graphical_abstract.py`
- **Fig. 1B, scGPT perturbation prediction examples**:
  `scripts/notebooks/editforgithub_scgpt_finetuning.cleaned.ipynb`
- **Fig. 1C, Norman GEARS/scGPT workflow schematic**:
  `scripts/figures/render_norman_gears_scgpt_overview.py`
  and variants in `scripts/figures/render_norman_gears_scgpt_overview_*.py`

## Figure 2

- **Fig. 2A, query-feature UpSet plot**:
  `scripts/figures/render_fig2_panelA_upset_largefont.py`
- **Fig. 2B-D, feature-stratified scGPT boxplots**:
  `scripts/figures/make_fig2_bcd_boxplots_matplotlib.py`
  and style variants in `scripts/figures/make_fig2_*boxplot*.py`
- **Fig. 2E, cross-system binary feature effect heatmap**:
  `scripts/validation/feature_direction_consistency_figure.py`
- **Fig. 2F-G, continuous feature dot plots across systems**:
  validation scripts in `scripts/validation/`, especially
  `analysis_feature_direction_dotplot.py` and
  `feature_direction_consistency_figure.py`

## Supplementary Figure 1

- **Query-feature binary heatmap**:
  `scripts/figures/render_query_feature_binary_heatmap_dejavu.py`
- **All-human CollecTRI TF target count distribution**:
  `scripts/figures/render_fig2_tf_target_count_dejavu.py`
- **All-human STRING high-confidence degree distribution**:
  `scripts/figures/render_fig2_panelH_string_hist_dejavu.py`
- **All-human GO-CC feature distribution**:
  `scripts/figures/render_fig2_panelI_feature_distribution_dejavu.py`
- **Norman scGPT continuous-feature scatter strip**:
  `scripts/figures/make_fig2_scgpt_scatter_strip_network_expression.py`

## Figure 3

- **Fig. 3A, feature correlation heatmap**:
  `scripts/figures/render_fig3_panelA_clustermap_dejavu.py`
- **Fig. 3B-C, Norman reliability models and CV performance**:
  `scripts/figures/render_fig3_panel_c_with_pvalues.py`
- **Fig. 3D, Norman interaction-model coefficients**:
  `scripts/figures/render_fig3_panel_d_spaced.py`
- **Fig. 3E-F, Jurkat C2S ROC and coefficient plots**:
  `scripts/figures/render_jurkat_c2s_roc_and_interaction_ci.py`

## Supplementary Figure 2

- **Calibration and ROC diagnostics**:
  `scripts/validation/classifier_followup_analyses.py`
  and related random-forest validation scripts in `scripts/validation/`.

## Figure 4

- **Fig. 4A, global SHAP summary**:
  `scripts/notebooks/editforgithub_scgpt_finetuning.cleaned.ipynb`
- **Fig. 4B, predicted versus observed reliability**:
  `scripts/figures/render_fig4b_xlim_minus035_to_1_previous_style.py`
- **Fig. 4C-D, SHAP waterfall panels**:
  `scripts/figures/render_fig4_cd_waterfalls_large_labels.py`
  and `scripts/figures/compose_fig4_shap_panels.py`
- **Fig. 4E, SHAP interaction plot**:
  `scripts/notebooks/editforgithub_scgpt_finetuning.cleaned.ipynb`
  and `scripts/legacy/insert_shap_interaction_section.py`

## Supplementary Figure 3

- **Unseen-single by plasma-membrane/surface SHAP interaction**:
  `scripts/legacy/insert_shap_interaction_section.py`
  and notebook SHAP interaction cells.

## Figure 5

- **Methods comparison table and feature-performance dot plot**:
  `scripts/figures/make_figure5_methods_table_and_dotplot.py`
- **Composite Figure 5 panels**:
  `scripts/figures/make_figure5_composite_A_to_G.py`
- **Jurkat C2S connectivity scatter plots**:
  `scripts/figures/render_figure5_c2s_connectivity_scatters.py`
- **Jurkat C2S ROC and interaction coefficient panels**:
  `scripts/figures/render_jurkat_c2s_roc_and_interaction_ci.py`

## Systema Validation Outputs

- **Feature-stratified Systema metrics and plots**:
  `scripts/validation/systema_feature_stratified_validation.py`
- **Systema data processing helpers**:
  `scripts/validation/run_systema_processing_public.py`
  `scripts/validation/run_systema_processing_frangieh.py`
  `scripts/validation/run_systema_processing_replogle.py`
  `scripts/validation/download_systema_remaining_public_data.sh`

## Resource Tables

- **All-human gene TF/STRING connectivity table**:
  `scripts/data_prep/build_all_human_gene_connectivity_excel.py`
