import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import auc, roc_auc_score, roc_curve
from sklearn.tree import plot_tree


RANDOM_SEED = 42
INPUT_DATA = 'combined_query_features_model_data.csv'

OUTPUT_PDF = 'consensus_random_forest_classifier_labeled_tree.pdf'
OUTPUT_PNG = 'consensus_random_forest_classifier_labeled_tree.png'
OUTPUT_SYSTEM_CSV = 'consensus_random_forest_leave_one_system_auc.csv'
OUTPUT_PREDICTIONS_CSV = 'consensus_random_forest_predictions.csv'
OUTPUT_IMPORTANCE_CSV = 'consensus_random_forest_feature_importance.csv'
OUTPUT_COMBINATIONS_CSV = 'consensus_random_forest_high_reliability_combinations.csv'

FEATURES = [
    'is_mitochondrial',
    'is_nucleus_chromatin',
    'is_nucleolus_nuclear_body',
    'is_rnp_translation_complex',
    'is_cytosol_cytoplasm',
    'is_cytoskeleton_centrosome',
    'is_plasma_membrane_surface',
    'is_endomembrane_vesicle',
    'is_extracellular_matrix',
    'is_transcription_factor',
    'is_tf_target',
    'is_tumor_suppressor',
    'is_oncogene',
    'is_housekeeping',
    'is_other_gene_category',
]

FEATURE_LABELS = {
    'is_mitochondrial': 'Mitochondrial',
    'is_nucleus_chromatin': 'Nucleus/chromatin',
    'is_nucleolus_nuclear_body': 'Nucleolus/nuclear body',
    'is_rnp_translation_complex': 'RNP/translation complex',
    'is_cytosol_cytoplasm': 'Cytosol/cytoplasm',
    'is_cytoskeleton_centrosome': 'Cytoskeleton/centrosome',
    'is_plasma_membrane_surface': 'Plasma membrane/surface',
    'is_endomembrane_vesicle': 'Endomembrane/vesicle',
    'is_extracellular_matrix': 'Extracellular matrix',
    'is_transcription_factor': 'Transcription factor',
    'is_tf_target': 'TF target',
    'is_tumor_suppressor': 'Tumor suppressor',
    'is_oncogene': 'Oncogene',
    'is_housekeeping': 'Housekeeping',
    'is_other_gene_category': 'Other gene category',
}

SYSTEM_ORDER = [
    'Aditya',
    'Vincent',
    'Adamson CPA',
    'Adamson GEARS',
    'Adamson nonctrl-mean',
    'Adamson scGPT',
    'Norman CPA',
    'Norman GEARS',
    'Norman nonctrl-mean',
    'Norman scGPT',
]


def make_model(n_estimators=500):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=5,
        min_samples_leaf=3,
        class_weight='balanced_subsample',
        bootstrap=True,
        oob_score=True,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )


def add_within_system_labels(data):
    data = data.copy()
    medians = data.groupby('dataset_system')['performance'].transform('median')
    data['system_median_performance'] = medians
    data['high_performance'] = (data['performance'] > medians).astype(int)
    return data


def leave_one_system_out(data):
    rows = []
    predictions = []
    all_y = []
    all_score = []

    for system in SYSTEM_ORDER:
        train = data[data['dataset_system'] != system]
        test = data[data['dataset_system'] == system]
        X_train = train[FEATURES].astype(float).values
        y_train = train['high_performance'].astype(int).values
        X_test = test[FEATURES].astype(float).values
        y_test = test['high_performance'].astype(int).values

        model = make_model(n_estimators=500)
        model.fit(X_train, y_train)
        score = model.predict_proba(X_test)[:, 1]
        system_auc = roc_auc_score(y_test, score)

        rows.append({
            'held_out_dataset_system': system,
            'n': int(len(test)),
            'positive_n': int(y_test.sum()),
            'negative_n': int((1 - y_test).sum()),
            'auc': system_auc,
        })
        pred_df = test[['dataset_system', 'query', 'performance', 'system_median_performance', 'high_performance']].copy()
        pred_df['consensus_rf_score'] = score
        pred_df['validation'] = 'leave_one_system_out'
        predictions.append(pred_df)
        all_y.extend(y_test.tolist())
        all_score.extend(score.tolist())

    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True), np.asarray(all_y), np.asarray(all_score)


def fit_full_consensus(data):
    X = data[FEATURES].astype(float).values
    y = data['high_performance'].astype(int).values
    model = make_model(n_estimators=500)
    model.fit(X, y)
    importance = pd.DataFrame({
        'feature': FEATURES,
        'feature_label': [FEATURE_LABELS[f] for f in FEATURES],
        'importance': model.feature_importances_,
    }).sort_values('importance', ascending=False)
    return model, importance


def summarize_feature_combinations(data, full_model):
    combo = data.copy()
    combo['consensus_rf_high_reliability_probability'] = full_model.predict_proba(combo[FEATURES].astype(float).values)[:, 1]
    grouped = (
        combo
        .groupby(FEATURES, dropna=False)
        .agg(
            n_genes=('query', 'nunique'),
            n_rows=('query', 'size'),
            n_systems=('dataset_system', 'nunique'),
            mean_performance=('performance', 'mean'),
            high_reliability_fraction=('high_performance', 'mean'),
            consensus_rf_probability=('consensus_rf_high_reliability_probability', 'mean'),
            example_genes=('query', lambda x: ', '.join(pd.Series(x).drop_duplicates().astype(str).head(5))),
            example_systems=('dataset_system', lambda x: ', '.join(pd.Series(x).drop_duplicates().astype(str).head(4))),
        )
        .reset_index()
    )
    grouped['feature_combination'] = grouped[FEATURES].apply(
        lambda row: ' + '.join(FEATURE_LABELS[f] for f in FEATURES if row[f] == 1) or 'No annotated feature',
        axis=1,
    )
    return grouped.sort_values(
        ['consensus_rf_probability', 'n_systems', 'n_genes'],
        ascending=[False, False, False],
    )


def plot_summary_page(fig, auc_df, y, score, full_model):
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15], height_ratios=[1, 1], wspace=0.30, hspace=0.38)
    ax0 = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1])

    ax0.set_axis_off()
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.text(
        0.5, 0.96,
        'Consensus random forest classifier',
        ha='center', va='top', fontsize=17, fontweight='bold',
    )
    boxes = [
        ((0.08, 0.74), '10 dataset-system pairs\n1,239 query genes'),
        ((0.08, 0.55), '15 binary query features\n9 cellular/component\n6 gene-category'),
        ((0.08, 0.36), 'Within-system labels\nHigh vs low performance\nrelative to system median'),
        ((0.08, 0.17), 'Consensus RF\n500 trees, max depth 5\nbalanced bootstrap sampling'),
    ]
    for (x, y0), text in boxes:
        rect = plt.Rectangle((x, y0), 0.72, 0.13, facecolor='#f8fafc', edgecolor='#334155', linewidth=1.5)
        ax0.add_patch(rect)
        ax0.text(x + 0.36, y0 + 0.065, text, ha='center', va='center', fontsize=10)
    for y0 in [0.72, 0.53, 0.34]:
        ax0.annotate('', xy=(0.44, y0), xytext=(0.44, y0 - 0.055), arrowprops=dict(arrowstyle='-|>', lw=1.5, color='#334155'))

    cv_auc = roc_auc_score(y, score)
    fpr, tpr, _ = roc_curve(y, score)
    ax1.plot(fpr, tpr, color='#be123c', lw=2.2, label=f'LOSO consensus ROC, AUC={cv_auc:.3f}')
    ax1.plot([0, 1], [0, 1], color='#94a3b8', lw=1, ls='--')
    ax1.set_xlabel('False positive rate')
    ax1.set_ylabel('True positive rate')
    ax1.set_title('Leave-one-system-out ROC', fontweight='bold')
    ax1.legend(loc='lower right', frameon=False)
    ax1.grid(alpha=0.20)

    ordered = auc_df.set_index('held_out_dataset_system').reindex(SYSTEM_ORDER).reset_index()
    colors = ['#2563eb' if v >= 0.5 else '#dc2626' for v in ordered['auc']]
    ax2.barh(np.arange(len(ordered)), ordered['auc'], color=colors, alpha=0.85)
    ax2.axvline(0.5, color='#334155', lw=1, ls='--')
    ax2.set_yticks(np.arange(len(ordered)))
    ax2.set_yticklabels(ordered['held_out_dataset_system'], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1)
    ax2.set_xlabel('Held-out AUC')
    ax2.set_title('Consensus transfer by held-out system', fontweight='bold')
    for i, row in ordered.iterrows():
        ax2.text(min(row['auc'] + 0.02, 0.96), i, f"{row['auc']:.2f}", va='center', fontsize=8)
    ax2.grid(axis='x', alpha=0.20)

    fig.text(
        0.5, 0.02,
        f"Full-model OOB score={full_model.oob_score_:.3f}. Labels are defined within each system, then pooled for consensus training.",
        ha='center', fontsize=9, color='#475569',
    )


def plot_importance_page(fig, importance):
    ax = fig.add_subplot(111)
    imp = importance.sort_values('importance', ascending=True)
    colors = ['#2563eb' if f.startswith(('Mito', 'Nucleus', 'Nucleolus', 'RNP', 'Cytosol', 'Cytoskeleton', 'Plasma', 'Endomembrane', 'Extracellular')) else '#be123c' for f in imp['feature_label']]
    ax.barh(imp['feature_label'], imp['importance'], color=colors, alpha=0.88)
    ax.set_xlabel('Mean decrease in impurity')
    ax.set_title('Consensus random forest feature importance', fontsize=15, fontweight='bold')
    ax.grid(axis='x', alpha=0.20)
    for i, value in enumerate(imp['importance']):
        ax.text(value + 0.003, i, f'{value:.3f}', va='center', fontsize=8)
    ax.set_xlim(0, max(imp['importance'].max() * 1.18, 0.05))
    fig.text(
        0.5, 0.025,
        'Blue bars are original cellular/component features; red bars are added gene-category features.',
        ha='center', fontsize=9, color='#475569',
    )


def plot_tree_page(fig, full_model):
    ax = fig.add_subplot(111)
    rf = full_model
    tree = min(rf.estimators_, key=lambda estimator: estimator.tree_.node_count)
    plot_tree(
        tree,
        feature_names=[FEATURE_LABELS[f] for f in FEATURES],
        class_names=['Low reliability', 'High reliability'],
        filled=True,
        rounded=True,
        impurity=False,
        proportion=True,
        fontsize=7,
        ax=ax,
    )
    ax.set_title(
        'Representative consensus random forest tree with terminal reliability calls',
        fontsize=15,
        fontweight='bold',
        pad=14,
    )
    legend_items = [
        plt.Line2D([0], [0], marker='s', color='w', label='Terminal node predicts low reliability', markerfacecolor='#93c5fd', markersize=12),
        plt.Line2D([0], [0], marker='s', color='w', label='Terminal node predicts high reliability', markerfacecolor='#fca5a5', markersize=12),
    ]
    ax.legend(handles=legend_items, loc='lower center', bbox_to_anchor=(0.5, -0.03), ncol=2, frameon=False, fontsize=9)
    fig.text(
        0.5, 0.02,
        'This is the most compact tree from the 500-tree consensus forest, shown without truncation. Terminal nodes labeled High reliability indicate feature combinations predicted to have above-median perturbation prediction performance; Low reliability indicates below-median performance.',
        ha='center', fontsize=9, color='#475569',
    )


def main():
    data = pd.read_csv(INPUT_DATA)
    missing = sorted(set(['dataset_system', 'query', 'performance'] + FEATURES) - set(data.columns))
    if missing:
        raise ValueError(f'Missing required columns in {INPUT_DATA}: {missing}')

    data = add_within_system_labels(data)
    auc_df, pred_df, y_cv, score_cv = leave_one_system_out(data)
    full_model, importance = fit_full_consensus(data)
    combinations = summarize_feature_combinations(data, full_model)

    auc_df.to_csv(OUTPUT_SYSTEM_CSV, index=False)
    pred_df.to_csv(OUTPUT_PREDICTIONS_CSV, index=False)
    importance.to_csv(OUTPUT_IMPORTANCE_CSV, index=False)
    combinations.to_csv(OUTPUT_COMBINATIONS_CSV, index=False)

    with PdfPages(OUTPUT_PDF) as pdf:
        fig = plt.figure(figsize=(13, 8.5))
        plot_summary_page(fig, auc_df, y_cv, score_cv, full_model)
        pdf.savefig(fig, bbox_inches='tight')
        fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches='tight')
        plt.close(fig)

        fig = plt.figure(figsize=(10.5, 8.5))
        plot_importance_page(fig, importance)
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

        fig = plt.figure(figsize=(22, 12))
        plot_tree_page(fig, full_model)
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

    print(f"Saved consensus figure to '{OUTPUT_PDF}'")
    print(f"Saved preview to '{OUTPUT_PNG}'")
    print(f"Saved held-out AUC table to '{OUTPUT_SYSTEM_CSV}'")
    print(f"Saved predictions to '{OUTPUT_PREDICTIONS_CSV}'")
    print(f"Saved feature importances to '{OUTPUT_IMPORTANCE_CSV}'")
    print(f"Saved high-reliability combinations to '{OUTPUT_COMBINATIONS_CSV}'")
    print(f"Leave-one-system-out pooled AUC: {roc_auc_score(y_cv, score_cv):.3f}")
    print(f"Full consensus OOB score: {full_model.oob_score_:.3f}")


if __name__ == '__main__':
    main()
