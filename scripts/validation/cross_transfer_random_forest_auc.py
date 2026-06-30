import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage, leaves_list
from scipy.spatial.distance import pdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve


RANDOM_SEED = 42
INPUT_DATA = 'combined_query_features_model_data.csv'

OUTPUT_PDF = 'cross_transfer_random_forest_auc.pdf'
OUTPUT_PNG = 'cross_transfer_random_forest_auc_heatmap.png'
OUTPUT_CLUSTERED_PNG = 'cross_transfer_random_forest_auc_clustered_heatmap.png'
OUTPUT_CSV = 'cross_transfer_random_forest_auc.csv'
OUTPUT_PREDICTIONS_CSV = 'cross_transfer_random_forest_predictions.csv'
OUTPUT_CLUSTER_ORDER_CSV = 'cross_transfer_random_forest_cluster_order.csv'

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


def make_model():
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=5,
        min_samples_leaf=3,
        class_weight='balanced_subsample',
        random_state=RANDOM_SEED,
        n_jobs=1,
    )


def add_within_system_labels(data):
    data = data.copy()
    medians = data.groupby('dataset_system')['performance'].transform('median')
    data['system_median_performance'] = medians
    data['high_performance'] = (data['performance'] > medians).astype(int)
    return data


def compute_cross_transfer(data):
    rows = []
    prediction_rows = []

    for train_system in SYSTEM_ORDER:
        train = data[data['dataset_system'] == train_system].copy()
        X_train = train[FEATURES].astype(float).values
        y_train = train['high_performance'].astype(int).values

        model = make_model()
        model.fit(X_train, y_train)

        for test_system in SYSTEM_ORDER:
            test = data[data['dataset_system'] == test_system].copy()
            X_test = test[FEATURES].astype(float).values
            y_test = test['high_performance'].astype(int).values
            score = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, score)
            rows.append({
                'train_dataset_system': train_system,
                'test_dataset_system': test_system,
                'auc': auc,
                'n_train': int(len(train)),
                'n_test': int(len(test)),
                'test_positive_n': int(y_test.sum()),
                'test_negative_n': int((1 - y_test).sum()),
                'within_system': train_system == test_system,
            })
            pred = test[['dataset_system', 'query', 'performance', 'system_median_performance', 'high_performance']].copy()
            pred['train_dataset_system'] = train_system
            pred['test_dataset_system'] = test_system
            pred['rf_score'] = score
            prediction_rows.append(pred)

    return pd.DataFrame(rows), pd.concat(prediction_rows, ignore_index=True)


def auc_matrix(auc_df):
    return (
        auc_df
        .pivot(index='train_dataset_system', columns='test_dataset_system', values='auc')
        .reindex(index=SYSTEM_ORDER, columns=SYSTEM_ORDER)
    )


def plot_heatmap(ax, matrix):
    im = ax.imshow(matrix.values, cmap='RdBu_r', vmin=0.25, vmax=0.85, aspect='auto')
    ax.set_xticks(np.arange(len(SYSTEM_ORDER)))
    ax.set_xticklabels(SYSTEM_ORDER, rotation=35, ha='right', fontsize=8)
    ax.set_yticks(np.arange(len(SYSTEM_ORDER)))
    ax.set_yticklabels(SYSTEM_ORDER, fontsize=8)
    ax.set_xlabel('Test dataset-system pair')
    ax.set_ylabel('Train dataset-system pair')
    ax.set_title('Random forest cross-transfer AUC', fontsize=15, fontweight='bold')
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.iloc[i, j]
            color = 'white' if value < 0.40 or value > 0.70 else '#111827'
            weight = 'bold' if i == j else 'normal'
            ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=7, color=color, fontweight=weight)
    for k in range(len(SYSTEM_ORDER)):
        ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, edgecolor='black', linewidth=1.5))
    return im


def clustered_order(matrix):
    values = matrix.values.astype(float)
    row_dist = pdist(values, metric='correlation')
    col_dist = pdist(values.T, metric='correlation')
    row_linkage = linkage(row_dist, method='average')
    col_linkage = linkage(col_dist, method='average')
    row_order = leaves_list(row_linkage)
    col_order = leaves_list(col_linkage)
    return row_linkage, col_linkage, row_order, col_order


def plot_clustered_heatmap(fig, matrix):
    row_linkage, col_linkage, row_order, col_order = clustered_order(matrix)
    clustered = matrix.iloc[row_order, col_order]

    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[0.25, 1.0],
        height_ratios=[0.25, 1.0],
        wspace=0.02,
        hspace=0.02,
    )
    ax_col = fig.add_subplot(gs[0, 1])
    ax_row = fig.add_subplot(gs[1, 0])
    ax_heat = fig.add_subplot(gs[1, 1])

    dendrogram(
        col_linkage,
        ax=ax_col,
        no_labels=True,
        color_threshold=None,
        above_threshold_color='#334155',
        link_color_func=lambda _: '#334155',
    )
    ax_col.set_axis_off()

    dendrogram(
        row_linkage,
        ax=ax_row,
        orientation='left',
        no_labels=True,
        color_threshold=None,
        above_threshold_color='#334155',
        link_color_func=lambda _: '#334155',
    )
    ax_row.set_axis_off()

    im = ax_heat.imshow(clustered.values, cmap='RdBu_r', vmin=0.25, vmax=0.85, aspect='auto')
    ax_heat.set_xticks(np.arange(clustered.shape[1]))
    ax_heat.set_xticklabels(clustered.columns, rotation=35, ha='right', fontsize=8)
    ax_heat.set_yticks(np.arange(clustered.shape[0]))
    ax_heat.set_yticklabels(clustered.index, fontsize=8)
    ax_heat.set_xlabel('Clustered test dataset-system pair')
    ax_heat.set_ylabel('Clustered train dataset-system pair')
    ax_heat.set_title('Hierarchically clustered cross-transfer AUC', fontsize=15, fontweight='bold', pad=18)
    for i in range(clustered.shape[0]):
        for j in range(clustered.shape[1]):
            value = clustered.iloc[i, j]
            color = 'white' if value < 0.40 or value > 0.70 else '#111827'
            ax_heat.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=7, color=color)

    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.02)
    cbar.set_label('AUC')
    return clustered, row_linkage, col_linkage


def plot_sorted_transfer(ax, auc_df):
    transfer = auc_df[~auc_df['within_system']].copy()
    summary = (
        transfer.groupby('train_dataset_system')
        .agg(mean_transfer_auc=('auc', 'mean'), median_transfer_auc=('auc', 'median'))
        .reindex(SYSTEM_ORDER)
        .reset_index()
        .sort_values('mean_transfer_auc')
    )
    ax.barh(summary['train_dataset_system'], summary['mean_transfer_auc'], color='#2563eb', alpha=0.85)
    ax.axvline(0.5, color='#334155', lw=1, ls='--')
    ax.set_xlim(0.25, 0.85)
    ax.set_xlabel('Mean transfer AUC to other systems')
    ax.set_title('Average outgoing transfer', fontsize=13, fontweight='bold')
    ax.grid(axis='x', alpha=0.2)
    for i, value in enumerate(summary['mean_transfer_auc']):
        ax.text(value + 0.01, i, f'{value:.2f}', va='center', fontsize=8)


def plot_incoming_transfer(ax, auc_df):
    transfer = auc_df[~auc_df['within_system']].copy()
    summary = (
        transfer.groupby('test_dataset_system')
        .agg(mean_incoming_auc=('auc', 'mean'), median_incoming_auc=('auc', 'median'))
        .reindex(SYSTEM_ORDER)
        .reset_index()
        .sort_values('mean_incoming_auc')
    )
    ax.barh(summary['test_dataset_system'], summary['mean_incoming_auc'], color='#be123c', alpha=0.85)
    ax.axvline(0.5, color='#334155', lw=1, ls='--')
    ax.set_xlim(0.25, 0.85)
    ax.set_xlabel('Mean AUC from other training systems')
    ax.set_title('Average incoming transfer', fontsize=13, fontweight='bold')
    ax.grid(axis='x', alpha=0.2)
    for i, value in enumerate(summary['mean_incoming_auc']):
        ax.text(value + 0.01, i, f'{value:.2f}', va='center', fontsize=8)


def plot_roc_grid(fig, data, auc_df):
    axes = fig.subplots(2, 5).ravel()
    for ax, test_system in zip(axes, SYSTEM_ORDER):
        test_rows = data[data['dataset_system'] == test_system]
        y = test_rows['high_performance'].astype(int).values
        for train_system in SYSTEM_ORDER:
            # Scores are deterministic from the saved prediction table, but recomputing
            # here would be expensive; this page is filled by caller using a cache.
            pass
        ax.set_title(test_system, fontsize=10, fontweight='bold')


def plot_target_roc_page(fig, pred_df, auc_df):
    axes = fig.subplots(2, 5).ravel()
    colors = plt.cm.tab10(np.linspace(0, 1, len(SYSTEM_ORDER)))
    color_map = dict(zip(SYSTEM_ORDER, colors))

    for ax, test_system in zip(axes, SYSTEM_ORDER):
        target = pred_df[pred_df['test_dataset_system'] == test_system]
        y = target.drop_duplicates(['query', 'test_dataset_system'])[['query', 'high_performance']]
        for train_system in SYSTEM_ORDER:
            sub = target[target['train_dataset_system'] == train_system]
            y_true = sub['high_performance'].astype(int).values
            score = sub['rf_score'].astype(float).values
            fpr, tpr, _ = roc_curve(y_true, score)
            row = auc_df[
                (auc_df['train_dataset_system'] == train_system) &
                (auc_df['test_dataset_system'] == test_system)
            ].iloc[0]
            lw = 1.8 if train_system == test_system else 0.9
            alpha = 1.0 if train_system == test_system else 0.55
            label = f'{train_system} {row["auc"]:.2f}' if train_system == test_system else None
            ax.plot(fpr, tpr, color=color_map[train_system], lw=lw, alpha=alpha, label=label)
        ax.plot([0, 1], [0, 1], color='#94a3b8', lw=0.8, ls='--')
        ax.set_title(test_system, fontsize=9, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.15)
        ax.text(
            0.04, 0.93,
            f'n={len(y)}, pos={int(y["high_performance"].sum())}',
            transform=ax.transAxes,
            fontsize=7,
            va='top',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.5),
        )
    fig.text(0.5, 0.04, 'False positive rate', ha='center', fontsize=10)
    fig.text(0.02, 0.5, 'True positive rate', va='center', rotation='vertical', fontsize=10)
    fig.suptitle('Cross-transfer ROC curves grouped by test system', fontsize=15, fontweight='bold', y=0.98)


def main():
    data = pd.read_csv(INPUT_DATA)
    missing = sorted(set(['dataset_system', 'query', 'performance'] + FEATURES) - set(data.columns))
    if missing:
        raise ValueError(f'Missing required columns in {INPUT_DATA}: {missing}')

    data = add_within_system_labels(data)
    auc_df, pred_df = compute_cross_transfer(data)
    auc_df.to_csv(OUTPUT_CSV, index=False)
    pred_df.to_csv(OUTPUT_PREDICTIONS_CSV, index=False)

    matrix = auc_matrix(auc_df)
    row_linkage, col_linkage, row_order, col_order = clustered_order(matrix)
    cluster_order_df = pd.concat([
        pd.DataFrame({
            'axis': 'train_rows',
            'cluster_position': np.arange(1, len(row_order) + 1),
            'dataset_system': matrix.index[row_order],
        }),
        pd.DataFrame({
            'axis': 'test_columns',
            'cluster_position': np.arange(1, len(col_order) + 1),
            'dataset_system': matrix.columns[col_order],
        }),
    ], ignore_index=True)
    cluster_order_df.to_csv(OUTPUT_CLUSTER_ORDER_CSV, index=False)
    mean_transfer = auc_df.loc[~auc_df['within_system'], 'auc'].mean()
    median_transfer = auc_df.loc[~auc_df['within_system'], 'auc'].median()
    mean_within = auc_df.loc[auc_df['within_system'], 'auc'].mean()

    with PdfPages(OUTPUT_PDF) as pdf:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        im = plot_heatmap(ax, matrix)
        fig.colorbar(im, ax=ax, label='AUC')
        fig.text(
            0.5,
            0.02,
            f'Diagonal cells are within-system reference AUCs. Off-diagonal mean transfer AUC={mean_transfer:.3f}; median={median_transfer:.3f}; diagonal mean={mean_within:.3f}.',
            ha='center',
            fontsize=9,
            color='#475569',
        )
        pdf.savefig(fig, bbox_inches='tight')
        fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches='tight')
        plt.close(fig)

        fig = plt.figure(figsize=(12, 9))
        plot_clustered_heatmap(fig, matrix)
        fig.text(
            0.5,
            0.02,
            'Rows and columns are independently clustered using average-linkage hierarchical clustering on correlation distance of AUC transfer profiles.',
            ha='center',
            fontsize=9,
            color='#475569',
        )
        pdf.savefig(fig, bbox_inches='tight')
        fig.savefig(OUTPUT_CLUSTERED_PNG, dpi=300, bbox_inches='tight')
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        plot_sorted_transfer(axes[0], auc_df)
        plot_incoming_transfer(axes[1], auc_df)
        fig.suptitle('Summary of cross-system transferability', fontsize=15, fontweight='bold')
        fig.text(
            0.5,
            0.02,
            'Outgoing transfer asks which training systems produce classifiers that generalize; incoming transfer asks which test systems are easiest to predict from other systems.',
            ha='center',
            fontsize=9,
            color='#475569',
        )
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

        fig = plt.figure(figsize=(15, 7.8))
        plot_target_roc_page(fig, pred_df, auc_df)
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

    print(f"Saved cross-transfer AUC figure to '{OUTPUT_PDF}'")
    print(f"Saved heatmap preview to '{OUTPUT_PNG}'")
    print(f"Saved clustered heatmap preview to '{OUTPUT_CLUSTERED_PNG}'")
    print(f"Saved AUC table to '{OUTPUT_CSV}'")
    print(f"Saved predictions to '{OUTPUT_PREDICTIONS_CSV}'")
    print(f"Saved cluster order to '{OUTPUT_CLUSTER_ORDER_CSV}'")
    print(f"Off-diagonal mean transfer AUC: {mean_transfer:.3f}")
    print(f"Off-diagonal median transfer AUC: {median_transfer:.3f}")
    print(f"Diagonal mean within-system AUC: {mean_within:.3f}")


if __name__ == '__main__':
    main()
