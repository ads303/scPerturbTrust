import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_SEED = 42
BOOTSTRAP_REPEATS = 1000
PERMUTATION_REPEATS = 2000
PERMUTATION_IMPORTANCE_REPEATS = 100
CV_SPLITS = 5

VINCENT_PATH = r'..\results\results_PearsonRwFeatures_62genes_pointEst_top200.csv'
ADITYA_PATH = r'../results/df_scgpt_with_string_thresholds_and_genaishap_features_FULL.csv'

COMMON_FEATURES = [
    'is_mitochondrial',
    'is_nucleus_chromatin',
    'is_nucleolus_nuclear_body',
    'is_rnp_translation_complex',
    'is_cytosol_cytoplasm',
    'is_cytoskeleton_centrosome',
    'is_plasma_membrane_surface',
    'is_endomembrane_vesicle',
    'is_extracellular_matrix',
]

DISPLAY_NAMES = {
    'is_mitochondrial': 'Mitochondrial',
    'is_nucleus_chromatin': 'Nucleus/chromatin',
    'is_nucleolus_nuclear_body': 'Nucleolus/nuclear body',
    'is_rnp_translation_complex': 'RNP/translation complex',
    'is_cytosol_cytoplasm': 'Cytosol/cytoplasm',
    'is_cytoskeleton_centrosome': 'Cytoskeleton/centrosome',
    'is_plasma_membrane_surface': 'Plasma membrane/surface',
    'is_endomembrane_vesicle': 'Endomembrane/vesicle',
    'is_extracellular_matrix': 'Extracellular matrix',
    'string_degree': 'STRING degree',
    'tf_target_count': 'TF target count',
    'string_neighborhood_degree_sum_thr_0.9': 'STRING neighborhood degree',
    'tf_target_count_sum_collectri': 'CollecTRI TF target count',
}

THRESHOLDS = [
    ('median', 0.50),
    ('top_tertile', 2 / 3),
    ('top_quartile', 0.75),
]


def build_model(model_name):
    if model_name == 'LASSO':
        clf = LogisticRegression(
            solver='liblinear',
            C=1.0,
            l1_ratio=1,
            random_state=RANDOM_SEED,
            max_iter=5000,
        )
    elif model_name == 'Random forest':
        clf = RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_SEED,
            max_depth=5,
        )
    else:
        raise ValueError(f'Unknown model: {model_name}')

    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf', clf),
    ])


def make_target(values, quantile):
    cutoff = np.quantile(values, quantile)
    return (values > cutoff).astype(int), cutoff


def specificity_score(y_true, y_pred):
    labels = [0, 1]
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=labels).ravel()
    denom = tn + fp
    return tn / denom if denom else np.nan


def classification_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        'roc_auc': roc_auc_score(y_true, y_prob),
        'pr_auc': average_precision_score(y_true, y_prob),
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall_sensitivity': recall_score(y_true, y_pred, zero_division=0),
        'specificity': specificity_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }


def bootstrap_auc_ci(y_true, y_prob, repeats=BOOTSTRAP_REPEATS):
    rng = np.random.default_rng(RANDOM_SEED)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    scores = []

    for _ in range(repeats):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_true[idx], y_prob[idx]))

    return np.percentile(scores, [2.5, 97.5])


def bootstrap_auc_difference_ci(y_true, prob_lasso, prob_rf, repeats=BOOTSTRAP_REPEATS):
    rng = np.random.default_rng(RANDOM_SEED)
    y_true = np.asarray(y_true)
    prob_lasso = np.asarray(prob_lasso)
    prob_rf = np.asarray(prob_rf)
    diffs = []

    for _ in range(repeats):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y_true[idx], prob_lasso[idx]) - roc_auc_score(y_true[idx], prob_rf[idx]))

    return np.percentile(diffs, [2.5, 97.5])


def permutation_auc_test(y_true, y_prob, repeats=PERMUTATION_REPEATS):
    rng = np.random.default_rng(RANDOM_SEED)
    observed = roc_auc_score(y_true, y_prob)
    null_scores = []
    y_true = np.asarray(y_true)

    for _ in range(repeats):
        shuffled = rng.permutation(y_true)
        null_scores.append(roc_auc_score(shuffled, y_prob))

    null_scores = np.asarray(null_scores)
    p_value = (np.sum(null_scores >= observed) + 1) / (len(null_scores) + 1)
    return observed, p_value, null_scores.mean(), np.percentile(null_scores, [2.5, 97.5])


def oof_predictions(model_name, X, y):
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    model = build_model(model_name)
    return cross_val_predict(model, X, y, cv=cv, method='predict_proba', n_jobs=-1)[:, 1]


def fit_transfer(model_name, X_train, y_train, X_test):
    model = build_model(model_name)
    model.fit(X_train, y_train)
    return model, model.predict_proba(X_test)[:, 1]


def add_metric_row(rows, analysis, dataset, train_dataset, test_dataset, model_name, y_true, y_prob):
    metrics = classification_metrics(y_true, y_prob)
    ci_low, ci_high = bootstrap_auc_ci(y_true, y_prob)
    row = {
        'analysis': analysis,
        'dataset': dataset,
        'train_dataset': train_dataset,
        'test_dataset': test_dataset,
        'model': model_name,
        'auc_ci_low': ci_low,
        'auc_ci_high': ci_high,
        'n': len(y_true),
        'positive_fraction': np.mean(y_true),
    }
    row.update(metrics)
    rows.append(row)


def lasso_coefficients(model, feature_names):
    scaler = model.named_steps['scaler']
    clf = model.named_steps['clf']
    # Coefficients are on standardized variables, so they are comparable within model.
    del scaler
    return pd.DataFrame({
        'feature': feature_names,
        'feature_label': [DISPLAY_NAMES.get(name, name) for name in feature_names],
        'coefficient': clf.coef_.ravel(),
    })


def rf_permutation_table(model, X, y, dataset, feature_names):
    result = permutation_importance(
        model,
        X,
        y,
        scoring='roc_auc',
        n_repeats=PERMUTATION_IMPORTANCE_REPEATS,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    return pd.DataFrame({
        'dataset': dataset,
        'feature': feature_names,
        'feature_label': [DISPLAY_NAMES.get(name, name) for name in feature_names],
        'permutation_importance_mean_auc_drop': result.importances_mean,
        'permutation_importance_sd': result.importances_std,
    }).sort_values('permutation_importance_mean_auc_drop', ascending=False)


def model_signed_feature_effect(model, X, feature_names):
    prob = model.predict_proba(X)[:, 1]
    rows = []
    for idx, feature in enumerate(feature_names):
        present = X[:, idx] > 0
        if present.sum() == 0 or (~present).sum() == 0:
            effect = np.nan
        else:
            effect = prob[present].mean() - prob[~present].mean()
        rows.append((feature, effect))
    return dict(rows)


def feature_consistency(df_vincent, df_aditya, y_vincent, y_aditya):
    X_v = df_vincent[COMMON_FEATURES].fillna(0).values
    X_a = df_aditya[COMMON_FEATURES].fillna(0).values

    rows = []
    fitted = {}
    for dataset, X, y in [('Vincent', X_v, y_vincent), ('Aditya', X_a, y_aditya)]:
        lasso = build_model('LASSO')
        rf = build_model('Random forest')
        lasso.fit(X, y)
        rf.fit(X, y)
        fitted[(dataset, 'LASSO')] = lasso
        fitted[(dataset, 'Random forest')] = rf

        coef = dict(zip(COMMON_FEATURES, lasso.named_steps['clf'].coef_.ravel()))
        rf_effect = model_signed_feature_effect(rf, X, COMMON_FEATURES)
        for idx, feature in enumerate(COMMON_FEATURES):
            high_mean = X[y == 1, idx].mean()
            low_mean = X[y == 0, idx].mean()
            rows.append({
                'dataset': dataset,
                'feature': feature,
                'feature_label': DISPLAY_NAMES[feature],
                'high_minus_low_feature_prevalence': high_mean - low_mean,
                'lasso_coefficient': coef[feature],
                'lasso_direction': np.sign(coef[feature]),
                'rf_prediction_effect_present_minus_absent': rf_effect[feature],
                'rf_prediction_direction': np.sign(rf_effect[feature]) if not np.isnan(rf_effect[feature]) else np.nan,
            })

    long_df = pd.DataFrame(rows)
    wide = []
    for feature in COMMON_FEATURES:
        v = long_df[(long_df['dataset'] == 'Vincent') & (long_df['feature'] == feature)].iloc[0]
        a = long_df[(long_df['dataset'] == 'Aditya') & (long_df['feature'] == feature)].iloc[0]
        wide.append({
            'feature': feature,
            'feature_label': DISPLAY_NAMES[feature],
            'vincent_high_minus_low_prevalence': v['high_minus_low_feature_prevalence'],
            'aditya_high_minus_low_prevalence': a['high_minus_low_feature_prevalence'],
            'prevalence_direction_consistent': np.sign(v['high_minus_low_feature_prevalence']) == np.sign(a['high_minus_low_feature_prevalence']),
            'vincent_lasso_coefficient': v['lasso_coefficient'],
            'aditya_lasso_coefficient': a['lasso_coefficient'],
            'lasso_direction_consistent': np.sign(v['lasso_coefficient']) == np.sign(a['lasso_coefficient']),
            'vincent_rf_prediction_effect': v['rf_prediction_effect_present_minus_absent'],
            'aditya_rf_prediction_effect': a['rf_prediction_effect_present_minus_absent'],
            'rf_prediction_direction_consistent': np.sign(v['rf_prediction_effect_present_minus_absent']) == np.sign(a['rf_prediction_effect_present_minus_absent']),
        })
    return long_df, pd.DataFrame(wide), fitted


def threshold_sensitivity(df_vincent, df_aditya):
    X_v = df_vincent[COMMON_FEATURES].fillna(0).values
    X_a = df_aditya[COMMON_FEATURES].fillna(0).values
    rows = []

    for label, quantile in THRESHOLDS:
        y_v, cutoff_v = make_target(df_vincent['r_all'].values, quantile)
        y_a, cutoff_a = make_target(df_aditya['pearson_corr'].values, quantile)

        for model_name in ['LASSO', 'Random forest']:
            prob_v_oof = oof_predictions(model_name, X_v, y_v)
            prob_a_oof = oof_predictions(model_name, X_a, y_a)
            add_metric_row(rows, f'threshold_{label}_within_oof', 'Vincent', 'Vincent', 'Vincent', model_name, y_v, prob_v_oof)
            add_metric_row(rows, f'threshold_{label}_within_oof', 'Aditya', 'Aditya', 'Aditya', model_name, y_a, prob_a_oof)

            _, prob_v_to_a = fit_transfer(model_name, X_v, y_v, X_a)
            _, prob_a_to_v = fit_transfer(model_name, X_a, y_a, X_v)
            add_metric_row(rows, f'threshold_{label}_transfer', 'Aditya', 'Vincent', 'Aditya', model_name, y_a, prob_v_to_a)
            add_metric_row(rows, f'threshold_{label}_transfer', 'Vincent', 'Aditya', 'Vincent', model_name, y_v, prob_a_to_v)

        rows[-4]['vincent_cutoff'] = cutoff_v
        rows[-4]['aditya_cutoff'] = cutoff_a

    return pd.DataFrame(rows)


def plot_results(model_comparison, auc_diff, permutation_tests, consistency_wide, threshold_df):
    with PdfPages('classifier_followup_analyses.pdf') as pdf:
        fig, ax = plt.subplots(figsize=(11, 6.5))
        plot_df = model_comparison.copy()
        plot_df['comparison'] = plot_df['analysis'] + ': ' + plot_df['train_dataset'] + ' to ' + plot_df['test_dataset']
        pivot = plot_df.pivot_table(index='comparison', columns='model', values='roc_auc')
        pivot.plot(kind='barh', ax=ax, color=['#2563eb', '#16a34a'])
        ax.axvline(0.5, color='#64748b', linestyle='--', linewidth=1)
        ax.set_xlabel('ROC AUC')
        ax.set_ylabel('')
        ax.set_title('LASSO vs random forest classifier performance', fontweight='bold')
        ax.grid(axis='x', alpha=0.25)
        ax.legend(title='')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].barh(
            auc_diff['comparison'],
            auc_diff['auc_difference_lasso_minus_random_forest'],
            color='#7c3aed',
        )
        axes[0].axvline(0, color='#64748b', linestyle='--', linewidth=1)
        axes[0].set_xlabel('AUC difference, LASSO minus RF')
        axes[0].set_title('Paired bootstrap AUC differences', fontweight='bold')
        axes[0].grid(axis='x', alpha=0.25)

        perm_plot = permutation_tests.copy()
        axes[1].barh(
            perm_plot['model'] + ': ' + perm_plot['train_dataset'] + ' to ' + perm_plot['test_dataset'],
            perm_plot['p_value_auc_greater_than_0_5'],
            color='#0891b2',
        )
        axes[1].axvline(0.05, color='#b91c1c', linestyle='--', linewidth=1)
        axes[1].set_xlabel('Permutation p-value')
        axes[1].set_title('Transfer AUC above 0.5', fontweight='bold')
        axes[1].grid(axis='x', alpha=0.25)
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 6.5))
        heat = consistency_wide.set_index('feature_label')[
            [
                'vincent_lasso_coefficient',
                'aditya_lasso_coefficient',
                'vincent_rf_prediction_effect',
                'aditya_rf_prediction_effect',
            ]
        ]
        heat = heat.apply(lambda col: col / max(abs(col).max(), 1e-12), axis=0)
        im = ax.imshow(heat.values, aspect='auto', cmap='coolwarm', vmin=-1, vmax=1)
        ax.set_xticks(range(len(heat.columns)))
        ax.set_xticklabels(
            ['Vincent LASSO', 'Aditya LASSO', 'Vincent RF effect', 'Aditya RF effect'],
            rotation=30,
            ha='right',
        )
        ax.set_yticks(range(len(heat.index)))
        ax.set_yticklabels(heat.index)
        ax.set_title('Feature-direction consistency across datasets', fontweight='bold')
        fig.colorbar(im, ax=ax, label='Column-scaled signed effect')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
        for ax, analysis_kind in zip(axes, ['within_oof', 'transfer']):
            subset = threshold_df[threshold_df['analysis'].str.contains(analysis_kind)].copy()
            subset['threshold'] = (
                subset['analysis']
                .str.replace('threshold_', '', regex=False)
                .str.replace('_within_oof', '', regex=False)
                .str.replace('_transfer', '', regex=False)
            )
            subset['line'] = subset['model'] + ': ' + subset['train_dataset'] + ' to ' + subset['test_dataset']
            for line, line_df in subset.groupby('line'):
                line_df = line_df.set_index('threshold').reindex([x[0] for x in THRESHOLDS])
                ax.plot(
                    [x[0] for x in THRESHOLDS],
                    line_df['roc_auc'],
                    marker='o',
                    linewidth=1.6,
                    label=line,
                )
            ax.axhline(0.5, color='#64748b', linestyle='--', linewidth=1)
            ax.set_ylim(0.35, 1.0)
            ax.set_title('Within-dataset OOF' if analysis_kind == 'within_oof' else 'Cross-dataset transfer', fontweight='bold')
            ax.set_xlabel('High-performance threshold')
            ax.grid(axis='y', alpha=0.25)
        axes[0].set_ylabel('ROC AUC')
        axes[1].legend(fontsize=7, loc='center left', bbox_to_anchor=(1.0, 0.5))
        fig.suptitle('Threshold sensitivity analysis', fontweight='bold')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)


def write_summary(model_comparison, auc_diff, permutation_tests, consistency_wide, threshold_df):
    lines = []
    lines.append('Classifier follow-up analyses summary')
    lines.append('')
    lines.append('1. LASSO vs random forest comparison')
    for _, row in model_comparison.iterrows():
        lines.append(
            f"- {row['analysis']} {row['train_dataset']} to {row['test_dataset']} "
            f"{row['model']}: ROC AUC={row['roc_auc']:.4f}, PR AUC={row['pr_auc']:.4f}, "
            f"balanced accuracy={row['balanced_accuracy']:.4f}"
        )
    lines.append('')
    lines.append('2. Paired AUC differences')
    for _, row in auc_diff.iterrows():
        lines.append(
            f"- {row['comparison']}: LASSO minus RF AUC={row['auc_difference_lasso_minus_random_forest']:.4f} "
            f"(95% bootstrap CI {row['ci_low']:.4f} to {row['ci_high']:.4f})"
        )
    lines.append('')
    lines.append('3. Transfer permutation tests')
    for _, row in permutation_tests.iterrows():
        lines.append(
            f"- {row['model']} {row['train_dataset']} to {row['test_dataset']}: "
            f"observed AUC={row['observed_auc']:.4f}, p={row['p_value_auc_greater_than_0_5']:.4f}"
        )
    lines.append('')
    lines.append('4. Feature direction consistency')
    lasso_consistent = consistency_wide['lasso_direction_consistent'].sum()
    rf_consistent = consistency_wide['rf_prediction_direction_consistent'].sum()
    lines.append(f"- LASSO directions were consistent for {lasso_consistent}/{len(consistency_wide)} shared features.")
    lines.append(f"- RF signed prediction effects were consistent for {rf_consistent}/{len(consistency_wide)} shared features.")
    lines.append('')
    lines.append('5. Threshold sensitivity')
    for threshold in [x[0] for x in THRESHOLDS]:
        subset = threshold_df[threshold_df['analysis'].str.contains(f'threshold_{threshold}_transfer')]
        best = subset.sort_values('roc_auc', ascending=False).iloc[0]
        lines.append(
            f"- At {threshold}, strongest transfer was {best['model']} "
            f"{best['train_dataset']} to {best['test_dataset']} with AUC={best['roc_auc']:.4f}."
        )

    with open('classifier_followup_analyses_summary.txt', 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')


def main():
    df_vincent = pd.read_csv(VINCENT_PATH)
    df_aditya = pd.read_csv(ADITYA_PATH)

    vincent_full_features = COMMON_FEATURES + ['string_degree', 'tf_target_count']
    aditya_full_features = COMMON_FEATURES + ['string_neighborhood_degree_sum_thr_0.9', 'tf_target_count_sum_collectri']

    X_v_full = df_vincent[vincent_full_features].fillna(0).values
    X_a_full = df_aditya[aditya_full_features].fillna(0).values
    X_v_common = df_vincent[COMMON_FEATURES].fillna(0).values
    X_a_common = df_aditya[COMMON_FEATURES].fillna(0).values

    y_v, cutoff_v = make_target(df_vincent['r_all'].values, 0.50)
    y_a, cutoff_a = make_target(df_aditya['pearson_corr'].values, 0.50)

    rows = []
    prediction_store = {}
    fitted_common = {}

    for model_name in ['LASSO', 'Random forest']:
        prob_v_oof = oof_predictions(model_name, X_v_full, y_v)
        prob_a_oof = oof_predictions(model_name, X_a_full, y_a)
        prediction_store[('within_oof', 'Vincent', 'Vincent', model_name)] = (y_v, prob_v_oof)
        prediction_store[('within_oof', 'Aditya', 'Aditya', model_name)] = (y_a, prob_a_oof)
        add_metric_row(rows, 'within_oof', 'Vincent', 'Vincent', 'Vincent', model_name, y_v, prob_v_oof)
        add_metric_row(rows, 'within_oof', 'Aditya', 'Aditya', 'Aditya', model_name, y_a, prob_a_oof)

        model_v_to_a, prob_v_to_a = fit_transfer(model_name, X_v_common, y_v, X_a_common)
        model_a_to_v, prob_a_to_v = fit_transfer(model_name, X_a_common, y_a, X_v_common)
        fitted_common[(model_name, 'Vincent')] = model_v_to_a
        fitted_common[(model_name, 'Aditya')] = model_a_to_v
        prediction_store[('transfer', 'Vincent', 'Aditya', model_name)] = (y_a, prob_v_to_a)
        prediction_store[('transfer', 'Aditya', 'Vincent', model_name)] = (y_v, prob_a_to_v)
        add_metric_row(rows, 'transfer', 'Aditya', 'Vincent', 'Aditya', model_name, y_a, prob_v_to_a)
        add_metric_row(rows, 'transfer', 'Vincent', 'Aditya', 'Vincent', model_name, y_v, prob_a_to_v)

    model_comparison = pd.DataFrame(rows)
    model_comparison['vincent_median_cutoff_r_all'] = cutoff_v
    model_comparison['aditya_median_cutoff_pearson_corr'] = cutoff_a

    diff_rows = []
    comparisons = [
        ('within_oof', 'Vincent', 'Vincent'),
        ('within_oof', 'Aditya', 'Aditya'),
        ('transfer', 'Vincent', 'Aditya'),
        ('transfer', 'Aditya', 'Vincent'),
    ]
    for analysis, train_dataset, test_dataset in comparisons:
        y_true, prob_lasso = prediction_store[(analysis, train_dataset, test_dataset, 'LASSO')]
        _, prob_rf = prediction_store[(analysis, train_dataset, test_dataset, 'Random forest')]
        diff = roc_auc_score(y_true, prob_lasso) - roc_auc_score(y_true, prob_rf)
        low, high = bootstrap_auc_difference_ci(y_true, prob_lasso, prob_rf)
        diff_rows.append({
            'analysis': analysis,
            'train_dataset': train_dataset,
            'test_dataset': test_dataset,
            'comparison': f'{analysis}: {train_dataset} to {test_dataset}',
            'auc_difference_lasso_minus_random_forest': diff,
            'ci_low': low,
            'ci_high': high,
        })
    auc_diff = pd.DataFrame(diff_rows)

    permutation_rows = []
    for model_name in ['LASSO', 'Random forest']:
        for train_dataset, test_dataset in [('Vincent', 'Aditya'), ('Aditya', 'Vincent')]:
            y_true, prob = prediction_store[('transfer', train_dataset, test_dataset, model_name)]
            observed, p_value, null_mean, null_ci = permutation_auc_test(y_true, prob)
            permutation_rows.append({
                'model': model_name,
                'train_dataset': train_dataset,
                'test_dataset': test_dataset,
                'observed_auc': observed,
                'p_value_auc_greater_than_0_5': p_value,
                'null_auc_mean': null_mean,
                'null_auc_ci_low': null_ci[0],
                'null_auc_ci_high': null_ci[1],
                'n_permutations': PERMUTATION_REPEATS,
            })
    permutation_tests = pd.DataFrame(permutation_rows)

    consistency_long, consistency_wide, _ = feature_consistency(df_vincent, df_aditya, y_v, y_a)

    rf_perm_v = rf_permutation_table(
        fitted_common[('Random forest', 'Vincent')],
        X_v_common,
        y_v,
        'Vincent-trained RF',
        COMMON_FEATURES,
    )
    rf_perm_a = rf_permutation_table(
        fitted_common[('Random forest', 'Aditya')],
        X_a_common,
        y_a,
        'Aditya-trained RF',
        COMMON_FEATURES,
    )
    rf_permutation_importance = pd.concat([rf_perm_v, rf_perm_a], ignore_index=True)

    lasso_coef_rows = []
    for dataset, X, y in [('Vincent', X_v_common, y_v), ('Aditya', X_a_common, y_a)]:
        model = build_model('LASSO')
        model.fit(X, y)
        coef = lasso_coefficients(model, COMMON_FEATURES)
        coef.insert(0, 'dataset', dataset)
        lasso_coef_rows.append(coef)
    lasso_coefficients_df = pd.concat(lasso_coef_rows, ignore_index=True)

    threshold_df = threshold_sensitivity(df_vincent, df_aditya)

    model_comparison.to_csv('classifier_model_comparison.csv', index=False)
    auc_diff.to_csv('classifier_auc_difference_bootstrap.csv', index=False)
    permutation_tests.to_csv('classifier_transfer_permutation_tests.csv', index=False)
    consistency_long.to_csv('classifier_feature_direction_consistency_long.csv', index=False)
    consistency_wide.to_csv('classifier_feature_direction_consistency.csv', index=False)
    rf_permutation_importance.to_csv('classifier_rf_permutation_importance.csv', index=False)
    lasso_coefficients_df.to_csv('classifier_lasso_coefficients.csv', index=False)
    threshold_df.to_csv('classifier_threshold_sensitivity.csv', index=False)

    plot_results(model_comparison, auc_diff, permutation_tests, consistency_wide, threshold_df)
    write_summary(model_comparison, auc_diff, permutation_tests, consistency_wide, threshold_df)

    print('Saved classifier_model_comparison.csv')
    print('Saved classifier_auc_difference_bootstrap.csv')
    print('Saved classifier_transfer_permutation_tests.csv')
    print('Saved classifier_feature_direction_consistency.csv')
    print('Saved classifier_rf_permutation_importance.csv')
    print('Saved classifier_lasso_coefficients.csv')
    print('Saved classifier_threshold_sensitivity.csv')
    print('Saved classifier_followup_analyses.pdf')
    print('Saved classifier_followup_analyses_summary.txt')


if __name__ == '__main__':
    main()
