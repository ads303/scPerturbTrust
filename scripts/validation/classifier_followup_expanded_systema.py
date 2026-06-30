import zipfile
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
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
BOOTSTRAP_REPEATS = 300
PERMUTATION_REPEATS = 500
CV_SPLITS = 5

VINCENT_PATH = r'..\results\results_PearsonRwFeatures_62genes_pointEst_top200.csv'
ADITYA_PATH = r'..\results\df_scgpt_with_string_thresholds_and_genaishap_features_FULL.csv'
ADAMSON_PATH = r'..\results\Adamson2016data_final_pergeneresponse_Systema.xlsx'
NORMAN_PATH = r'..\results\Norman2019data_final_pergeneresponse_Systema.xlsx'
FEATURE_MATRIX_PATH = r'..\results\all_human_genes_binary_feature_matrix.csv'

SYSTEMA_METRIC = 'pearson_delta'

OUTPUT_PREFIX = 'classifier_expanded_systema'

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
}

METHOD_LABELS = {
    'cpa': 'CPA',
    'gears': 'GEARS',
    'nonctl-mean': 'nonctrl-mean',
    'scgpt': 'scGPT',
}

SYSTEMA_WORKBOOKS = [
    ('Adamson', ADAMSON_PATH),
    ('Norman', NORMAN_PATH),
]

DATASET_ORDER = [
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

THRESHOLDS = [
    ('median', 0.50),
    ('top_tertile', 2 / 3),
    ('top_quartile', 0.75),
]


def read_xlsx_sheet_by_index(path, sheet_index):
    ns = {
        'm': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
        'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    }
    with zipfile.ZipFile(path) as zf:
        workbook = ET.fromstring(zf.read('xl/workbook.xml'))
        rels = ET.fromstring(zf.read('xl/_rels/workbook.xml.rels'))
        rid_to_target = {rel.attrib['Id']: rel.attrib['Target'] for rel in rels}
        sheet = list(workbook.find('m:sheets', ns))[sheet_index]
        rid = sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
        sheet_path = 'xl/' + rid_to_target[rid].lstrip('/')

        shared_strings = []
        if 'xl/sharedStrings.xml' in zf.namelist():
            shared_root = ET.fromstring(zf.read('xl/sharedStrings.xml'))
            for si in shared_root.findall('m:si', ns):
                shared_strings.append(
                    ''.join(
                        text.text or ''
                        for text in si.iter('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t')
                    )
                )

        def col_index(cell_ref):
            letters = ''.join(char for char in cell_ref if char.isalpha())
            idx = 0
            for letter in letters:
                idx = idx * 26 + ord(letter.upper()) - 64
            return idx - 1

        def cell_value(cell):
            value = cell.find('m:v', ns)
            if value is None:
                return None
            raw = value.text
            cell_type = cell.attrib.get('t')
            if cell_type == 's':
                return shared_strings[int(raw)]
            if cell_type == 'b':
                return raw == '1'
            try:
                return float(raw)
            except (TypeError, ValueError):
                return raw

        sheet_root = ET.fromstring(zf.read(sheet_path))
        rows = []
        max_col = -1
        for row in sheet_root.findall('.//m:sheetData/m:row', ns):
            values = {}
            for cell in row.findall('m:c', ns):
                idx = col_index(cell.attrib['r'])
                values[idx] = cell_value(cell)
                max_col = max(max_col, idx)
            rows.append([values.get(idx) for idx in range(max_col + 1)])

    return pd.DataFrame(rows[1:], columns=rows[0])


def normalize_gene(value):
    if pd.isna(value):
        return np.nan
    return str(value).strip().upper()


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
            n_jobs=-1,
        )
    else:
        raise ValueError(f'Unknown model: {model_name}')
    return Pipeline([('scaler', StandardScaler()), ('clf', clf)])


def make_target(values, quantile):
    values = np.asarray(values, dtype=float)
    cutoff = np.nanquantile(values, quantile)
    return (values > cutoff).astype(int), cutoff


def add_query_feature_annotations(df, annotations):
    expanded = df.copy()
    expanded['query_id'] = np.arange(len(expanded))
    expanded['gene'] = expanded['perturbation_genes'].astype(str).str.split(r'[;,+]')
    expanded = expanded.explode('gene')
    expanded['gene_key'] = expanded['gene'].map(normalize_gene)
    expanded = expanded[
        expanded['gene_key'].notna()
        & (expanded['gene_key'] != '')
        & (expanded['gene_key'] != 'CTRL')
    ]
    expanded = expanded.merge(annotations[['gene_key'] + COMMON_FEATURES], on='gene_key', how='left')
    query_features = expanded.groupby('query_id', as_index=False)[COMMON_FEATURES].max()
    annotated = df.copy()
    annotated['query_id'] = np.arange(len(annotated))
    return annotated.merge(query_features, on='query_id', how='left')


def load_datasets():
    feature_matrix = pd.read_csv(FEATURE_MATRIX_PATH)
    annotations = feature_matrix[['gene'] + COMMON_FEATURES].copy()
    annotations['gene_key'] = annotations['gene'].map(normalize_gene)
    annotations = annotations.drop_duplicates('gene_key')

    datasets = []

    aditya = pd.read_csv(ADITYA_PATH)
    datasets.append({
        'name': 'Aditya',
        'metric': 'pearson_corr',
        'df': aditya[COMMON_FEATURES + ['pearson_corr']].dropna().copy(),
    })

    vincent = pd.read_csv(VINCENT_PATH)
    datasets.append({
        'name': 'Vincent',
        'metric': 'r_all',
        'df': vincent[COMMON_FEATURES + ['r_all']].dropna().copy(),
    })

    for dataset_name, workbook_path in SYSTEMA_WORKBOOKS:
        systema = read_xlsx_sheet_by_index(workbook_path, sheet_index=1)
        systema['method'] = systema['method'].astype(str).str.lower().replace({'nonctrl-mean': 'nonctl-mean'})
        systema = systema[systema['method'].isin(METHOD_LABELS)].copy()
        systema = add_query_feature_annotations(systema, annotations)
        systema[SYSTEMA_METRIC] = pd.to_numeric(systema[SYSTEMA_METRIC], errors='coerce')

        for method, method_label in METHOD_LABELS.items():
            method_df = systema[systema['method'] == method].copy()
            agg_dict = {feature: 'max' for feature in COMMON_FEATURES}
            agg_dict[SYSTEMA_METRIC] = 'median'
            per_query = method_df.groupby('condition', as_index=False).agg(agg_dict)
            datasets.append({
                'name': f'{dataset_name} {method_label}',
                'metric': SYSTEMA_METRIC,
                'df': per_query[COMMON_FEATURES + [SYSTEMA_METRIC]].dropna().copy(),
            })

    return {dataset['name']: dataset for dataset in datasets}


def specificity_score(y_true, y_pred):
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tn / (tn + fp) if (tn + fp) else np.nan


def classification_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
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
    null_scores = np.empty(repeats)
    for i in range(repeats):
        null_scores[i] = roc_auc_score(rng.permutation(y_true), y_prob)
    p_value = (np.sum(null_scores >= observed) + 1) / (repeats + 1)
    return observed, p_value, null_scores.mean(), np.percentile(null_scores, [2.5, 97.5])


def oof_predictions(model_name, X, y):
    min_class_count = min(np.bincount(y))
    n_splits = min(CV_SPLITS, min_class_count)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    return cross_val_predict(build_model(model_name), X, y, cv=cv, method='predict_proba', n_jobs=-1)[:, 1], n_splits


def fit_transfer(model_name, X_train, y_train, X_test):
    model = build_model(model_name)
    model.fit(X_train, y_train)
    return model, model.predict_proba(X_test)[:, 1]


def dataset_xy(dataset, threshold_quantile):
    df = dataset['df']
    metric = dataset['metric']
    y, cutoff = make_target(df[metric].values, threshold_quantile)
    X = df[COMMON_FEATURES].astype(float).values
    return X, y, cutoff


def add_metric_row(
    rows,
    analysis,
    train_dataset,
    test_dataset,
    model_name,
    y_true,
    y_prob,
    threshold_label,
    cutoff,
    compute_ci=True,
):
    metrics = classification_metrics(y_true, y_prob)
    if compute_ci:
        ci_low, ci_high = bootstrap_auc_ci(y_true, y_prob)
    else:
        ci_low, ci_high = np.nan, np.nan
    row = {
        'analysis': analysis,
        'threshold': threshold_label,
        'train_dataset': train_dataset,
        'test_dataset': test_dataset,
        'model': model_name,
        'n': len(y_true),
        'n_positive': int(np.sum(y_true)),
        'positive_fraction': float(np.mean(y_true)),
        'test_cutoff': cutoff,
        'auc_ci_low': ci_low,
        'auc_ci_high': ci_high,
    }
    row.update(metrics)
    rows.append(row)


def signed_rf_effect(model, X):
    prob = model.predict_proba(X)[:, 1]
    effects = {}
    for idx, feature in enumerate(COMMON_FEATURES):
        present = X[:, idx] > 0
        if present.sum() == 0 or (~present).sum() == 0:
            effects[feature] = np.nan
        else:
            effects[feature] = prob[present].mean() - prob[~present].mean()
    return effects


def feature_consistency(datasets):
    rows = []
    for dataset_name in DATASET_ORDER:
        X, y, _ = dataset_xy(datasets[dataset_name], 0.50)
        lasso = build_model('LASSO')
        rf = build_model('Random forest')
        lasso.fit(X, y)
        rf.fit(X, y)
        coefs = dict(zip(COMMON_FEATURES, lasso.named_steps['clf'].coef_.ravel()))
        rf_effects = signed_rf_effect(rf, X)
        for idx, feature in enumerate(COMMON_FEATURES):
            high_mean = X[y == 1, idx].mean()
            low_mean = X[y == 0, idx].mean()
            rows.append({
                'dataset': dataset_name,
                'feature': feature,
                'feature_label': FEATURE_LABELS[feature],
                'high_minus_low_feature_prevalence': high_mean - low_mean,
                'lasso_coefficient': coefs[feature],
                'lasso_direction': np.sign(coefs[feature]),
                'rf_prediction_effect_present_minus_absent': rf_effects[feature],
                'rf_prediction_direction': np.sign(rf_effects[feature]) if not np.isnan(rf_effects[feature]) else np.nan,
            })

    long_df = pd.DataFrame(rows)
    summary_rows = []
    for feature in COMMON_FEATURES:
        subset = long_df[long_df['feature'] == feature]
        lasso_positive = int((subset['lasso_direction'] > 0).sum())
        lasso_negative = int((subset['lasso_direction'] < 0).sum())
        rf_positive = int((subset['rf_prediction_direction'] > 0).sum())
        rf_negative = int((subset['rf_prediction_direction'] < 0).sum())
        summary_rows.append({
            'feature': feature,
            'feature_label': FEATURE_LABELS[feature],
            'lasso_positive': lasso_positive,
            'lasso_negative': lasso_negative,
            'lasso_consistency_fraction': max(lasso_positive, lasso_negative) / max(lasso_positive + lasso_negative, 1),
            'rf_positive': rf_positive,
            'rf_negative': rf_negative,
            'rf_consistency_fraction': max(rf_positive, rf_negative) / max(rf_positive + rf_negative, 1),
            'prevalence_positive': int((subset['high_minus_low_feature_prevalence'] > 0).sum()),
            'prevalence_negative': int((subset['high_minus_low_feature_prevalence'] < 0).sum()),
        })
    return long_df, pd.DataFrame(summary_rows)


def run_main_analyses(datasets):
    metric_rows = []
    predictions = {}

    threshold_label = 'median'
    quantile = 0.50
    xy = {}
    for name in DATASET_ORDER:
        X, y, cutoff = dataset_xy(datasets[name], quantile)
        xy[name] = (X, y, cutoff)

    for model_name in ['LASSO', 'Random forest']:
        for name in DATASET_ORDER:
            X, y, cutoff = xy[name]
            y_prob, n_splits = oof_predictions(model_name, X, y)
            predictions[('within_oof', name, name, model_name)] = (y, y_prob)
            add_metric_row(metric_rows, 'within_oof', name, name, model_name, y, y_prob, threshold_label, cutoff)
            metric_rows[-1]['cv_splits'] = n_splits

        for train_name in DATASET_ORDER:
            X_train, y_train, _ = xy[train_name]
            for test_name in DATASET_ORDER:
                if train_name == test_name:
                    continue
                X_test, y_test, cutoff = xy[test_name]
                _, y_prob = fit_transfer(model_name, X_train, y_train, X_test)
                predictions[('transfer', train_name, test_name, model_name)] = (y_test, y_prob)
                add_metric_row(metric_rows, 'transfer', train_name, test_name, model_name, y_test, y_prob, threshold_label, cutoff)

    model_comparison = pd.DataFrame(metric_rows)

    diff_rows = []
    for analysis, train_name, test_name, _ in list(predictions):
        key_lasso = (analysis, train_name, test_name, 'LASSO')
        key_rf = (analysis, train_name, test_name, 'Random forest')
        if key_lasso not in predictions or key_rf not in predictions:
            continue
        y_true, prob_lasso = predictions[key_lasso]
        _, prob_rf = predictions[key_rf]
        diff = roc_auc_score(y_true, prob_lasso) - roc_auc_score(y_true, prob_rf)
        low, high = bootstrap_auc_difference_ci(y_true, prob_lasso, prob_rf)
        diff_rows.append({
            'analysis': analysis,
            'threshold': threshold_label,
            'train_dataset': train_name,
            'test_dataset': test_name,
            'auc_difference_lasso_minus_random_forest': diff,
            'ci_low': low,
            'ci_high': high,
        })
    auc_diff = pd.DataFrame(diff_rows).drop_duplicates(['analysis', 'train_dataset', 'test_dataset'])

    perm_rows = []
    for model_name in ['LASSO', 'Random forest']:
        for train_name in DATASET_ORDER:
            for test_name in DATASET_ORDER:
                if train_name == test_name:
                    continue
                y_true, prob = predictions[('transfer', train_name, test_name, model_name)]
                observed, p_value, null_mean, null_ci = permutation_auc_test(y_true, prob)
                perm_rows.append({
                    'model': model_name,
                    'train_dataset': train_name,
                    'test_dataset': test_name,
                    'observed_auc': observed,
                    'p_value_auc_greater_than_0_5': p_value,
                    'null_auc_mean': null_mean,
                    'null_auc_ci_low': null_ci[0],
                    'null_auc_ci_high': null_ci[1],
                    'n_permutations': PERMUTATION_REPEATS,
                })
    permutation_tests = pd.DataFrame(perm_rows)
    return model_comparison, auc_diff, permutation_tests


def run_threshold_sensitivity(datasets):
    rows = []
    for threshold_label, quantile in THRESHOLDS:
        xy = {name: dataset_xy(datasets[name], quantile) for name in DATASET_ORDER}
        for model_name in ['LASSO', 'Random forest']:
            for name in DATASET_ORDER:
                X, y, cutoff = xy[name]
                y_prob, n_splits = oof_predictions(model_name, X, y)
                add_metric_row(rows, 'within_oof', name, name, model_name, y, y_prob, threshold_label, cutoff, compute_ci=False)
                rows[-1]['cv_splits'] = n_splits
            for train_name in DATASET_ORDER:
                X_train, y_train, _ = xy[train_name]
                for test_name in DATASET_ORDER:
                    if train_name == test_name:
                        continue
                    X_test, y_test, cutoff = xy[test_name]
                    _, y_prob = fit_transfer(model_name, X_train, y_train, X_test)
                    add_metric_row(rows, 'transfer', train_name, test_name, model_name, y_test, y_prob, threshold_label, cutoff, compute_ci=False)
    return pd.DataFrame(rows)


def save_plots(model_comparison, auc_diff, permutation_tests, feature_summary, threshold_df):
    with PdfPages(f'{OUTPUT_PREFIX}_summary.pdf') as pdf:
        fig, ax = plt.subplots(figsize=(10.5, 6.5))
        within = model_comparison[model_comparison['analysis'] == 'within_oof']
        pivot = within.pivot(index='test_dataset', columns='model', values='roc_auc').reindex(DATASET_ORDER)
        pivot.plot(kind='barh', ax=ax, color=['#2563eb', '#16a34a'])
        ax.axvline(0.5, color='#64748b', linestyle='--', linewidth=1)
        ax.set_xlabel('Out-of-fold ROC AUC')
        ax.set_ylabel('')
        ax.set_title('Within-system LASSO vs random forest performance', fontweight='bold')
        ax.grid(axis='x', alpha=0.25)
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

        for model_name in ['LASSO', 'Random forest']:
            fig, ax = plt.subplots(figsize=(9, 7.5))
            transfer = model_comparison[
                (model_comparison['analysis'] == 'transfer') & (model_comparison['model'] == model_name)
            ]
            matrix = transfer.pivot(index='train_dataset', columns='test_dataset', values='roc_auc').reindex(
                index=DATASET_ORDER, columns=DATASET_ORDER
            )
            im = ax.imshow(matrix.values, cmap='viridis', vmin=0.35, vmax=0.90)
            ax.set_xticks(np.arange(len(DATASET_ORDER)))
            ax.set_xticklabels(DATASET_ORDER, rotation=45, ha='right', fontsize=8)
            ax.set_yticks(np.arange(len(DATASET_ORDER)))
            ax.set_yticklabels(DATASET_ORDER, fontsize=8)
            ax.set_title(f'Cross-system transfer AUC: {model_name}', fontweight='bold')
            ax.set_xlabel('Test dataset/system')
            ax.set_ylabel('Train dataset/system')
            for i in range(len(DATASET_ORDER)):
                for j in range(len(DATASET_ORDER)):
                    if i == j:
                        ax.text(j, i, '-', ha='center', va='center', fontsize=7, color='white')
                    else:
                        value = matrix.iloc[i, j]
                        ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=6, color='white' if value < 0.65 else 'black')
            fig.colorbar(im, ax=ax, label='ROC AUC')
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        x = np.arange(len(feature_summary))
        width = 0.35
        ax.bar(x - width / 2, feature_summary['lasso_consistency_fraction'], width, label='LASSO', color='#2563eb')
        ax.bar(x + width / 2, feature_summary['rf_consistency_fraction'], width, label='Random forest', color='#16a34a')
        ax.set_xticks(x)
        ax.set_xticklabels(feature_summary['feature_label'], rotation=35, ha='right', fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel('Dominant-direction fraction')
        ax.set_title('Feature-direction consistency across expanded systems', fontweight='bold')
        ax.legend(frameon=False)
        ax.grid(axis='y', alpha=0.25)
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        for ax, analysis in zip(axes, ['within_oof', 'transfer']):
            subset = threshold_df[threshold_df['analysis'] == analysis]
            if analysis == 'transfer':
                subset = subset.groupby(['threshold', 'model'], as_index=False)['roc_auc'].mean()
                ylabel = 'Mean directed-transfer ROC AUC'
            else:
                subset = subset.groupby(['threshold', 'model'], as_index=False)['roc_auc'].mean()
                ylabel = 'Mean within-system OOF ROC AUC'
            for model_name, model_df in subset.groupby('model'):
                model_df = model_df.set_index('threshold').reindex([x[0] for x in THRESHOLDS])
                ax.plot(model_df.index, model_df['roc_auc'], marker='o', label=model_name)
            ax.axhline(0.5, color='#64748b', linestyle='--', linewidth=1)
            ax.set_title('Within-system' if analysis == 'within_oof' else 'Transfer', fontweight='bold')
            ax.set_xlabel('Threshold')
            ax.set_ylabel(ylabel)
            ax.grid(axis='y', alpha=0.25)
            ax.legend(frameon=False)
        fig.suptitle('Threshold sensitivity across expanded systems', fontweight='bold')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)


def write_summary(model_comparison, auc_diff, permutation_tests, feature_summary, threshold_df):
    within = model_comparison[model_comparison['analysis'] == 'within_oof']
    transfer = model_comparison[model_comparison['analysis'] == 'transfer']
    best_within = within.sort_values('roc_auc', ascending=False).head(8)
    best_transfer = transfer.sort_values('roc_auc', ascending=False).head(10)
    significant_transfer = permutation_tests[permutation_tests['p_value_auc_greater_than_0_5'] < 0.05]
    lines = [
        'Expanded Systema classifier follow-up analyses',
        '',
        'Top within-system OOF AUCs:',
    ]
    for _, row in best_within.iterrows():
        lines.append(f"- {row['test_dataset']} {row['model']}: AUC={row['roc_auc']:.4f}")
    lines.append('')
    lines.append('Top directed transfer AUCs:')
    for _, row in best_transfer.iterrows():
        lines.append(f"- {row['model']} {row['train_dataset']} -> {row['test_dataset']}: AUC={row['roc_auc']:.4f}")
    lines.append('')
    lines.append(f"Permutation-significant directed transfers at p<0.05: {len(significant_transfer)}/{len(permutation_tests)}")
    lines.append('')
    lines.append('Most directionally consistent features:')
    ranked = feature_summary.assign(
        best_consistency=feature_summary[['lasso_consistency_fraction', 'rf_consistency_fraction']].max(axis=1)
    ).sort_values('best_consistency', ascending=False).head(5)
    for _, row in ranked.iterrows():
        lines.append(
            f"- {row['feature_label']}: LASSO={row['lasso_consistency_fraction']:.2f}, "
            f"RF={row['rf_consistency_fraction']:.2f}"
        )
    lines.append('')
    lines.append('Mean threshold sensitivity AUC:')
    mean_threshold = threshold_df.groupby(['analysis', 'threshold', 'model'])['roc_auc'].mean().reset_index()
    for _, row in mean_threshold.iterrows():
        lines.append(f"- {row['analysis']} {row['threshold']} {row['model']}: mean AUC={row['roc_auc']:.4f}")
    with open(f'{OUTPUT_PREFIX}_summary.txt', 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')


def main():
    datasets = load_datasets()
    model_comparison, auc_diff, permutation_tests = run_main_analyses(datasets)
    feature_long, feature_summary = feature_consistency(datasets)
    threshold_df = run_threshold_sensitivity(datasets)

    model_comparison.to_csv(f'{OUTPUT_PREFIX}_model_comparison.csv', index=False)
    auc_diff.to_csv(f'{OUTPUT_PREFIX}_auc_difference_bootstrap.csv', index=False)
    permutation_tests.to_csv(f'{OUTPUT_PREFIX}_transfer_permutation_tests.csv', index=False)
    feature_long.to_csv(f'{OUTPUT_PREFIX}_feature_direction_consistency_long.csv', index=False)
    feature_summary.to_csv(f'{OUTPUT_PREFIX}_feature_direction_consistency.csv', index=False)
    threshold_df.to_csv(f'{OUTPUT_PREFIX}_threshold_sensitivity.csv', index=False)

    save_plots(model_comparison, auc_diff, permutation_tests, feature_summary, threshold_df)
    write_summary(model_comparison, auc_diff, permutation_tests, feature_summary, threshold_df)

    print(f'Saved {OUTPUT_PREFIX}_model_comparison.csv')
    print(f'Saved {OUTPUT_PREFIX}_auc_difference_bootstrap.csv')
    print(f'Saved {OUTPUT_PREFIX}_transfer_permutation_tests.csv')
    print(f'Saved {OUTPUT_PREFIX}_feature_direction_consistency.csv')
    print(f'Saved {OUTPUT_PREFIX}_threshold_sensitivity.csv')
    print(f'Saved {OUTPUT_PREFIX}_summary.pdf')
    print(f'Saved {OUTPUT_PREFIX}_summary.txt')


if __name__ == '__main__':
    main()
