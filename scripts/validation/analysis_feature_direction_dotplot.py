import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats


# Paths
vincent_path = r'..\results\results_PearsonRwFeatures_62genes_pointEst_top200.csv'
aditya_path = r'../results/df_scgpt_with_string_thresholds_and_genaishap_features_FULL.csv'
adamson_path = r'..\results\Adamson2016data_final_pergeneresponse_Systema.xlsx'
norman_path = r'..\results\Norman2019data_final_pergeneresponse_Systema.xlsx'
feature_matrix_path = r'..\results\all_human_genes_binary_feature_matrix.csv'

OUTPUT_PDF = 'feature_direction_dotplot_with_systema_datasets.pdf'
OUTPUT_CSV = 'feature_direction_dotplot_with_systema_datasets_stats.csv'

METHOD_LABELS = {
    'cpa': 'CPA',
    'gears': 'GEARS',
    'nonctl-mean': 'nonctrl-mean',
    'scgpt': 'scGPT',
}

SYSTEMA_WORKBOOKS = [
    ('Adamson', adamson_path),
    ('Norman', norman_path),
]


def read_xlsx_sheet_by_index(path, sheet_index):
    """Read a simple xlsx sheet without requiring openpyxl."""
    ns = {
        'm': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
        'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    }

    with zipfile.ZipFile(path) as zf:
        workbook = ET.fromstring(zf.read('xl/workbook.xml'))
        rels = ET.fromstring(zf.read('xl/_rels/workbook.xml.rels'))
        rid_to_target = {rel.attrib['Id']: rel.attrib['Target'] for rel in rels}

        sheets = list(workbook.find('m:sheets', ns))
        sheet = sheets[sheet_index]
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


def add_query_feature_annotations(df, feature_annotations, features):
    expanded = df.copy()
    expanded['query_id'] = np.arange(len(expanded))
    expanded['gene'] = (
        expanded['perturbation_genes']
        .astype(str)
        .str.replace(r'\+ctrl$', '', regex=True)
        .str.split(r'[;,]')
    )
    expanded = expanded.explode('gene')
    expanded['gene_key'] = expanded['gene'].map(normalize_gene)
    expanded = expanded[expanded['gene_key'].notna() & (expanded['gene_key'] != '')]
    expanded = expanded.merge(
        feature_annotations[['gene_key'] + features],
        on='gene_key',
        how='left',
    )

    query_features = expanded.groupby('query_id', as_index=False)[features].max()
    annotated = df.copy()
    annotated['query_id'] = np.arange(len(annotated))
    annotated = annotated.merge(query_features, on='query_id', how='left')
    return annotated


def compute_stats(group_no, group_yes):
    group_no = pd.Series(group_no).dropna()
    group_yes = pd.Series(group_yes).dropna()
    med_no = group_no.median() if len(group_no) > 0 else np.nan
    med_yes = group_yes.median() if len(group_yes) > 0 else np.nan
    delta = med_yes - med_no
    if len(group_no) >= 2 and len(group_yes) >= 2:
        _, p_value = stats.ttest_ind(group_no, group_yes, equal_var=False)
    else:
        p_value = np.nan
    return med_no, med_yes, delta, p_value, len(group_no), len(group_yes)


def append_dataset_rows(rows, df, features, dataset_label, metric_col):
    for feature in features:
        group_no = df.loc[df[feature] == 0, metric_col]
        group_yes = df.loc[df[feature] == 1, metric_col]
        med_no, med_yes, delta, p_value, n_no, n_yes = compute_stats(group_no, group_yes)
        rows.append({
            'feature': feature,
            'dataset': dataset_label,
            'metric': metric_col,
            'median_no': med_no,
            'median_yes': med_yes,
            'delta': delta,
            'p_value': p_value,
            'n_no': n_no,
            'n_yes': n_yes,
        })


def main():
    df_vincent = pd.read_csv(vincent_path)
    df_aditya = pd.read_csv(aditya_path)
    feature_matrix = pd.read_csv(feature_matrix_path)

    common_features = [
        col for col in df_vincent.columns
        if col in df_aditya.columns
        and col in feature_matrix.columns
        and df_vincent[col].nunique(dropna=True) == 2
        and df_aditya[col].nunique(dropna=True) == 2
        and feature_matrix[col].nunique(dropna=True) == 2
    ]

    print('Common binary feature categories:', common_features)

    feature_annotations = feature_matrix[['gene'] + common_features].copy()
    feature_annotations['gene_key'] = feature_annotations['gene'].map(normalize_gene)
    feature_annotations = feature_annotations.drop_duplicates('gene_key')

    rows = []
    append_dataset_rows(rows, df_aditya, common_features, 'Aditya', 'pearson_corr')
    append_dataset_rows(rows, df_vincent, common_features, 'Vincent', 'r_all')

    for dataset_name, workbook_path in SYSTEMA_WORKBOOKS:
        systema = read_xlsx_sheet_by_index(workbook_path, sheet_index=1)
        systema['method'] = systema['method'].astype(str).str.lower().replace({'nonctrl-mean': 'nonctl-mean'})
        systema = systema[systema['method'].isin(METHOD_LABELS)].copy()
        systema = add_query_feature_annotations(systema, feature_annotations, common_features)
        systema['pearson_delta'] = pd.to_numeric(systema['pearson_delta'], errors='coerce')

        matched_queries = systema.loc[systema[common_features].notna().any(axis=1), 'query_id'].nunique()
        total_queries = systema['query_id'].nunique()
        print(f'{dataset_name} queries matched to feature matrix: {matched_queries}/{total_queries}')

        for method, method_label in METHOD_LABELS.items():
            method_df = systema[systema['method'] == method].copy()
            append_dataset_rows(
                rows,
                method_df,
                common_features,
                f'{dataset_name} {method_label}',
                'pearson_delta',
            )

    plot_df = pd.DataFrame(rows)
    duplicate_pairs = plot_df[plot_df.duplicated(['dataset', 'feature'], keep=False)]
    if not duplicate_pairs.empty:
        duplicate_summary = duplicate_pairs[['dataset', 'feature']].drop_duplicates().to_string(index=False)
        raise ValueError(
            'Each dataset/feature pair must produce exactly one statistics row. '
            f'Duplicate pairs found:\n{duplicate_summary}'
        )

    plot_df['direction'] = np.where(plot_df['delta'] >= 0, 'Yes > No', 'No > Yes')
    plot_df['color'] = np.where(plot_df['direction'] == 'Yes > No', '#dc2626', '#2563eb')
    plot_df['p_value_clipped'] = plot_df['p_value'].fillna(1.0).clip(lower=1e-12, upper=1.0)
    plot_df['size'] = 40 + 190 * (-np.log10(plot_df['p_value_clipped']))
    plot_df['size'] = plot_df['size'].clip(lower=40, upper=260)
    plot_df.to_csv(OUTPUT_CSV, index=False)

    features = common_features[::-1]
    y_positions = np.arange(len(features))
    dataset_order = [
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
    x_locations = {dataset: idx + 1 for idx, dataset in enumerate(dataset_order)}

    fig_width = 21
    fig, ax = plt.subplots(figsize=(fig_width, 0.72 * len(features) + 3.5))

    for _, row in plot_df.iterrows():
        if row['dataset'] not in x_locations:
            continue
        y = features.index(row['feature'])
        x = x_locations[row['dataset']]
        ax.scatter(
            x,
            y,
            s=row['size'],
            color=row['color'],
            edgecolor='black',
            linewidth=0.6,
            marker='o',
            alpha=0.9,
        )
        label = f"d={row['delta']:.3f}\np={row['p_value']:.1e}"
        ax.text(x + 0.12, y, label, va='center', fontsize=7)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(features, fontsize=10)
    ax.set_xticks(list(x_locations.values()))
    ax.set_xticklabels(dataset_order, fontsize=10, rotation=25, ha='right')
    ax.set_xlabel('Dataset or System', fontsize=12)
    ax.set_title(
        'Feature category direction and significance across datasets and Systema systems',
        fontsize=14,
        fontweight='bold',
    )
    ax.grid(axis='x', alpha=0.25)
    ax.set_xlim(0.5, len(dataset_order) + 1.1)
    ax.set_ylim(-1, len(features))

    direction_handles = [
        plt.Line2D([0], [0], marker='o', color='#dc2626', markerfacecolor='#dc2626',
                   markeredgecolor='black', markersize=8, linestyle='None', label='Feature present > absent'),
        plt.Line2D([0], [0], marker='o', color='#2563eb', markerfacecolor='#2563eb',
                   markeredgecolor='black', markersize=8, linestyle='None', label='Feature absent > present'),
    ]
    legend1 = ax.legend(handles=direction_handles, title='Direction', loc='upper right', fontsize=9)
    ax.add_artist(legend1)

    p_samples = [0.05, 0.01, 0.001]
    size_samples = [40 + 190 * (-np.log10(p)) for p in p_samples]
    size_handles = [
        plt.Line2D(
            [0],
            [0],
            marker='o',
            color='gray',
            markerfacecolor='gray',
            markeredgecolor='black',
            markersize=np.sqrt(size),
            linestyle='None',
        )
        for size in size_samples
    ]
    size_labels = [f'p = {p:.3f}' for p in p_samples]
    ax.legend(handles=size_handles, labels=size_labels, title='P-value size', loc='lower right', fontsize=9)

    fig.text(
        0.01,
        0.01,
        'Delta is median(feature present) - median(feature absent). '
        'Systema values use pearson_delta from All_PerPerturbations joined by query gene(s) to all_human_genes_binary_feature_matrix.csv; combo query features are OR/max across genes.',
        fontsize=8,
        color='#475569',
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(OUTPUT_PDF, dpi=300, bbox_inches='tight')
    print(f"Saved stats to '{OUTPUT_CSV}'")
    print(f"Saved figure to '{OUTPUT_PDF}'")
    plt.close('all')


if __name__ == '__main__':
    main()
