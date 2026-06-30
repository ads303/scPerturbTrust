import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT_CSV = 'feature_direction_dotplot_with_systema_datasets_stats.csv'
OUTPUT_PDF = 'feature_direction_consistency_across_models.pdf'
OUTPUT_PNG = 'feature_direction_consistency_across_models.png'
OUTPUT_CSV = 'feature_direction_consistency_across_models_summary.csv'

FEATURE_ORDER = [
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


def sign_label(value):
    if value > 0:
        return 'positive'
    if value < 0:
        return 'negative'
    return 'zero'


def binomial_two_sided_p(k, n):
    """Exact two-sided binomial p-value for consistency against p=0.5."""
    if n <= 0:
        return np.nan
    tail = min(k, n - k)
    prob = sum(math.comb(n, i) for i in range(tail + 1)) / (2 ** n)
    return min(1.0, 2 * prob)


def make_consistency_summary(delta):
    rows = []
    for feature in delta.index:
        values = delta.loc[feature].dropna()
        signs = np.sign(values)
        n = int((signs != 0).sum())
        n_positive = int((signs > 0).sum())
        n_negative = int((signs < 0).sum())
        dominant_count = max(n_positive, n_negative)
        dominant_direction = 'positive' if n_positive >= n_negative else 'negative'
        rows.append({
            'feature': feature,
            'feature_label': FEATURE_LABELS.get(feature, feature),
            'n_models': n,
            'n_positive': n_positive,
            'n_negative': n_negative,
            'dominant_direction': dominant_direction,
            'consistency_fraction': dominant_count / n if n else np.nan,
            'mean_delta': values.mean(),
            'median_delta': values.median(),
            'binomial_p_direction_consistency': binomial_two_sided_p(dominant_count, n),
        })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(INPUT_CSV)
    duplicate_pairs = df[df.duplicated(['dataset', 'feature'], keep=False)]
    if not duplicate_pairs.empty:
        raise ValueError('Input contains duplicate dataset/feature pairs.')

    delta = (
        df.pivot(index='feature', columns='dataset', values='delta')
        .reindex(index=FEATURE_ORDER, columns=DATASET_ORDER)
    )
    p_values = (
        df.pivot(index='feature', columns='dataset', values='p_value')
        .reindex(index=FEATURE_ORDER, columns=DATASET_ORDER)
    )

    row_max_abs = delta.abs().max(axis=1).replace(0, np.nan)
    row_scaled_delta = delta.div(row_max_abs, axis=0).fillna(0)

    summary = make_consistency_summary(delta)
    summary.to_csv(OUTPUT_CSV, index=False)
    summary_indexed = summary.set_index('feature').reindex(FEATURE_ORDER)

    labels = [FEATURE_LABELS.get(feature, feature) for feature in FEATURE_ORDER]
    consistency = summary_indexed['consistency_fraction'].values
    dominant = summary_indexed['dominant_direction'].values
    dominant_colors = np.where(dominant == 'positive', '#dc2626', '#2563eb')

    fig = plt.figure(figsize=(15.5, 7.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[6.4, 1.35, 1.25], wspace=0.08)

    ax_heat = fig.add_subplot(gs[0, 0])
    im = ax_heat.imshow(row_scaled_delta.values, aspect='auto', cmap='coolwarm', vmin=-1, vmax=1)
    ax_heat.set_xticks(np.arange(len(DATASET_ORDER)))
    ax_heat.set_xticklabels(DATASET_ORDER, rotation=35, ha='right', fontsize=9)
    ax_heat.set_yticks(np.arange(len(FEATURE_ORDER)))
    ax_heat.set_yticklabels(labels, fontsize=10)
    ax_heat.set_title('Signed feature effect by model/system', fontsize=13, fontweight='bold')
    ax_heat.set_xlabel('Model or dataset')

    for i, feature in enumerate(FEATURE_ORDER):
        for j, dataset in enumerate(DATASET_ORDER):
            value = delta.loc[feature, dataset]
            p_value = p_values.loc[feature, dataset]
            if pd.isna(value):
                text = ''
            else:
                stars = ''
                if not pd.isna(p_value):
                    if p_value < 0.001:
                        stars = '***'
                    elif p_value < 0.01:
                        stars = '**'
                    elif p_value < 0.05:
                        stars = '*'
                text = f'{value:+.2f}{stars}'
            ax_heat.text(j, i, text, ha='center', va='center', fontsize=6.5, color='#111827')

    ax_heat.set_xticks(np.arange(-0.5, len(DATASET_ORDER), 1), minor=True)
    ax_heat.set_yticks(np.arange(-0.5, len(FEATURE_ORDER), 1), minor=True)
    ax_heat.grid(which='minor', color='white', linestyle='-', linewidth=1.0)
    ax_heat.tick_params(which='minor', bottom=False, left=False)

    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.030, pad=0.02)
    cbar.set_label('Row-scaled delta\npresent - absent')

    ax_bar = fig.add_subplot(gs[0, 1], sharey=ax_heat)
    ax_bar.barh(np.arange(len(FEATURE_ORDER)), consistency, color=dominant_colors, edgecolor='white')
    ax_bar.axvline(0.5, color='#64748b', linestyle='--', linewidth=1)
    ax_bar.axvline(0.8, color='#334155', linestyle=':', linewidth=1)
    ax_bar.set_xlim(0, 1)
    ax_bar.set_xlabel('Consistency')
    ax_bar.set_title('Same direction', fontsize=12, fontweight='bold')
    ax_bar.tick_params(axis='y', labelleft=False)
    ax_bar.grid(axis='x', alpha=0.25)
    for i, value in enumerate(consistency):
        ax_bar.text(min(value + 0.03, 0.98), i, f'{value:.0%}', va='center', fontsize=8)

    ax_count = fig.add_subplot(gs[0, 2], sharey=ax_heat)
    y = np.arange(len(FEATURE_ORDER))
    n_pos = summary_indexed['n_positive'].values
    n_neg = summary_indexed['n_negative'].values
    ax_count.barh(y, n_pos, color='#dc2626', label='positive')
    ax_count.barh(y, -n_neg, color='#2563eb', label='negative')
    ax_count.axvline(0, color='#111827', linewidth=0.8)
    ax_count.set_xlim(-len(DATASET_ORDER), len(DATASET_ORDER))
    ax_count.set_xlabel('Model count')
    ax_count.set_title('Direction counts', fontsize=12, fontweight='bold')
    ax_count.tick_params(axis='y', labelleft=False)
    ax_count.grid(axis='x', alpha=0.2)
    ax_count.legend(loc='lower right', fontsize=8, frameon=False)

    fig.suptitle(
        'Consistency of feature-performance direction across predictive models and datasets',
        fontsize=15,
        fontweight='bold',
        y=0.98,
    )
    fig.text(
        0.01,
        0.015,
        'Each cell is median(feature present) - median(feature absent), row-scaled for comparability. '
        'Asterisks mark Welch t-test p-values: * < 0.05, ** < 0.01, *** < 0.001. '
        'Side panels summarize whether each feature row points consistently positive or negative across models.',
        fontsize=8,
        color='#475569',
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    plt.savefig(OUTPUT_PDF, dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved figure to '{OUTPUT_PDF}'")
    print(f"Saved preview to '{OUTPUT_PNG}'")
    print(f"Saved summary to '{OUTPUT_CSV}'")
    print(summary[['feature_label', 'dominant_direction', 'consistency_fraction', 'n_positive', 'n_negative']].to_string(index=False))


if __name__ == '__main__':
    main()
