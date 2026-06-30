import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import brier_score_loss, roc_curve, auc, roc_auc_score

RANDOM_SEED = 42
BOOTSTRAP_REPEATS = 1000
CV_SPLITS = 5
CV_REPEATS = 5


def compute_ci(scores, confidence=0.95):
    scores = np.asarray(scores)
    mean = np.mean(scores)
    sem = stats.sem(scores, ddof=1)
    if np.isnan(sem):
        return mean, mean, mean
    margin = sem * stats.t.ppf((1 + confidence) / 2.0, df=len(scores) - 1)
    return mean, mean - margin, mean + margin


def bootstrap_metric_ci(y_true, y_score, metric_fn, n_bootstrap=BOOTSTRAP_REPEATS, confidence=0.95, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_samples = len(y_true)
    bootstrapped_scores = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_samples, n_samples)
        if len(np.unique(y_true[idx])) < 2:
            continue
        bootstrapped_scores.append(metric_fn(y_true[idx], y_score[idx]))

    if len(bootstrapped_scores) == 0:
        return np.nan, np.nan, np.nan

    sorted_scores = np.sort(bootstrapped_scores)
    lower = np.percentile(sorted_scores, 100 * (1 - confidence) / 2)
    upper = np.percentile(sorted_scores, 100 * (1 + confidence) / 2)
    return np.mean(sorted_scores), lower, upper


def brier_score_ci(y_true, y_score, n_bootstrap=BOOTSTRAP_REPEATS, confidence=0.95, seed=RANDOM_SEED):
    return bootstrap_metric_ci(y_true, y_score, brier_score_loss, n_bootstrap=n_bootstrap, confidence=confidence, seed=seed)


def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    binids = np.digitize(y_prob, bin_edges[1:-1], right=True)
    ece = 0.0
    for i in range(n_bins):
        mask = binids == i
        if mask.sum() == 0:
            continue
        p_avg = y_prob[mask].mean()
        t_avg = y_true[mask].mean()
        ece += np.abs(p_avg - t_avg) * mask.sum() / len(y_prob)
    return ece


def calibration_summary(y_true, y_prob, name, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='uniform')
    brier, brier_lower, brier_upper = brier_score_ci(y_true, y_prob)
    ece = expected_calibration_error(y_true, y_prob, n_bins=n_bins)
    print(f"{name} calibration: Brier = {brier:.4f} (95% CI {brier_lower:.4f} - {brier_upper:.4f}), ECE = {ece:.4f}")
    return prob_true, prob_pred, brier, brier_lower, brier_upper, ece


def build_pipeline(random_state=RANDOM_SEED):
    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5))
    ])


def evaluate_with_cv(name, X, y, cv_score, cv_oof):
    pipeline = build_pipeline()
    auc_scores = cross_val_score(pipeline, X, y, cv=cv_score, scoring='roc_auc', n_jobs=-1)
    mean_auc, lower_auc, upper_auc = compute_ci(auc_scores)
    print(f"{name} CV AUC = {mean_auc:.4f} (95% CI {lower_auc:.4f} - {upper_auc:.4f}), score_cv_splits={CV_SPLITS}, repeats={CV_REPEATS}")

    y_prob_oof = cross_val_predict(pipeline, X, y, cv=cv_oof, method='predict_proba', n_jobs=-1)[:, 1]
    fpr, tpr, _ = roc_curve(y, y_prob_oof)
    auc_oof = roc_auc_score(y, y_prob_oof)
    return pipeline, auc_scores, mean_auc, lower_auc, upper_auc, fpr, tpr, auc_oof, y_prob_oof


def evaluate_transfer(train_name, X_train, y_train, test_name, X_test, y_test):
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    y_score = pipeline.predict_proba(X_test)[:, 1]
    auc_value = roc_auc_score(y_test, y_score)
    _, lower, upper = bootstrap_metric_ci(y_test, y_score, roc_auc_score)
    print(f"{train_name} -> {test_name}: AUC = {auc_value:.4f} (bootstrap 95% CI {lower:.4f} - {upper:.4f})")
    return pipeline, y_score, auc_value, lower, upper


# Load data
vincent_path = r'..\results\results_PearsonRwFeatures_62genes_pointEst_top200.csv'
aditya_path = r'../results/df_scgpt_with_string_thresholds_and_genaishap_features_FULL.csv'
df_vincent = pd.read_csv(vincent_path)
df_aditya = pd.read_csv(aditya_path)

# Common binary features
common_features = [
    'is_mitochondrial', 'is_nucleus_chromatin', 'is_nucleolus_nuclear_body',
    'is_rnp_translation_complex', 'is_cytosol_cytoplasm', 'is_cytoskeleton_centrosome',
    'is_plasma_membrane_surface', 'is_endomembrane_vesicle', 'is_extracellular_matrix'
]

# Create feature matrices
vincent_features = df_vincent[common_features + ['string_degree', 'tf_target_count']].fillna(0).values
aditya_features = df_aditya[common_features + ['string_neighborhood_degree_sum_thr_0.9', 'tf_target_count_sum_collectri']].fillna(0).values

# Create binary targets (high vs low performance using median thresholds)
vincent_target = (df_vincent['r_all'].values > np.median(df_vincent['r_all'].values)).astype(int)
aditya_target = (df_aditya['pearson_corr'].values > np.median(df_aditya['pearson_corr'].values)).astype(int)

# Cross-validation setup
cv_score = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=RANDOM_SEED)
cv_oof = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_SEED)

print("Evaluating within-dataset performance with repeated stratified CV for AUC and partition-based OOF ROC...")
pipeline_vincent, cv_scores_v_v, mean_v_v, lower_v_v, upper_v_v, fpr_v_v, tpr_v_v, auc_oof_v_v, y_prob_oof_v_v = evaluate_with_cv(
    'Vincent', vincent_features, vincent_target, cv_score, cv_oof)

pipeline_aditya, cv_scores_a_a, mean_a_a, lower_a_a, upper_a_a, fpr_a_a, tpr_a_a, auc_oof_a_a, y_prob_oof_a_a = evaluate_with_cv(
    'Aditya', aditya_features, aditya_target, cv_score, cv_oof)

# Calibration summaries for within-dataset out-of-fold probability estimates
print("\nEvaluating calibration for within-dataset OOF predictions...")
prob_true_v_v, prob_pred_v_v, brier_v_v, brier_lower_v_v, brier_upper_v_v, ece_v_v = calibration_summary(
    vincent_target, y_prob_oof_v_v, 'Vincent OOF')
prob_true_a_a, prob_pred_a_a, brier_a_a, brier_lower_a_a, brier_upper_a_a, ece_a_a = calibration_summary(
    aditya_target, y_prob_oof_a_a, 'Aditya OOF')

# Fit final models on all available data for feature importance and optional holdout predictions
pipeline_vincent.fit(vincent_features, vincent_target)
pipeline_aditya.fit(aditya_features, aditya_target)

# Cross-dataset transfer evaluation using shared feature space only
print("\nEvaluating cross-dataset transfer using shared binary features...")
common_vincent = df_vincent[common_features].fillna(0).values
common_aditya = df_aditya[common_features].fillna(0).values

transfer_v_to_a, y_score_v_to_a, auc_v_to_a, lower_v_to_a, upper_v_to_a = evaluate_transfer(
    'Vincent', common_vincent, vincent_target, 'Aditya', common_aditya, aditya_target)
transfer_a_to_v, y_score_a_to_v, auc_a_to_v, lower_a_to_v, upper_a_to_v = evaluate_transfer(
    'Aditya', common_aditya, aditya_target, 'Vincent', common_vincent, vincent_target)

# Calculate ROC curves for transfer models
fpr_v_to_a, tpr_v_to_a, _ = roc_curve(aditya_target, y_score_v_to_a)
fpr_a_to_v, tpr_a_to_v, _ = roc_curve(vincent_target, y_score_a_to_v)

print("\nEvaluating calibration for cross-dataset transfer predictions...")
prob_true_v_to_a, prob_pred_v_to_a, brier_v_to_a, brier_lower_v_to_a, brier_upper_v_to_a, ece_v_to_a = calibration_summary(
    aditya_target, y_score_v_to_a, 'Vincent→Aditya')
prob_true_a_to_v, prob_pred_a_to_v, brier_a_to_v, brier_lower_a_to_v, brier_upper_a_to_v, ece_a_to_v = calibration_summary(
    vincent_target, y_score_a_to_v, 'Aditya→Vincent')

# Plot AUC curves for within-dataset out-of-fold estimates
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

ax = axes[0]
ax.plot(fpr_v_v, tpr_v_v, color='blue', lw=2.5, label=f'Vincent OOF AUC = {auc_oof_v_v:.4f}')
ax.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='Random Classifier')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('Vincent Model: Out-of-Fold ROC', fontsize=12, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)
ax.text(
    0.55, 0.15,
    f'CV AUC: {mean_v_v:.4f}\n95% CI: {lower_v_v:.4f} - {upper_v_v:.4f}',
    fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8), family='monospace'
)

ax = axes[1]
ax.plot(fpr_a_a, tpr_a_a, color='red', lw=2.5, label=f'Aditya OOF AUC = {auc_oof_a_a:.4f}')
ax.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='Random Classifier')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('Aditya Model: Out-of-Fold ROC', fontsize=12, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)
ax.text(
    0.55, 0.15,
    f'CV AUC: {mean_a_a:.4f}\n95% CI: {lower_a_a:.4f} - {upper_a_a:.4f}',
    fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8), family='monospace'
)

plt.tight_layout()
plt.savefig('cross_dataset_auc_prediction_updated.pdf', dpi=300, bbox_inches='tight')
print("\nROC AUC curves saved to 'cross_dataset_auc_prediction_updated.pdf'")
plt.show()
plt.close('all')

# Plot transfer ROC curves
fig_transfer, axes_transfer = plt.subplots(1, 2, figsize=(14, 5.5))

ax = axes_transfer[0]
ax.plot(fpr_v_to_a, tpr_v_to_a, color='green', lw=2.5, label=f'Vincent->Aditya ROC AUC = {auc_v_to_a:.4f}')
ax.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='Random Classifier')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('Transfer Learning: Vincent -> Aditya', fontsize=12, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)
ax.text(
    0.55, 0.15,
    f'AUC: {auc_v_to_a:.4f}\n95% CI: {lower_v_to_a:.4f} - {upper_v_to_a:.4f}',
    fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8), family='monospace'
)

ax = axes_transfer[1]
ax.plot(fpr_a_to_v, tpr_a_to_v, color='purple', lw=2.5, label=f'Aditya->Vincent ROC AUC = {auc_a_to_v:.4f}')
ax.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='Random Classifier')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('Transfer Learning: Aditya -> Vincent', fontsize=12, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)
ax.text(
    0.55, 0.15,
    f'AUC: {auc_a_to_v:.4f}\n95% CI: {lower_a_to_v:.4f} - {upper_a_to_v:.4f}',
    fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='plum', alpha=0.8), family='monospace'
)

plt.tight_layout()
plt.savefig('transfer_auc_roc_curves.pdf', dpi=300, bbox_inches='tight')
print("Transfer ROC AUC curves saved to 'transfer_auc_roc_curves.pdf'")
plt.show()
plt.close('all')

# Plot calibration curves for within-dataset and cross-dataset transfer
fig_cal, axes_cal = plt.subplots(2, 2, figsize=(14, 11))

axes_cal[0, 0].plot(prob_pred_v_v, prob_true_v_v, marker='o', linestyle='-', color='blue', label='Vincent OOF')
axes_cal[0, 0].plot([0, 1], [0, 1], linestyle='--', color='gray')
axes_cal[0, 0].set_title('Vincent OOF Calibration')
axes_cal[0, 0].set_xlabel('Mean Predicted Probability')
axes_cal[0, 0].set_ylabel('Observed Fraction Positive')
axes_cal[0, 0].text(0.05, 0.85, f'Brier={brier_v_v:.4f}\n95% CI={brier_lower_v_v:.4f}-{brier_upper_v_v:.4f}\nECE={ece_v_v:.4f}',
                          transform=axes_cal[0, 0].transAxes, fontsize=9,
                          bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))
axes_cal[0, 0].grid(True, alpha=0.3)

axes_cal[0, 1].plot(prob_pred_a_a, prob_true_a_a, marker='o', linestyle='-', color='red', label='Aditya OOF')
axes_cal[0, 1].plot([0, 1], [0, 1], linestyle='--', color='gray')
axes_cal[0, 1].set_title('Aditya OOF Calibration')
axes_cal[0, 1].set_xlabel('Mean Predicted Probability')
axes_cal[0, 1].set_ylabel('Observed Fraction Positive')
axes_cal[0, 1].text(0.05, 0.85, f'Brier={brier_a_a:.4f}\n95% CI={brier_lower_a_a:.4f}-{brier_upper_a_a:.4f}\nECE={ece_a_a:.4f}',
                          transform=axes_cal[0, 1].transAxes, fontsize=9,
                          bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))
axes_cal[0, 1].grid(True, alpha=0.3)

axes_cal[1, 0].plot(prob_pred_v_to_a, prob_true_v_to_a, marker='o', linestyle='-', color='green', label='Vincent→Aditya')
axes_cal[1, 0].plot([0, 1], [0, 1], linestyle='--', color='gray')
axes_cal[1, 0].set_title('Vincent→Aditya Transfer Calibration')
axes_cal[1, 0].set_xlabel('Mean Predicted Probability')
axes_cal[1, 0].set_ylabel('Observed Fraction Positive')
axes_cal[1, 0].text(0.05, 0.85, f'Brier={brier_v_to_a:.4f}\n95% CI={brier_lower_v_to_a:.4f}-{brier_upper_v_to_a:.4f}\nECE={ece_v_to_a:.4f}',
                          transform=axes_cal[1, 0].transAxes, fontsize=9,
                          bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))
axes_cal[1, 0].grid(True, alpha=0.3)

axes_cal[1, 1].plot(prob_pred_a_to_v, prob_true_a_to_v, marker='o', linestyle='-', color='purple', label='Aditya→Vincent')
axes_cal[1, 1].plot([0, 1], [0, 1], linestyle='--', color='gray')
axes_cal[1, 1].set_title('Aditya→Vincent Transfer Calibration')
axes_cal[1, 1].set_xlabel('Mean Predicted Probability')
axes_cal[1, 1].set_ylabel('Observed Fraction Positive')
axes_cal[1, 1].text(0.05, 0.85, f'Brier={brier_a_to_v:.4f}\n95% CI={brier_lower_a_to_v:.4f}-{brier_upper_a_to_v:.4f}\nECE={ece_a_to_v:.4f}',
                          transform=axes_cal[1, 1].transAxes, fontsize=9,
                          bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))
axes_cal[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('cross_dataset_calibration_updated.pdf', dpi=300, bbox_inches='tight')
print("\nCalibration plots saved to 'cross_dataset_calibration_updated.pdf'")
plt.show()
plt.close('all')

print("\n" + "="*60)
print("Feature Importance Analysis")
print("="*60)

feature_names = common_features + ['string_degree', 'tf_target_count']
importance_vincent = pipeline_vincent.named_steps['clf'].feature_importances_
importance_aditya = pipeline_aditya.named_steps['clf'].feature_importances_

print("\nVincent Model Feature Importance:")
for name, imp in sorted(zip(feature_names, importance_vincent), key=lambda x: x[1], reverse=True)[:5]:
    print(f"  {name}: {imp:.4f}")

print("\nAditya Model Feature Importance:")
aditya_feature_names = common_features + ['string_neighborhood_degree_sum_thr_0.9', 'tf_target_count_sum_collectri']
for name, imp in sorted(zip(aditya_feature_names, importance_aditya), key=lambda x: x[1], reverse=True)[:5]:
    print(f"  {name}: {imp:.4f}")
