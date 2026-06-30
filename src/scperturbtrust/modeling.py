"""Modeling helpers for query-level reliability analyses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LassoCV
from sklearn.metrics import (
    auc,
    brier_score_loss,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .stats import expected_calibration_error


def fisher_z(r: np.ndarray | pd.Series | float, eps: float = 1e-6) -> np.ndarray:
    """Fisher-z transform correlation values."""

    arr = np.asarray(r, dtype=float)
    return np.arctanh(np.clip(arr, -1 + eps, 1 - eps))


def inverse_fisher_z(z: np.ndarray | pd.Series | float) -> np.ndarray:
    """Inverse Fisher-z transform."""

    return np.tanh(np.asarray(z, dtype=float))


@dataclass(frozen=True)
class RegressionResult:
    """Out-of-fold regression result."""

    model_name: str
    y_true: np.ndarray
    y_pred: np.ndarray
    r2: float
    rmse: float


def make_lasso_pipeline(alpha_cv: int = 5, random_state: int = 42) -> Pipeline:
    """Standardized LassoCV pipeline used for reliability regression."""

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LassoCV(
                    cv=alpha_cv,
                    random_state=random_state,
                    max_iter=20000,
                ),
            ),
        ]
    )


def add_pairwise_interactions(x: pd.DataFrame) -> pd.DataFrame:
    """Return main effects plus pairwise interaction terms for selected features."""

    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    arr = poly.fit_transform(x)
    names = poly.get_feature_names_out(x.columns)
    return pd.DataFrame(arr, columns=names, index=x.index)


def cross_validated_regression(
    x: pd.DataFrame,
    y: np.ndarray | pd.Series,
    model: Pipeline | None = None,
    model_name: str = "model",
    n_splits: int = 5,
    random_state: int = 42,
) -> RegressionResult:
    """Fit a regression model with out-of-fold prediction."""

    y_arr = np.asarray(y, dtype=float)
    model = model or make_lasso_pipeline(random_state=random_state)
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y_pred = cross_val_predict(clone(model), x, y_arr, cv=cv)
    return RegressionResult(
        model_name=model_name,
        y_true=y_arr,
        y_pred=y_pred,
        r2=float(r2_score(y_arr, y_pred)),
        rmse=float(mean_squared_error(y_arr, y_pred, squared=False)),
    )


def roc_pr_summary(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """ROC-AUC and PR-AUC summary from continuous scores."""

    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    fpr, tpr, _ = roc_curve(y_true, scores)
    precision, recall, _ = precision_recall_curve(y_true, scores)
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(auc(recall, precision)),
    }


def make_random_forest_calibration_pipeline(
    n_estimators: int = 100,
    max_depth: int = 5,
    random_state: int = 42,
) -> Pipeline:
    """Pipeline used for binary calibration analyses."""

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=random_state,
                ),
            ),
        ]
    )


def out_of_fold_probabilities(
    x: pd.DataFrame,
    y: np.ndarray | pd.Series,
    model: Pipeline | None = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Generate out-of-fold probabilities for binary reliability labels."""

    y_arr = np.asarray(y, dtype=int)
    model = model or make_random_forest_calibration_pipeline(random_state=random_state)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return cross_val_predict(clone(model), x, y_arr, cv=cv, method="predict_proba")[:, 1]


def calibration_summary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute Brier score and expected calibration error."""

    return {
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob, n_bins=n_bins),
    }
