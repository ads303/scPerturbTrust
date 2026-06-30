"""Statistical helpers used across scPerturbTrust analyses."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats


def rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """Rank-biserial effect size for two independent groups.

    Positive values indicate that observations in ``x`` tend to be larger than
    observations in ``y``.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan

    u_stat, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float((2 * u_stat) / (len(x) * len(y)) - 1)


def wilcoxon_rank_sum(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Two-sided Wilcoxon rank-sum/Mann-Whitney test with effect size."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return {"statistic": np.nan, "p_value": np.nan, "rank_biserial": np.nan}

    res = stats.mannwhitneyu(x, y, alternative="two-sided")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "rank_biserial": rank_biserial(x, y),
    }


def p_to_stars(p_value: float) -> str:
    """Return conventional significance stars."""

    if not np.isfinite(p_value):
        return "n/a"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def format_p_value(p_value: float) -> str:
    """Format a p-value for figure annotations."""

    if not np.isfinite(p_value):
        return "p=n/a"
    if p_value < 0.001:
        return f"p={p_value:.1e}"
    return f"p={p_value:.3f}"


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_bootstrap: int = 1000,
    ci: float = 95,
    random_state: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval."""

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return (np.nan, np.nan)

    rng = np.random.default_rng(random_state)
    stats_out = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(values, size=len(values), replace=True)
        stats_out[i] = statistic(sample)

    alpha = (100 - ci) / 2
    return (
        float(np.percentile(stats_out, alpha)),
        float(np.percentile(stats_out, 100 - alpha)),
    )


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected calibration error for binary probabilities."""

    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    y_true = y_true[mask]
    y_prob = y_prob[mask]
    if len(y_true) == 0:
        return np.nan

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        if hi == 1:
            in_bin = (y_prob >= lo) & (y_prob <= hi)
        else:
            in_bin = (y_prob >= lo) & (y_prob < hi)
        if not np.any(in_bin):
            continue
        weight = in_bin.mean()
        ece += weight * abs(y_true[in_bin].mean() - y_prob[in_bin].mean())
    return float(ece)
