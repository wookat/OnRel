"""Statistical inference: paired Wilcoxon, Holm-Bonferroni, and cluster bootstrap CIs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class WilcoxonSummary:
    """Summary of a paired Wilcoxon signed-rank comparison."""

    p_value: float
    n_pairs: int
    win_rate_pct: float
    median_rel_gain_pct: float


def paired_wilcoxon(
    method_values: np.ndarray | list[float],
    baseline_values: np.ndarray | list[float],
    alternative: str = "two-sided",
) -> WilcoxonSummary:
    """Compare paired errors (method vs. baseline; lower is better)."""
    m_arr = np.asarray(method_values, dtype=np.float64)
    b_arr = np.asarray(baseline_values, dtype=np.float64)
    diffs = b_arr - m_arr
    if len(diffs) == 0 or np.abs(diffs).sum() == 0.0:
        return WilcoxonSummary(p_value=1.0, n_pairs=len(diffs), win_rate_pct=0.0, median_rel_gain_pct=0.0)
    res = stats.wilcoxon(m_arr, b_arr, alternative=alternative)
    win_pct = float(100.0 * np.mean(m_arr < b_arr))
    med_gain = float(100.0 * np.median((b_arr - m_arr) / np.maximum(np.abs(b_arr), 1e-12)))
    return WilcoxonSummary(
        p_value=float(res.pvalue),
        n_pairs=int(len(diffs)),
        win_rate_pct=win_pct,
        median_rel_gain_pct=med_gain,
    )


def holm_bonferroni_adjust(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Apply step-down Holm-Bonferroni family-wise error rate adjustment."""
    raw = np.asarray(p_values, dtype=np.float64)
    m = len(raw)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(raw)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * raw[idx])
        running_max = max(running_max, candidate)
        adjusted[idx] = running_max
    return adjusted


def cluster_bootstrap_ci(
    cluster_means: dict[str, np.ndarray],
    num_resamples: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Nonparametric percentile bootstrap CI resampling dataset clusters with replacement."""
    cluster_names = sorted(cluster_means)
    if not cluster_names:
        raise ValueError("cluster_means must be non-empty")
    rng = np.random.default_rng(seed)
    per_cluster_scalar = {k: float(np.mean(v)) for k, v in cluster_means.items()}
    draws = np.empty(num_resamples, dtype=np.float64)
    for b in range(num_resamples):
        sampled = rng.choice(cluster_names, size=len(cluster_names), replace=True)
        draws[b] = np.mean([per_cluster_scalar[name] for name in sampled])
    lo = float(np.percentile(draws, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(draws, 100.0 * (1.0 - alpha / 2.0)))
    return float(np.mean(draws)), lo, hi
