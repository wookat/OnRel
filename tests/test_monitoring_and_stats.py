"""Tests for anytime-valid e-process monitor, delayed-EWA regret, and Holm/bootstrap stats."""

from __future__ import annotations

import numpy as np

from onrel.config import MonitorConfig
from onrel.evaluation import cluster_bootstrap_ci, holm_bonferroni_adjust, paired_wilcoxon
from onrel.monitoring import MixtureHoeffdingMonitor, run_interleaved_delayed_ewa


def test_eprocess_controls_null_and_detects_harm() -> None:
    monitor = MixtureHoeffdingMonitor(MonitorConfig(alpha=0.05, clip_bound=0.5))

    # Safe stream with negative mean excess: should never cross 1/alpha
    rng = np.random.default_rng(0)
    safe_excess = rng.normal(loc=-0.05, scale=0.1, size=2000)
    safe_res = monitor.evaluate_stream(safe_excess, maturation_delay=24)
    assert not safe_res.fired
    assert safe_res.stopping_index == -1

    # Harmful stream with sustained positive excess: must fire cleanly
    harmful_excess = np.full(500, 0.35, dtype=np.float64)
    harm_res = monitor.evaluate_stream(harmful_excess, maturation_delay=24)
    assert harm_res.fired
    assert 0 <= harm_res.stopping_index < 200
    assert harm_res.deterministic_bound_at_end > 0.0


def test_delayed_ewa_satisfies_proposition_1_regret_bound() -> None:
    rng = np.random.default_rng(42)
    endo_losses = rng.uniform(0.2, 0.6, size=600)
    cov_losses = rng.uniform(0.1, 1.4, size=600)
    res = run_interleaved_delayed_ewa(
        endo_losses, cov_losses, maturation_delay=24, loss_clip_bound=2.0, num_grid_intervals=10
    )
    assert res.final_regret <= res.theoretical_bound
    assert 0.0 <= res.best_fixed_gate <= 1.0


def test_holm_bonferroni_and_cluster_bootstrap() -> None:
    raw_p = [0.001, 0.02, 0.04, 0.50]
    adj_p = holm_bonferroni_adjust(raw_p)
    np.testing.assert_allclose(adj_p, [0.004, 0.06, 0.08, 0.50])

    w = paired_wilcoxon([0.8, 0.7, 0.75, 0.82, 0.69, 0.71], [1.0, 0.95, 1.1, 1.05, 0.92, 0.98])
    assert w.win_rate_pct == 100.0
    assert w.p_value < 0.05

    clusters = {f"c{i}": np.array([0.90 + 0.01 * i, 0.92 + 0.01 * i]) for i in range(5)}
    mean_v, lo, hi = cluster_bootstrap_ci(clusters, num_resamples=2000, seed=0)
    assert lo <= mean_v <= hi
