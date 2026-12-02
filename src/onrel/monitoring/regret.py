"""Delayed-feedback EWA regret tracker verifying Proposition 1 on real streams."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DelayedRegretResult:
    """Empirical delayed-feedback regret trajectory versus Proposition 1 upper bound."""

    theoretical_bound: float
    final_regret: float
    best_fixed_gate: float
    regret_trajectory: np.ndarray
    gate_grid: np.ndarray


def run_interleaved_delayed_ewa(
    endogenous_losses: np.ndarray,
    covariate_losses: np.ndarray,
    maturation_delay: int = 24,
    loss_clip_bound: float = 2.0,
    num_grid_intervals: int = 10,
) -> DelayedRegretResult:
    """Run Proposition 1's (D+1)-interleaved delayed EWA over gate grid {0, 1/N, ..., 1}."""
    gate_grid = np.linspace(0.0, 1.0, num_grid_intervals + 1)
    total_steps = len(endogenous_losses)
    gamma = 1.0 / (8.0 * (loss_clip_bound ** 2))
    theoretical_bound = 8.0 * (loss_clip_bound ** 2) * (maturation_delay + 1) * np.log(num_grid_intervals + 1)

    loss_matrix = np.clip(
        np.outer(1.0 - gate_grid, endogenous_losses) + np.outer(gate_grid, covariate_losses),
        0.0,
        loss_clip_bound,
    )
    num_buckets = maturation_delay + 1
    log_weights = [np.zeros(num_grid_intervals + 1, dtype=np.float64) for _ in range(num_buckets)]
    alg_losses = np.zeros(total_steps, dtype=np.float64)

    for t in range(total_steps):
        bucket = t % num_buckets
        w = np.exp(log_weights[bucket] - log_weights[bucket].max())
        w /= w.sum()
        alg_losses[t] = float(w @ loss_matrix[:, t])

        matured_step = t - maturation_delay
        if matured_step >= 0:
            log_weights[matured_step % num_buckets] -= gamma * loss_matrix[:, matured_step]

    cum_alg = np.cumsum(alg_losses)
    cum_fixed = np.cumsum(loss_matrix, axis=1)
    regret_curve = cum_alg - cum_fixed.min(axis=0)
    best_gate = float(gate_grid[int(cum_fixed[:, -1].argmin())])

    return DelayedRegretResult(
        theoretical_bound=float(theoretical_bound),
        final_regret=float(regret_curve[-1]),
        best_fixed_gate=best_gate,
        regret_trajectory=regret_curve,
        gate_grid=gate_grid,
    )
