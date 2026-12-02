"""Anytime-valid excess-loss monitoring via mixture-Hoeffding e-processes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from onrel.config import MonitorConfig


@dataclass(frozen=True)
class EProcessSummary:
    """Result of running the anytime-valid excess-loss monitor on a matured stream."""

    fired: bool
    stopping_index: int
    log_evalues: np.ndarray
    deterministic_bound_at_end: float


class MixtureHoeffdingMonitor:
    """Anytime-valid false-alarm monitor on matured clipped excess losses.

    Tests the conditional null H_0: E[X_j | G_{j-1}] <= 0 where
        X_s = clip(l_s(y_hat_s) - l_s(f_e), -kappa, +kappa).
    By Ville's inequality, rejecting when E_t >= 1 / alpha controls the
    false-alarm probability <= alpha at any stopping time under H_0.
    """

    def __init__(self, config: MonitorConfig = MonitorConfig()) -> None:
        self.alpha = float(config.alpha)
        self.clip_bound = float(config.clip_bound)
        self.lambdas = np.asarray(config.lambda_grid, dtype=np.float64)

    def evaluate_stream(
        self,
        excess_losses: np.ndarray,
        maturation_delay: int = 24,
    ) -> EProcessSummary:
        """Compute log e-values, stopping index (-1 if never fired), and Proposition A1 bound."""
        clipped = np.clip(np.asarray(excess_losses, dtype=np.float64), -self.clip_bound, self.clip_bound)
        log_increments = (
            np.outer(clipped, self.lambdas)
            - 0.5 * (self.lambdas ** 2) * (self.clip_bound ** 2)
        )
        cum_log = np.cumsum(log_increments, axis=0)
        row_max = cum_log.max(axis=1)
        log_e = row_max + np.log(np.exp(cum_log - row_max[:, None]).mean(axis=1))

        hits = np.nonzero(log_e >= np.log(1.0 / self.alpha))[0]
        stop_idx = int(hits[0]) if len(hits) > 0 else -1

        total_steps = max(len(clipped), 1)
        grid_terms = (
            np.log(len(self.lambdas) / self.alpha) / self.lambdas
            + 0.5 * self.lambdas * (self.clip_bound ** 2) * total_steps
        )
        # Proposition A1 deterministic bound including trigger step (+kappa) and in-flight queue (+kappa * D)
        det_bound = float(np.min(grid_terms) + self.clip_bound * (1 + max(int(maturation_delay), 0)))
        return EProcessSummary(
            fired=(stop_idx >= 0),
            stopping_index=stop_idx,
            log_evalues=log_e,
            deterministic_bound_at_end=det_bound,
        )


def first_eprocess_crossing(
    excess_losses: np.ndarray,
    clip_bound: float,
    alpha: float = 0.05,
    lambda_grid: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2),
) -> int:
    """Convenience function returning the first 0-based index where E_t >= 1/alpha, else -1."""
    monitor = MixtureHoeffdingMonitor(
        MonitorConfig(alpha=alpha, clip_bound=clip_bound, lambda_grid=lambda_grid)
    )
    return monitor.evaluate_stream(excess_losses).stopping_index
