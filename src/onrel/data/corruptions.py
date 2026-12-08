"""Covariate corruption operators, recorded NWP error replay, and evaluation grids."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CorruptionSpec:
    """Specification of a test-time exogenous covariate corruption regime."""

    family: str
    severity: float | int

    @property
    def name(self) -> str:
        return f"{self.family}_{self.severity}"


CANONICAL_EPF_CORRUPTIONS: tuple[CorruptionSpec, ...] = (
    CorruptionSpec("none", 0.0),
    CorruptionSpec("missing", 0.5),
    CorruptionSpec("missing", 1.0),
    CorruptionSpec("noise", 0.5),
    CorruptionSpec("noise", 1.0),
    CorruptionSpec("stale", 0.5),
    CorruptionSpec("stale", 1.0),
    CorruptionSpec("lag", 6),
    CorruptionSpec("lag", 24),
)

HYDROLOGY_CONFIRMATORY_CORRUPTIONS: tuple[CorruptionSpec, ...] = (
    CorruptionSpec("none", 0.0),
    CorruptionSpec("stale", 1.0),
)

NWP_REPLAY_SCALES: tuple[CorruptionSpec, ...] = (
    CorruptionSpec("real", 0.5),
    CorruptionSpec("real", 1.0),
    CorruptionSpec("real", 2.0),
)


def apply_covariate_corruption(
    future_covariates: np.ndarray,
    family: str,
    severity: float | int,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Apply a causal deployment-time corruption operator to future covariates [H, K].

    Supported families:
      - ``none``: clean covariates unchanged.
      - ``missing``: each channel dropped independently with probability ``severity``.
      - ``noise``: zero-mean additive Gaussian noise with std ``severity``.
      - ``stale``: freeze the trailing ``round(H * severity)`` steps at the preceding value.
      - ``lag``: delay covariates by ``int(severity)`` steps, padding initial steps.
      - ``fcerr``: horizon-growing AR(1) forecast-error proxy (phi = 0.9).
    """
    corrupted = future_covariates.copy()
    horizon, n_cov = corrupted.shape

    if family == "none":
        return corrupted
    if family == "missing":
        dropped = rng.random(n_cov) < float(severity)
        corrupted[:, dropped] = 0.0
        return corrupted
    if family == "noise":
        noise = rng.normal(0.0, float(severity), corrupted.shape).astype(np.float32)
        return corrupted + noise
    if family == "stale":
        stale_steps = int(round(horizon * float(severity)))
        if stale_steps > 0:
            anchor_idx = horizon - stale_steps - 1 if horizon > stale_steps else 0
            corrupted[-stale_steps:] = corrupted[anchor_idx]
        return corrupted
    if family == "lag":
        lag_steps = int(severity)
        if lag_steps > 0:
            corrupted[lag_steps:] = corrupted[:-lag_steps]
            corrupted[:lag_steps] = corrupted[0]
        return corrupted
    if family == "fcerr":
        phi = 0.9
        ramp = float(severity) * (0.3 + 0.7 * np.arange(horizon) / max(horizon - 1, 1))
        for j in range(n_cov):
            err = np.zeros(horizon, dtype=np.float32)
            innovations = rng.normal(0.0, 1.0, horizon)
            for t in range(1, horizon):
                err[t] = phi * err[t - 1] + np.sqrt(1.0 - phi * phi) * innovations[t]
            corrupted[:, j] += (err * ramp).astype(np.float32)
        return corrupted

    raise ValueError(f"Unsupported corruption family: {family!r}")


class RecordedNWPErrorReplayer:
    """Clock-aligned replay of archived NWP day-ahead forecast errors onto covariates."""

    def __init__(self, error_trace: np.ndarray) -> None:
        if error_trace.ndim != 2:
            raise ValueError(f"Expected 2D error trace [T, K_trace], got shape {error_trace.shape}")
        self._trace = np.asarray(error_trace, dtype=np.float32)
        self._cursor = 0

    def reset(self) -> None:
        """Reset stream replay cursor to the start of the recorded error trace."""
        self._cursor = 0

    def __call__(
        self,
        future_covariates: np.ndarray,
        family: str,
        severity: float | int,
        rng: np.random.RandomState,
    ) -> np.ndarray:
        if family != "real":
            return apply_covariate_corruption(future_covariates, family, severity, rng)
        horizon, n_cov = future_covariates.shape
        offset = self._cursor % (len(self._trace) - horizon)
        self._cursor += 1
        err_slice = self._trace[offset : offset + horizon, :n_cov]
        if err_slice.shape[1] < n_cov:
            repeats = int(np.ceil(n_cov / err_slice.shape[1]))
            err_slice = np.tile(err_slice, (1, repeats))[:, :n_cov]
        return future_covariates + float(severity) * err_slice
