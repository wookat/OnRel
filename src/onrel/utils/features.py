"""Instance-level covariate distribution-shift features for diagnostic heads."""

from __future__ import annotations

import numpy as np


def compute_covariate_drift_features(
    future_covariates: np.ndarray,
    train_mean: np.ndarray,
    train_std: np.ndarray,
    last_history_covariates: np.ndarray,
) -> np.ndarray:
    """Compute per-channel summary drift features over observed future covariates.

    For each channel j in {1, ..., K}, extracts three lightweight indicators:
      1. |mean(z_j)|: z-score mean shift over the H-step future block,
      2. |std(z_j) - 1|: dispersion deviation relative to standardized training scale,
      3. |c_{t+1,j} - c_{t,j}| / std_j: boundary step jump from the last observed step.

    Returns:
        Array of shape [K, 3] with dtype float32.
    """
    z_scores = (future_covariates - train_mean) / train_std
    mean_shift = np.abs(z_scores.mean(axis=0))
    std_shift = np.abs(z_scores.std(axis=0) - 1.0)
    step_jump = np.abs(future_covariates[0] - last_history_covariates) / train_std
    return np.stack([mean_shift, std_shift, step_jump], axis=1).astype(np.float32)
