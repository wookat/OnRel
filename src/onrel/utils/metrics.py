"""Forecasting error metrics, endogenous-relative ratios, and hindsight oracles."""

from __future__ import annotations

import numpy as np


def horizon_mse(prediction: np.ndarray, target: np.ndarray) -> float:
    """Mean squared error over a single H-step forecast horizon."""
    diff = np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.mean(diff * diff))


def horizon_mae(prediction: np.ndarray, target: np.ndarray) -> float:
    """Mean absolute error over a single H-step forecast horizon."""
    diff = np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.mean(np.abs(diff)))


def relative_ratio(method_loss: float, reference_loss: float, eps: float = 1e-12) -> float:
    """Ratio of a method's error to the endogenous-only reference (< 1 means improvement)."""
    return float(method_loss / max(float(reference_loss), eps))


def oracle_convex_combination(
    pred_endogenous: np.ndarray,
    pred_covariate: np.ndarray,
    target: np.ndarray,
    eps: float = 1e-12,
) -> tuple[np.ndarray, float]:
    """Compute the hindsight per-origin MSE-optimal convex combination in [0, 1]."""
    delta = pred_covariate - pred_endogenous
    denom = float(np.sum(delta * delta)) + eps
    numer = float(np.dot(target - pred_endogenous, delta))
    weight = float(np.clip(numer / denom, 0.0, 1.0))
    combined = (1.0 - weight) * pred_endogenous + weight * pred_covariate
    return combined, weight
