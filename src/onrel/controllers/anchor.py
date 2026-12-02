"""Branch-level endogenous anchoring controllers and online expert aggregators."""

from __future__ import annotations

import numpy as np

from onrel.controllers.base import MaturedEMA


class ProjectedOGDAnchor:
    """Primary branch-level fusion controller using projected OGD on raw matured MSE.

    Updates the convex exposure weight w in [0, 1] on the covariate branch via:
        w <- Pi_{[0,1]}(w - (step_scale / sqrt(n)) * grad_w ||(1-w)f_e + w f_c - y||^2 / H)
    """

    def __init__(self, initial_weight: float = 0.5, step_scale: float = 0.5) -> None:
        self.weight = float(initial_weight)
        self.step_scale = float(step_scale)
        self.num_updates = 0

    def update(
        self,
        pred_endogenous: np.ndarray,
        pred_covariate_raw: np.ndarray,
        matured_target: np.ndarray,
    ) -> float:
        """Apply one projected gradient step from a newly matured window."""
        self.num_updates += 1
        direction = pred_covariate_raw - pred_endogenous
        residual = (1.0 - self.weight) * pred_endogenous + self.weight * pred_covariate_raw - matured_target
        grad = float(2.0 * np.mean(residual * direction))
        step_size = self.step_scale / np.sqrt(self.num_updates)
        self.weight = float(np.clip(self.weight - step_size * grad, 0.0, 1.0))
        return self.weight

    def fuse(self, pred_endogenous: np.ndarray, pred_covariate: np.ndarray) -> np.ndarray:
        """Convexly combine endogenous anchor and (raw or repaired) covariate prediction."""
        return (1.0 - self.weight) * pred_endogenous + self.weight * pred_covariate


class LossRatioGate:
    """Scalar or per-horizon matured loss-ratio gate g = E_0 / (E_0 + E_c)."""

    def __init__(self, dims: int = 1, ema_decay: float = 0.98) -> None:
        self.ema_endogenous = MaturedEMA(dims=dims, decay=ema_decay)
        self.ema_covariate = MaturedEMA(dims=dims, decay=ema_decay)

    def update(self, loss_endogenous: float | np.ndarray, loss_covariate: float | np.ndarray) -> None:
        self.ema_endogenous.update(loss_endogenous)
        self.ema_covariate.update(loss_covariate)

    @property
    def gate_weight(self) -> float | np.ndarray:
        e0 = self.ema_endogenous.value
        ec = self.ema_covariate.value
        ratio = e0 / (e0 + ec + 1e-12)
        return float(ratio[0]) if len(ratio) == 1 else ratio


class OnlineRidgeInstanceGate:
    """Closed-form online ridge regression mapping drift features to excess loss."""

    def __init__(
        self,
        feature_dim: int,
        ridge_penalty: float = 10.0,
        temperature: float = 20.0,
        warmup_windows: int = 20,
    ) -> None:
        self.gram = float(ridge_penalty) * np.eye(feature_dim + 1, dtype=np.float64)
        self.rhs = np.zeros(feature_dim + 1, dtype=np.float64)
        self.temperature = float(temperature)
        self.warmup_windows = int(warmup_windows)
        self.num_updates = 0

    @staticmethod
    def _augment(features: np.ndarray) -> np.ndarray:
        return np.concatenate([np.asarray(features, dtype=np.float64).ravel(), [1.0]])

    def predict_gate(self, features: np.ndarray) -> tuple[float | None, np.ndarray]:
        """Predict instance gate weight in (0, 1), or None before warmup matures."""
        x = self._augment(features)
        if self.num_updates < self.warmup_windows:
            return None, x
        coef = np.linalg.solve(self.gram, self.rhs)
        predicted_excess = float(x @ coef)
        gate = 1.0 / (1.0 + np.exp(np.clip(self.temperature * predicted_excess, -30.0, 30.0)))
        return float(gate), x

    def update(self, augmented_features: np.ndarray, clipped_excess_diff: float) -> None:
        self.gram += np.outer(augmented_features, augmented_features)
        self.rhs += augmented_features * float(clipped_excess_diff)
        self.num_updates += 1


class ExponentialWeightsAggregator:
    """Classical Exponentially Weighted Averaging (EWA) over K frozen branches."""

    def __init__(self, num_experts: int = 2, learning_rate: float = 1.0) -> None:
        self.num_experts = int(num_experts)
        self.learning_rate = float(learning_rate)
        self._weights = np.full(self.num_experts, 1.0 / self.num_experts, dtype=np.float64)

    @property
    def weights(self) -> np.ndarray:
        return self._weights

    def update(self, losses: np.ndarray) -> np.ndarray:
        scaled = self._weights * np.exp(-self.learning_rate * np.clip(losses, 0.0, 10.0))
        self._weights = scaled / (scaled.sum() + 1e-300)
        return self._weights


class FixedShareAggregator(ExponentialWeightsAggregator):
    """Herbster & Warmuth (1998) Fixed-Share switching-regime aggregator."""

    def __init__(
        self,
        num_experts: int = 2,
        learning_rate: float = 1.0,
        switching_rate: float = 0.02,
    ) -> None:
        super().__init__(num_experts=num_experts, learning_rate=learning_rate)
        self.switching_rate = float(switching_rate)

    def update(self, losses: np.ndarray) -> np.ndarray:
        scaled = self._weights * np.exp(-self.learning_rate * np.clip(losses, 0.0, 10.0))
        post = scaled / (scaled.sum() + 1e-300)
        self._weights = (1.0 - self.switching_rate) * post + self.switching_rate / self.num_experts
        return self._weights


class MLPolyAggregator:
    """Parameter-free polynomially weighted average forecaster (ML-Poly)."""

    def __init__(self, num_experts: int = 2) -> None:
        self.num_experts = int(num_experts)
        self.cum_regret = np.zeros(self.num_experts, dtype=np.float64)
        self.cum_sq_regret = np.zeros(self.num_experts, dtype=np.float64)

    @property
    def weights(self) -> np.ndarray:
        eta = 1.0 / (1.0 + self.cum_sq_regret)
        pos = eta * np.maximum(self.cum_regret, 0.0)
        total = float(pos.sum())
        return pos / total if total > 0.0 else np.full(self.num_experts, 1.0 / self.num_experts)

    def update(self, losses: np.ndarray) -> np.ndarray:
        w = self.weights
        regret = float(w @ losses) - np.asarray(losses, dtype=np.float64)
        self.cum_regret += regret
        self.cum_sq_regret += regret * regret
        return self.weights


class BernsteinOnlineAggregator:
    """Wintenberger (2017) Bernstein Online Aggregation (BOA)."""

    def __init__(self, num_experts: int = 2, excess_bound: float = 10.0) -> None:
        self.num_experts = int(num_experts)
        self.excess_bound = float(excess_bound)
        self._log_weights = np.full(self.num_experts, -np.log(self.num_experts), dtype=np.float64)
        self._variance = np.zeros(self.num_experts, dtype=np.float64)

    @property
    def weights(self) -> np.ndarray:
        shifted = np.exp(self._log_weights - self._log_weights.max())
        return shifted / shifted.sum()

    def update(self, losses: np.ndarray) -> np.ndarray:
        w = self.weights
        regret = np.clip(float(w @ losses) - np.asarray(losses, dtype=np.float64), -self.excess_bound, self.excess_bound)
        eta = np.minimum(1.0 / (2.0 * self.excess_bound), np.sqrt(np.log(self.num_experts) / (self._variance + 1e-12)))
        self._log_weights += eta * regret - (eta * regret) ** 2
        self._variance += regret * regret
        self._log_weights -= self._log_weights.max()
        return self.weights


class OneNetEGDAggregator:
    """Per-horizon Exponentiated Gradient Descent combiner over two frozen branches."""

    def __init__(self, pred_len: int, learning_rate: float = 0.05) -> None:
        self.learning_rate = float(learning_rate)
        self.weights = np.full((pred_len, 2), 0.5, dtype=np.float64)

    def fuse(self, pred_endogenous: np.ndarray, pred_covariate: np.ndarray) -> np.ndarray:
        return self.weights[:, 0] * pred_endogenous + self.weights[:, 1] * pred_covariate

    def update(
        self,
        issued_weights: np.ndarray,
        pred_endogenous: np.ndarray,
        pred_covariate: np.ndarray,
        matured_target: np.ndarray,
    ) -> np.ndarray:
        combined = issued_weights[:, 0] * pred_endogenous + issued_weights[:, 1] * pred_covariate
        residual = 2.0 * (combined - matured_target)
        grad = np.stack([residual * pred_endogenous, residual * pred_covariate], axis=1)
        unnorm = self.weights * np.exp(-self.learning_rate * np.clip(grad, -10.0, 10.0))
        self.weights = unnorm / unnorm.sum(axis=1, keepdims=True)
        return self.weights
