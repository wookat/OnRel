"""Channel-level leave-one-in probing and continuous/binary covariate repair."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from onrel.controllers.base import MaturedEMA
from onrel.models.backbones import BaseCovariateForecaster


@dataclass(frozen=True)
class RepairWeights:
    """Per-channel reliability weights in [0, 1]^K across discrete and graded rules."""

    binary_hard: np.ndarray
    continuous_linear: np.ndarray
    continuous_sqrt: np.ndarray


class ChannelRepairMechanism:
    """Matured leave-one-in channel scorer and continuous shrinkage repair rule.

    Maintains matured per-channel leave-one-in EMAs E_j(t) alongside endogenous
    EMA E_0(t), and shrinks unreliable future covariate channels toward zero
    (the missing-input fallback representation learned under exogenous dropout):

        a_{t,j} = min(1, tau * E_0(t) / E_j(t)),    c^{rep}_{t,j} = a_{t,j} * c_{t,j}.
    """

    def __init__(
        self,
        n_covariates: int,
        tolerance_tau: float = 1.05,
        ema_decay: float = 0.98,
    ) -> None:
        self.n_covariates = int(n_covariates)
        self.tolerance_tau = float(tolerance_tau)
        self.channel_ema = MaturedEMA(dims=self.n_covariates, decay=ema_decay)

    def run_leave_one_in_probes(
        self,
        covariate_model: BaseCovariateForecaster,
        target_history_tensor: torch.Tensor,
        observed_covariates: np.ndarray,
        device: torch.device,
    ) -> list[np.ndarray]:
        """Run K single-channel leave-one-in forward passes without backpropagation."""
        probe_preds: list[np.ndarray] = []
        for j in range(self.n_covariates):
            probe_input = np.zeros_like(observed_covariates)
            probe_input[:, j] = observed_covariates[:, j]
            probe_tensor = torch.from_numpy(probe_input).unsqueeze(0).to(device)
            probe_preds.append(covariate_model(target_history_tensor, probe_tensor)[0].cpu().numpy())
        return probe_preds

    def update(self, matured_probe_predictions: list[np.ndarray] | np.ndarray, matured_target: np.ndarray) -> np.ndarray:
        """Update per-channel leave-one-in EMAs from a fully matured target window."""
        per_channel_mse = np.asarray(
            [float(((matured_probe_predictions[j] - matured_target) ** 2).mean()) for j in range(self.n_covariates)],
            dtype=np.float64,
        )
        return self.channel_ema.update(per_channel_mse)

    def compute_weights(self, endogenous_ema_loss: float) -> RepairWeights:
        """Compute binary hard mask and continuous shrinkage vectors in [0, 1]^K."""
        ratio = np.maximum(
            self.channel_ema.value / (self.tolerance_tau * float(endogenous_ema_loss) + 1e-12),
            1e-12,
        )
        binary = (ratio <= 1.0).astype(np.float64)
        continuous_linear = np.minimum(1.0, ratio ** -1.0)
        continuous_sqrt = np.minimum(1.0, ratio ** -0.5)
        return RepairWeights(
            binary_hard=binary,
            continuous_linear=continuous_linear,
            continuous_sqrt=continuous_sqrt,
        )

    @staticmethod
    def apply_shrinkage(observed_covariates: np.ndarray, channel_weights: np.ndarray) -> np.ndarray:
        """Scale each future covariate channel j over the horizon by a_{t,j} in [0, 1]."""
        return observed_covariates * np.asarray(channel_weights, dtype=np.float32)[None, :]
