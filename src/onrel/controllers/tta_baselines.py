"""Leakage-free Test-Time Adaptation (TTA) baselines: TAFAS and PROCEED-lite."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from onrel.models.backbones import BaseCovariateForecaster


class GatedCalibrationModule(nn.Module):
    """Zero-initialized residual linear calibration module (Kim et al., AAAI 2025)."""

    def __init__(self, window_len: int, gating_init: float = 0.01) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(window_len, window_len))
        self.bias = nn.Parameter(torch.zeros(window_len))
        self.gating = nn.Parameter(gating_init * torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(self.gating) * (x @ self.weight + self.bias)


class TAFASAdapter:
    """Leakage-free TAFAS wrapper updating input/output calibration on matured windows only."""

    def __init__(
        self,
        frozen_backbone: BaseCovariateForecaster,
        seq_len: int,
        pred_len: int,
        device: torch.device,
        learning_rate: float = 1e-4,
        grad_steps: int = 1,
    ) -> None:
        self.backbone = frozen_backbone
        self.in_calib = GatedCalibrationModule(seq_len).to(device)
        self.out_calib = GatedCalibrationModule(pred_len).to(device)
        self.optimizer = torch.optim.Adam(
            list(self.in_calib.parameters()) + list(self.out_calib.parameters()),
            lr=learning_rate,
        )
        self.grad_steps = int(grad_steps)

    @torch.no_grad()
    def predict(self, target_history: torch.Tensor, future_covariates: torch.Tensor) -> torch.Tensor:
        return self.out_calib(self.backbone(self.in_calib(target_history), future_covariates))

    def adapt_on_matured(
        self,
        target_history: torch.Tensor,
        future_covariates: torch.Tensor,
        matured_target: torch.Tensor,
    ) -> None:
        with torch.enable_grad():
            for _ in range(self.grad_steps):
                pred = self.out_calib(self.backbone(self.in_calib(target_history), future_covariates))
                loss = ((pred - matured_target) ** 2).mean()
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()


class ProceedLiteAdapter(nn.Module):
    """Drift-conditioned low-rank output correction adapter (Zhao & Shen, KDD 2025)."""

    def __init__(
        self,
        n_covariates: int,
        pred_len: int,
        device: torch.device,
        rank: int = 8,
        learning_rate: float = 3e-4,
    ) -> None:
        super().__init__()
        drift_dim = 2 + 2 * n_covariates
        self.encoder = nn.Sequential(nn.Linear(drift_dim, 32), nn.ReLU(), nn.Linear(32, rank))
        self.decoder = nn.Linear(rank, pred_len)
        self.gating = nn.Parameter(0.01 * torch.ones(1))
        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    @staticmethod
    def compute_drift_vector(
        target_history_np: np.ndarray,
        future_covariates_np: np.ndarray,
        train_stats: tuple[float, float, np.ndarray, np.ndarray],
    ) -> np.ndarray:
        t_mean, t_std, c_mean, c_std = train_stats
        vec = [float(target_history_np.mean() - t_mean), float(target_history_np.std() - t_std)]
        vec.extend(list(future_covariates_np.mean(axis=0) - c_mean))
        vec.extend(list(future_covariates_np.std(axis=0) - c_std))
        return np.asarray(vec, dtype=np.float32)

    def correction(self, drift_tensor: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.gating) * self.decoder(self.encoder(drift_tensor))

    def adapt_on_matured(
        self,
        frozen_base_pred: torch.Tensor,
        drift_tensor: torch.Tensor,
        matured_target: torch.Tensor,
    ) -> None:
        with torch.enable_grad():
            loss = (((frozen_base_pred + self.correction(drift_tensor)) - matured_target) ** 2).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
