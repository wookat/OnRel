"""Frozen covariate-aware forecasting backbones with RevIN-style target normalization."""

from __future__ import annotations

import torch
import torch.nn as nn


class BaseCovariateForecaster(nn.Module):
    """Abstract base class sharing instance normalization over target history [B, L]."""

    def __init__(self, seq_len: int, pred_len: int, n_covariates: int) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_covariates = n_covariates

    @staticmethod
    def _normalize_history(
        target_history: torch.Tensor,
        eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = target_history.mean(dim=1, keepdim=True)
        std = target_history.std(dim=1, keepdim=True) + eps
        return (target_history - mean) / std, mean, std

    @staticmethod
    def _denormalize_forecast(
        normalized_forecast: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
    ) -> torch.Tensor:
        return normalized_forecast * std + mean


class LinearForecaster(BaseCovariateForecaster):
    """Direct linear forecaster mapping normalized history and flattened future covariates."""

    def __init__(self, seq_len: int, pred_len: int, n_covariates: int, **_: object) -> None:
        super().__init__(seq_len, pred_len, n_covariates)
        self.hist = nn.Linear(seq_len, pred_len)
        self.cov = nn.Linear(n_covariates * pred_len, pred_len)

    def forward(self, target_history: torch.Tensor, future_covariates: torch.Tensor) -> torch.Tensor:
        xn, mean, std = self._normalize_history(target_history)
        pred = self.hist(xn) + self.cov(future_covariates.flatten(start_dim=1))
        return self._denormalize_forecast(pred, mean, std)


class NBEATSxMLPForecaster(BaseCovariateForecaster):
    """NBEATSx-style residual MLP trunk over concatenated history and future covariates."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_covariates: int,
        hidden_dim: int = 256,
        depth: int = 2,
        **_: object,
    ) -> None:
        super().__init__(seq_len, pred_len, n_covariates)
        input_dim = seq_len + n_covariates * pred_len
        layers: list[nn.Module] = []
        for idx in range(depth):
            layers.extend([
                nn.Linear(input_dim if idx == 0 else hidden_dim, hidden_dim),
                nn.ReLU(),
            ])
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, pred_len)
        self.skip = nn.Linear(seq_len, pred_len)

    def forward(self, target_history: torch.Tensor, future_covariates: torch.Tensor) -> torch.Tensor:
        xn, mean, std = self._normalize_history(target_history)
        joint = torch.cat([xn, future_covariates.flatten(start_dim=1)], dim=1)
        pred = self.head(self.trunk(joint)) + self.skip(xn)
        return self._denormalize_forecast(pred, mean, std)


class TiDEForecaster(BaseCovariateForecaster):
    """TiDE-style dense encoder-decoder with per-step covariate feature projection."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_covariates: int,
        hidden_dim: int = 256,
        cov_proj_dim: int = 8,
        **_: object,
    ) -> None:
        super().__init__(seq_len, pred_len, n_covariates)
        self.cov_proj = nn.Sequential(nn.Linear(n_covariates, cov_proj_dim), nn.ReLU())
        self.enc = nn.Sequential(
            nn.Linear(seq_len + pred_len * cov_proj_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.dec = nn.Linear(hidden_dim, pred_len * cov_proj_dim)
        self.temporal = nn.Linear(2 * cov_proj_dim, 1)
        self.skip = nn.Linear(seq_len, pred_len)

    def forward(self, target_history: torch.Tensor, future_covariates: torch.Tensor) -> torch.Tensor:
        xn, mean, std = self._normalize_history(target_history)
        cov_feat = self.cov_proj(future_covariates)
        encoded = self.enc(torch.cat([xn, cov_feat.flatten(start_dim=1)], dim=1))
        decoded = self.dec(encoded).view(-1, self.pred_len, cov_feat.shape[-1])
        pred = self.temporal(torch.cat([decoded, cov_feat], dim=-1)).squeeze(-1) + self.skip(xn)
        return self._denormalize_forecast(pred, mean, std)


BACKBONE_REGISTRY: dict[str, type[BaseCovariateForecaster]] = {
    "linear": LinearForecaster,
    "mlp": NBEATSxMLPForecaster,
    "tide": TiDEForecaster,
}


def build_backbone(
    name: str,
    seq_len: int,
    pred_len: int,
    n_covariates: int,
    **kwargs: object,
) -> BaseCovariateForecaster:
    """Instantiate a registered forecasting backbone by canonical name."""
    key = name.lower()
    if key not in BACKBONE_REGISTRY:
        raise KeyError(f"Unknown backbone {name!r}; available: {sorted(BACKBONE_REGISTRY)}")
    return BACKBONE_REGISTRY[key](seq_len=seq_len, pred_len=pred_len, n_covariates=n_covariates, **kwargs)
