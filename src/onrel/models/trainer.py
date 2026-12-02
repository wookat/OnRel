"""Offline training routines for endogenous-only and exogenous-dropout branches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from onrel.config import TrainingConfig, WindowConfig
from onrel.data.datasets import rolling_origin_indices
from onrel.models.backbones import BACKBONE_REGISTRY, BaseCovariateForecaster
from onrel.utils.seeding import seed_everything


@dataclass
class FrozenBranchSet:
    """Container of offline-trained, deployment-frozen forecasting branches."""

    endogenous: BaseCovariateForecaster
    covariate_dropout: BaseCovariateForecaster
    covariate_clean: BaseCovariateForecaster | None = None


def train_forecaster(
    backbone: str | type[BaseCovariateForecaster],
    data: np.ndarray,
    train_end: int,
    device: torch.device,
    seed: int,
    covariate_dropout: float,
    window: WindowConfig = WindowConfig(),
    config: TrainingConfig = TrainingConfig(),
) -> BaseCovariateForecaster:
    """Train a single forecaster branch offline with deterministic seeding.

    Args:
        backbone: Registered backbone name ('linear', 'mlp', 'tide') or class.
        data: Standardized array [T, K+1] with target in last column.
        train_end: Exclusive upper index of the training split.
        device: PyTorch target device.
        seed: Random seed controlling initialization, batch shuffling, and dropout masks.
        covariate_dropout: Channel dropout probability (1.0 = endogenous-only,
            0.0 = clean covariate model, 0.3 = exogenous-dropout fallback branch).
        window: Lookback/horizon configuration.
        config: Optimizer & epoch configuration.
    """
    seed_everything(seed)
    n_cov = data.shape[1] - 1
    cls = BACKBONE_REGISTRY[backbone.lower()] if isinstance(backbone, str) else backbone
    model = cls(window.seq_len, window.pred_len, n_cov).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    origins = rolling_origin_indices(len(data), window.seq_len, window.pred_len, 0, train_end)

    seq_len, pred_len = window.seq_len, window.pred_len
    for _ in range(config.epochs):
        perm = np.random.permutation(len(origins))
        for start in range(0, len(perm), config.batch_size):
            batch_origins = [origins[idx] for idx in perm[start : start + config.batch_size]]
            xt = torch.stack([torch.from_numpy(data[s - seq_len : s, -1]) for s in batch_origins]).to(device)
            cf = torch.stack([torch.from_numpy(data[s : s + pred_len, :-1]) for s in batch_origins]).to(device)
            target = torch.stack([torch.from_numpy(data[s : s + pred_len, -1]) for s in batch_origins]).to(device)

            if covariate_dropout >= 1.0:
                cf = torch.zeros_like(cf)
            elif covariate_dropout > 0.0:
                keep_mask = (torch.rand(cf.shape[0], 1, cf.shape[2], device=device) > covariate_dropout).float()
                cf = cf * keep_mask

            loss = ((model(xt, cf) - target) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def train_frozen_branches(
    backbone: str | type[BaseCovariateForecaster],
    data: np.ndarray,
    train_end: int,
    device: torch.device,
    seed: int,
    include_clean_branch: bool = False,
    window: WindowConfig = WindowConfig(),
    config: TrainingConfig = TrainingConfig(),
) -> FrozenBranchSet:
    """Train the frozen endogenous anchor and exogenous-dropout covariate branch."""
    m_endo = train_forecaster(backbone, data, train_end, device, seed, 1.0, window, config)
    m_clean = (
        train_forecaster(backbone, data, train_end, device, seed, 0.0, window, config)
        if include_clean_branch
        else None
    )
    m_drop = train_forecaster(
        backbone, data, train_end, device, seed, config.exogenous_dropout, window, config
    )
    return FrozenBranchSet(endogenous=m_endo, covariate_dropout=m_drop, covariate_clean=m_clean)
