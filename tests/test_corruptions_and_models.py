"""Unit tests for covariate corruption protocols, backbones, and offline training."""

from __future__ import annotations

import numpy as np
import torch

from onrel.config import TrainingConfig, WindowConfig
from onrel.data import (
    RecordedNWPErrorReplayer,
    apply_covariate_corruption,
    chronological_splits,
    standardize_series,
)
from onrel.models import BACKBONE_REGISTRY, build_backbone, train_frozen_branches


def test_stale_1_0_and_lag_24_are_bitwise_identical_at_h24() -> None:
    """Paper Section 'Experimental Setup': At H=24, full staleness and 24h lag are bitwise identical."""
    rng = np.random.RandomState(42)
    clean_cov = rng.randn(24, 3).astype(np.float32)

    stale_full = apply_covariate_corruption(clean_cov, "stale", 1.0, np.random.RandomState(0))
    lag_24 = apply_covariate_corruption(clean_cov, "lag", 24, np.random.RandomState(99))
    assert np.array_equal(stale_full, lag_24)


def test_all_corruption_modes_preserve_shape_and_dtype() -> None:
    clean_cov = np.ones((24, 2), dtype=np.float32)
    for family, severity in [
        ("none", 0.0),
        ("missing", 0.5),
        ("noise", 1.0),
        ("stale", 0.5),
        ("lag", 6),
        ("fcerr", 1.0),
    ]:
        out = apply_covariate_corruption(clean_cov, family, severity, np.random.RandomState(7))
        assert out.shape == (24, 2)
        assert out.dtype == np.float32

    trace = np.linspace(-1.0, 1.0, 200, dtype=np.float32).reshape(100, 2)
    replayer = RecordedNWPErrorReplayer(trace)
    replayed = replayer(clean_cov, "real", 1.5, np.random.RandomState(7))
    assert replayed.shape == (24, 2)


def test_all_backbones_forward_and_frozen_training() -> None:
    device = torch.device("cpu")
    seq_len, pred_len, n_cov = 32, 8, 2
    xt = torch.randn(4, seq_len)
    cf = torch.randn(4, pred_len, n_cov)

    for name in BACKBONE_REGISTRY:
        model = build_backbone(name, seq_len=seq_len, pred_len=pred_len, n_covariates=n_cov)
        out = model(xt, cf)
        assert out.shape == (4, pred_len)

    rng = np.random.RandomState(0)
    raw = rng.randn(240, 3).astype(np.float32)
    sp = chronological_splits(len(raw))
    data, _, _ = standardize_series(raw, sp.train_end)
    win = WindowConfig(seq_len=seq_len, pred_len=pred_len)
    tcfg = TrainingConfig(epochs=2, batch_size=32)

    branches = train_frozen_branches("mlp", data, sp.train_end, device, seed=0, window=win, config=tcfg)
    assert not any(p.requires_grad for p in branches.endogenous.parameters())
    assert not any(p.requires_grad for p in branches.covariate_dropout.parameters())
