"""Deterministic random-seed utilities for reproducible training and streaming."""

from __future__ import annotations

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed NumPy and PyTorch RNGs deterministically for offline model training."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_stream_rng(seed: int, offset: int = 1000) -> np.random.RandomState:
    """Create an isolated legacy-compatible stream RNG for covariate corruption."""
    return np.random.RandomState(offset + int(seed))
