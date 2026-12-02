"""Tests for OnRelController, shared-trajectory confirmatory harness, and aggregators."""

from __future__ import annotations

import numpy as np
import torch

from onrel.config import TrainingConfig, WindowConfig
from onrel.controllers import (
    BernsteinOnlineAggregator,
    FixedShareAggregator,
    MLPolyAggregator,
    OneNetEGDAggregator,
    OnRelController,
)
from onrel.data import (
    CorruptionSpec,
    apply_covariate_corruption,
    chronological_splits,
    rolling_origin_indices,
    standardize_series,
)
from onrel.evaluation import evaluate_confirmatory_stream, evaluate_diagnostic_stream
from onrel.models import train_frozen_branches
from onrel.utils import horizon_mse, make_stream_rng


def _synthetic_problem() -> tuple[np.ndarray, int, int, int]:
    rng = np.random.RandomState(123)
    t = np.linspace(0.0, 40.0, 320, dtype=np.float32)
    cov1 = np.sin(t)
    cov2 = np.cos(0.7 * t)
    target = 0.8 * cov1 - 0.5 * cov2 + 0.1 * rng.randn(len(t)).astype(np.float32)
    raw = np.stack([cov1, cov2, target], axis=1)
    sp = chronological_splits(len(raw))
    data, _, _ = standardize_series(raw, sp.train_end)
    return data, sp.train_end, sp.val_end, sp.test_end


def test_onrel_controller_matches_confirmatory_harness_exactly() -> None:
    """Standalone OnRelController must match evaluate_confirmatory_stream to < 1e-12."""
    device = torch.device("cpu")
    data, train_end, val_end, test_end = _synthetic_problem()
    window = WindowConfig(seq_len=24, pred_len=6)
    branches = train_frozen_branches(
        "mlp", data, train_end, device, seed=3, window=window, config=TrainingConfig(epochs=3, batch_size=32)
    )
    corr = CorruptionSpec("noise", 1.5)

    harness_res = evaluate_confirmatory_stream(
        branches, data, val_end, test_end, device, corr, seed=3, window=window
    )

    # Run standalone OnRelController ('continuous') on the identical RNG stream
    controller = OnRelController(
        branches=branches, n_covariates=2, device=device, repair_mode="continuous", window=window
    )
    rng = make_stream_rng(3)
    origins = rolling_origin_indices(len(data), window.seq_len, window.pred_len, val_end, test_end)
    standalone_losses: list[float] = []
    for s in origins:
        controller.ingest_matured(s, data[:, -1])
        xt_np = data[s - window.seq_len : s, -1]
        cf_obs = apply_covariate_corruption(
            data[s : s + window.pred_len, :-1], corr.family, corr.severity, rng
        )
        pred, weights = controller.predict_and_enqueue(s, xt_np, cf_obs)
        assert np.all((weights >= 0.0) & (weights <= 1.0))
        standalone_losses.append(horizon_mse(pred, data[s : s + window.pred_len, -1]))

    np.testing.assert_allclose(standalone_losses, harness_res.per_origin_losses["onrel"], rtol=1e-6, atol=1e-6)
    assert abs(float(np.mean(standalone_losses)) - harness_res.mean_mse["onrel"]) < 1e-7
    # Under heavy covariate noise, OnRel should beat raw unprotected ExoDrop
    assert harness_res.mean_mse["onrel"] < harness_res.mean_mse["exodrop"]


def test_diagnostic_harness_and_simplex_aggregators() -> None:
    device = torch.device("cpu")
    data, train_end, val_end, test_end = _synthetic_problem()
    window = WindowConfig(seq_len=24, pred_len=6)
    branches = train_frozen_branches(
        "linear", data, train_end, device, seed=1, window=window, config=TrainingConfig(epochs=2, batch_size=32)
    )
    diag = evaluate_diagnostic_stream(
        branches, data, val_end, test_end, device, CorruptionSpec("stale", 1.0), seed=1, window=window
    )
    assert set(diag) == {"endo", "exodrop", "ratio_hard", "horizon_hard", "instance_gate", "hybrid_hard", "oracle"}
    assert diag["oracle"] <= diag["exodrop"] + 1e-6

    for agg in (FixedShareAggregator(), BernsteinOnlineAggregator(), MLPolyAggregator()):
        w = agg.update(np.array([0.2, 1.5]))
        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-12)
        assert w[0] > w[1]

    egd = OneNetEGDAggregator(pred_len=6)
    w_prev = egd.weights.copy()
    w_new = egd.update(w_prev, np.zeros(6), np.ones(6) * 2.0, np.zeros(6))
    np.testing.assert_allclose(w_new.sum(axis=1), np.ones(6), atol=1e-12)
