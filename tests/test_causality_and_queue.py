"""Unit tests for MaturedFeedbackQueue strict causality and MaturedEMA."""

from __future__ import annotations

import numpy as np
import pytest

from onrel.controllers.base import MaturedEMA, MaturedFeedbackQueue


def test_matured_queue_enforces_strict_causality() -> None:
    """Forecast at origin s must NEVER release before s + H + d."""
    delay = 24 + 6  # H=24, d=6 => D=30
    queue: MaturedFeedbackQueue[str] = MaturedFeedbackQueue(maturation_delay=delay)

    queue.push(issue_origin=100, payload="origin_100")
    queue.push(issue_origin=101, payload="origin_101")
    assert len(queue) == 2

    # Partial horizon (t=129 < 130): zero leakage!
    assert queue.pop_matured(current_origin=129) == []
    assert len(queue) == 2

    # Exact maturation boundary (t=130): only origin 100 matures
    released = queue.pop_matured(current_origin=130)
    assert len(released) == 1
    assert released[0].issue_origin == 100
    assert released[0].payload == "origin_100"
    assert len(queue) == 1

    # Next step (t=131): origin 101 matures
    released_next = queue.pop_matured(current_origin=131)
    assert len(released_next) == 1
    assert released_next[0].issue_origin == 101
    assert len(queue) == 0


def test_matured_queue_rejects_non_monotonic_origins() -> None:
    queue: MaturedFeedbackQueue[int] = MaturedFeedbackQueue(maturation_delay=24)
    queue.push(issue_origin=50, payload=1)
    with pytest.raises(ValueError, match="non-decreasing"):
        queue.push(issue_origin=49, payload=2)


def test_matured_ema_updates() -> None:
    ema = MaturedEMA(dims=2, decay=0.9, init_value=1.0)
    np.testing.assert_allclose(ema.value, [1.0, 1.0])
    ema.update(np.array([2.0, 0.0]))
    np.testing.assert_allclose(ema.value, [1.1, 0.9])
