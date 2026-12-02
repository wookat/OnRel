"""Causal matured-feedback queue and streaming exponential moving averages."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np

TPayload = TypeVar("TPayload")


@dataclass(frozen=True)
class PendingForecast(Generic[TPayload]):
    """In-flight forecast record awaiting full target maturation at ``mature_step``."""

    mature_step: int
    issue_origin: int
    payload: TPayload


class MaturedFeedbackQueue(Generic[TPayload]):
    """FIFO maturation buffer enforcing strict causal feedback release (s + H + d <= t).

    Forecasts issued at origin ``s`` over horizon ``H`` with extra reporting delay ``d``
    become eligible for controller updates if and only if ``s + H + d <= current_origin``.
    Partial-horizon observations are never released.
    """

    def __init__(self, maturation_delay: int) -> None:
        if maturation_delay < 1:
            raise ValueError(f"maturation_delay must be >= 1, got {maturation_delay}")
        self.maturation_delay = int(maturation_delay)
        self._queue: deque[PendingForecast[TPayload]] = deque()

    def __len__(self) -> int:
        """Number of unmatured in-flight forecasts currently in the queue (|Q_t| <= D)."""
        return len(self._queue)

    def push(self, issue_origin: int, payload: TPayload) -> None:
        """Enqueue an issued forecast to mature at ``issue_origin + maturation_delay``."""
        mature_at = int(issue_origin) + self.maturation_delay
        if self._queue and mature_at < self._queue[-1].mature_step:
            raise ValueError("Forecast origins must be pushed in non-decreasing chronological order.")
        self._queue.append(PendingForecast(mature_step=mature_at, issue_origin=int(issue_origin), payload=payload))

    def pop_matured(self, current_origin: int) -> list[PendingForecast[TPayload]]:
        """Pop and return all records whose full horizon has matured by ``current_origin``."""
        matured: list[PendingForecast[TPayload]] = []
        while self._queue and self._queue[0].mature_step <= current_origin:
            matured.append(self._queue.popleft())
        return matured


class MaturedEMA:
    """Streaming exponential moving average updated strictly on matured losses."""

    def __init__(self, dims: int = 1, decay: float = 0.98, init_value: float = 1.0) -> None:
        self.decay = float(decay)
        self._state = np.full(dims, float(init_value), dtype=np.float64)

    def update(self, error: float | np.ndarray) -> np.ndarray:
        """Update EMA state with a newly matured scalar or vector loss."""
        self._state = self.decay * self._state + (1.0 - self.decay) * np.asarray(error, dtype=np.float64)
        return self._state

    @property
    def value(self) -> np.ndarray:
        """Current EMA vector."""
        return self._state

    @property
    def scalar(self) -> float:
        """Current scalar EMA value (valid when dims == 1)."""
        return float(self._state[0])
