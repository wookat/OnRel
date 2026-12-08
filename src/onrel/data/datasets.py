"""Dataset loaders, chronological splits, standardization, and rolling windows."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EPF_MARKETS: tuple[str, ...] = ("NP", "PJM", "BE", "FR", "DE")
USGS_HYDROLOGY_GAUGES: tuple[str, ...] = ("12167000", "11532500", "12134500", "14301000")


@dataclass(frozen=True)
class ChronologicalSplits:
    """Indices demarcating chronological train / validation / test partitions."""

    train_end: int
    val_end: int
    test_end: int


def chronological_splits(
    total_steps: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
) -> ChronologicalSplits:
    """Compute chronological (train_end, val_end, test_end) indices without shuffling."""
    train_end = int(total_steps * train_ratio)
    val_end = int(total_steps * (train_ratio + val_ratio))
    return ChronologicalSplits(train_end=train_end, val_end=val_end, test_end=total_steps)


def standardize_series(
    data: np.ndarray,
    train_end: int,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize multivariate series [T, K+1] using training-prefix statistics only."""
    mean = data[:train_end].mean(axis=0)
    std = data[:train_end].std(axis=0) + eps
    return (data - mean) / std, mean, std


def rolling_origin_indices(
    total_steps: int,
    seq_len: int,
    pred_len: int,
    start: int,
    end: int,
    stride: int = 1,
) -> list[int]:
    """Return valid forecast origin indices s in [max(start, seq_len), end - pred_len]."""
    first_origin = max(start, seq_len)
    last_origin = end - pred_len + 1
    return list(range(first_origin, last_origin, stride))


def load_epf_market(
    market: str,
    data_dir: str | Path | None = None,
) -> np.ndarray:
    """Load an electricity price market CSV into [T, 3] = [cov_1, cov_2, target_price]."""
    root = Path(data_dir or os.environ.get("ONREL_EPF_DIR", os.path.expanduser("~/epf")))
    csv_path = root if root.suffix.lower() == ".csv" else root / f"{market}.csv"
    rows: list[list[float]] = []
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            rows.append([float(v) for v in row[1:]])
    arr = np.asarray(rows, dtype=np.float32)
    return np.concatenate([arr[:, 1:], arr[:, :1]], axis=1)


def load_usgs_hydrology_gauge(csv_path: str | Path) -> np.ndarray:
    """Load a native-issue-time USGS gauge CSV into [T, 3] = [precip_fc, temp_fc, log1p(flow)]."""
    rows: list[list[float]] = []
    with Path(csv_path).open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            rows.append([float(v) for v in row[1:]])
    arr = np.asarray(rows, dtype=np.float32)
    arr[:, 2] = np.log1p(arr[:, 2])
    return arr
