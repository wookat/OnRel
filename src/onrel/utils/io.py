"""Cryptographic hashing and atomic result-bundle serialization utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json_atomic(path: str | Path, payload: dict[str, Any], indent: int = 2) -> None:
    """Write a JSON file atomically via a temporary sibling file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=indent, sort_keys=True)
    tmp_path.replace(target)


def save_verified_bundle(
    json_path: str | Path,
    npz_path: str | Path,
    record: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Save compressed per-origin trace arrays alongside a SHA-256-linked JSON record."""
    npz_target = Path(npz_path)
    npz_target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_target, **arrays)

    enriched = dict(record)
    enriched["trace"] = {
        "file": npz_target.name,
        "sha256": compute_sha256(npz_target),
    }
    save_json_atomic(json_path, enriched)
    return enriched


def validate_verified_bundle(
    json_path: str | Path,
    expected_identity: dict[str, Any],
    required_metrics: set[str] | frozenset[str],
) -> dict[str, Any]:
    """Validate an existing JSON + NPZ experiment bundle without overwriting."""
    target = Path(json_path)
    with target.open("r", encoding="utf-8") as handle:
        record: dict[str, Any] = json.load(handle)

    for key, expected_value in expected_identity.items():
        if record.get(key) != expected_value:
            raise RuntimeError(
                f"Incompatible bundle {target}: key '{key}'={record.get(key)!r} != {expected_value!r}"
            )

    metrics = record.get("metrics", {})
    if not set(required_metrics).issubset(metrics):
        missing = sorted(set(required_metrics) - set(metrics))
        raise RuntimeError(f"Bundle {target} is missing required metrics: {missing}")

    trace_meta = record.get("trace", {})
    trace_path = target.parent / trace_meta.get("file", "")
    if not trace_path.is_file() or compute_sha256(trace_path) != trace_meta.get("sha256"):
        raise RuntimeError(f"Trace integrity check failed for bundle {target}")

    return record
