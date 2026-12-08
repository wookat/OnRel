"""Data loading, chronological splitting, and covariate corruption protocols."""

from onrel.data.corruptions import (
    CANONICAL_EPF_CORRUPTIONS,
    HYDROLOGY_CONFIRMATORY_CORRUPTIONS,
    NWP_REPLAY_SCALES,
    CorruptionSpec,
    RecordedNWPErrorReplayer,
    apply_covariate_corruption,
)
from onrel.data.datasets import (
    EPF_MARKETS,
    USGS_HYDROLOGY_GAUGES,
    ChronologicalSplits,
    chronological_splits,
    load_epf_market,
    load_usgs_hydrology_gauge,
    rolling_origin_indices,
    standardize_series,
)

__all__ = [
    "CANONICAL_EPF_CORRUPTIONS",
    "ChronologicalSplits",
    "CorruptionSpec",
    "EPF_MARKETS",
    "HYDROLOGY_CONFIRMATORY_CORRUPTIONS",
    "NWP_REPLAY_SCALES",
    "RecordedNWPErrorReplayer",
    "USGS_HYDROLOGY_GAUGES",
    "apply_covariate_corruption",
    "chronological_splits",
    "load_epf_market",
    "load_usgs_hydrology_gauge",
    "rolling_origin_indices",
    "standardize_series",
]
