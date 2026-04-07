"""Reusable LCC-inspired secure aggregation and clustering primitives."""

from lcc_lib.config import (
    ClusteringConfig,
    LCCConfig,
    QuantizationConfig,
    SimulationConfig,
)
from lcc_lib.protocols.aggregation import SecureAggregator
from lcc_lib.protocols.clustering import ClusteringResult, PlainKMeans, SecureClustering
from lcc_lib.protocols.grouping import GroupedSecureReducer

__all__ = [
    "ClusteringConfig",
    "ClusteringResult",
    "GroupedSecureReducer",
    "LCCConfig",
    "PlainKMeans",
    "QuantizationConfig",
    "SecureAggregator",
    "SecureClustering",
    "SimulationConfig",
]
