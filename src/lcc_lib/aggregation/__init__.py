"""High-level secure aggregation entrypoints and tensor flattening helpers."""

from lcc_lib.aggregation.flattening import FlattenedTensorLayout, flatten_tensor_list, restore_tensor_list
from lcc_lib.aggregation.secure_aggregator import (
    SecureAggregationConfig,
    SecureAggregationResult,
    SecureAggregator,
)

__all__ = [
    "FlattenedTensorLayout",
    "SecureAggregationConfig",
    "SecureAggregationResult",
    "SecureAggregator",
    "flatten_tensor_list",
    "restore_tensor_list",
]
