"""High-level secure aggregation entrypoints and tensor flattening helpers."""

from lcc_lib.aggregation.flattening import FlattenedTensorLayout, flatten_tensor_list, restore_tensor_list
from lcc_lib.aggregation.secure_aggregator import (
    ClientPayloadEncoder,
    EncodedClientUpdate,
    EncodedShareAggregator,
    SecureAggregationConfig,
    SecureAggregationResult,
    SecureAggregator,
)

__all__ = [
    "ClientPayloadEncoder",
    "EncodedClientUpdate",
    "EncodedShareAggregator",
    "FlattenedTensorLayout",
    "SecureAggregationConfig",
    "SecureAggregationResult",
    "SecureAggregator",
    "flatten_tensor_list",
    "restore_tensor_list",
]
