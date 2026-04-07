from __future__ import annotations

from typing import Sequence

import numpy as np

from lcc_lib.config import LCCConfig


def validate_lcc_config(config: LCCConfig) -> None:
    if config.n_helpers <= 0:
        raise ValueError("n_helpers must be positive.")
    if config.privacy_threshold < 0:
        raise ValueError("privacy_threshold must be non-negative.")
    if config.resolved_reconstruction_threshold < config.minimum_reconstruction_threshold:
        raise ValueError(
            "reconstruction_threshold must be at least privacy_threshold + 1."
        )
    if config.resolved_reconstruction_threshold > config.n_helpers:
        raise ValueError("reconstruction_threshold cannot exceed n_helpers.")


def stack_client_payloads(
    payloads: Sequence[np.ndarray] | np.ndarray,
    dtype: np.dtype | type[np.floating] | type[np.integer],
) -> np.ndarray:
    if isinstance(payloads, np.ndarray):
        array = np.asarray(payloads, dtype=dtype)
        if array.ndim == 0:
            raise ValueError("At least one client payload is required.")
        if array.ndim == 1:
            return array[np.newaxis, ...]
        return array

    if not payloads:
        raise ValueError("At least one client payload is required.")
    stacked = np.stack([np.asarray(payload, dtype=dtype) for payload in payloads], axis=0)
    return stacked


def ensure_safe_quantized_sum(values: np.ndarray, scale: int, prime: int) -> None:
    """Reject inputs whose aggregate magnitude would wrap around the field."""

    max_component_sum = float(np.max(np.sum(np.abs(values), axis=0)))
    if max_component_sum * scale >= (prime - 1) / 2:
        raise ValueError(
            "Quantized aggregate may overflow the finite field. "
            "Choose a larger prime, lower precision_bits, or smaller values."
        )


def validate_group_ids(group_ids: np.ndarray, n_groups: int, n_rows: int) -> None:
    if group_ids.ndim != 1 or group_ids.shape[0] != n_rows:
        raise ValueError("group_ids must be one-dimensional and match the number of rows.")
    if n_groups <= 0:
        raise ValueError("n_groups must be positive.")
    if np.any(group_ids < 0) or np.any(group_ids >= n_groups):
        raise ValueError("group_ids must be in the range [0, n_groups).")


def validate_clustering_inputs(
    features: np.ndarray,
    initial_centroids: np.ndarray,
    n_clusters: int,
) -> tuple[np.ndarray, np.ndarray]:
    feature_array = np.asarray(features, dtype=np.float64)
    centroid_array = np.asarray(initial_centroids, dtype=np.float64)

    if feature_array.ndim != 2:
        raise ValueError("features must be a two-dimensional array.")
    if centroid_array.ndim != 2:
        raise ValueError("initial_centroids must be a two-dimensional array.")
    if centroid_array.shape[0] != n_clusters:
        raise ValueError("initial_centroids must contain exactly n_clusters rows.")
    if feature_array.shape[1] != centroid_array.shape[1]:
        raise ValueError("Feature dimension and centroid dimension must match.")
    return feature_array, centroid_array
