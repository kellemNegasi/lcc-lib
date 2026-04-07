from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lcc_lib.config import ClusteringConfig, LCCConfig, QuantizationConfig, SimulationConfig
from lcc_lib.protocols.aggregation import SecureAggregator
from lcc_lib.protocols.grouping import GroupedSecureReducer
from lcc_lib.utils.math_utils import assign_to_nearest_centroid, centroid_shift
from lcc_lib.utils.validation import validate_clustering_inputs


@dataclass(frozen=True)
class ClusteringResult:
    """Result of a clustering fit loop."""

    centroids: np.ndarray
    labels: np.ndarray
    iterations: int


class PlainKMeans:
    """Small NumPy baseline used to validate the secure centroid updates."""

    def __init__(self, config: ClusteringConfig) -> None:
        self.config = config

    def fit(self, features: np.ndarray, initial_centroids: np.ndarray) -> ClusteringResult:
        features, centroids = validate_clustering_inputs(
            features=features,
            initial_centroids=initial_centroids,
            n_clusters=self.config.n_clusters,
        )

        current = centroids.copy()
        labels = assign_to_nearest_centroid(features, current)
        for iteration in range(1, self.config.max_iterations + 1):
            labels = assign_to_nearest_centroid(features, current)
            updated = self._recompute_centroids(features, labels, current)
            shift = centroid_shift(current, updated)
            current = updated
            if shift <= self.config.tolerance:
                break

        labels = assign_to_nearest_centroid(features, current)
        return ClusteringResult(centroids=current, labels=labels, iterations=iteration)

    def _recompute_centroids(
        self, features: np.ndarray, labels: np.ndarray, previous_centroids: np.ndarray
    ) -> np.ndarray:
        updated = previous_centroids.copy()
        for cluster_id in range(self.config.n_clusters):
            cluster_points = features[labels == cluster_id]
            if cluster_points.size:
                updated[cluster_id] = cluster_points.mean(axis=0)
        return updated


class SecureClustering:
    """Secure centroid recomputation using grouped secure reductions."""

    def __init__(
        self,
        config: ClusteringConfig,
        lcc_config: LCCConfig,
        quantization_config: QuantizationConfig,
        simulation_config: SimulationConfig | None = None,
    ) -> None:
        self.config = config
        self.aggregator = SecureAggregator(
            lcc_config=lcc_config,
            quantization_config=quantization_config,
            simulation_config=simulation_config,
        )
        self.reducer = GroupedSecureReducer(self.aggregator)

    def fit_secure(
        self, features: np.ndarray, initial_centroids: np.ndarray
    ) -> ClusteringResult:
        features, centroids = validate_clustering_inputs(
            features=features,
            initial_centroids=initial_centroids,
            n_clusters=self.config.n_clusters,
        )

        current = centroids.copy()
        labels = assign_to_nearest_centroid(features, current)
        for iteration in range(1, self.config.max_iterations + 1):
            labels = assign_to_nearest_centroid(features, current)
            _, _, updated = self.reducer.secure_groupby_mean(
                values=features,
                group_ids=labels,
                n_groups=self.config.n_clusters,
                previous_means=current,
            )
            shift = centroid_shift(current, updated)
            current = updated
            if shift <= self.config.tolerance:
                break

        labels = assign_to_nearest_centroid(features, current)
        return ClusteringResult(centroids=current, labels=labels, iterations=iteration)
