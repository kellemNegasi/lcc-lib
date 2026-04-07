from __future__ import annotations

import numpy as np

from lcc_lib import (
    ClusteringConfig,
    LCCConfig,
    PlainKMeans,
    QuantizationConfig,
    SecureClustering,
    SimulationConfig,
)


def test_secure_clustering_matches_plaintext_baseline() -> None:
    features = np.array(
        [
            [0.0, 0.0],
            [0.2, -0.1],
            [0.1, 0.2],
            [4.8, 5.0],
            [5.1, 4.9],
            [5.0, 5.2],
        ],
        dtype=np.float64,
    )
    initial_centroids = np.array([[0.0, 0.1], [5.0, 5.0]], dtype=np.float64)

    clustering_config = ClusteringConfig(n_clusters=2, max_iterations=10, tolerance=1e-9)
    plain_model = PlainKMeans(config=clustering_config)
    secure_model = SecureClustering(
        config=clustering_config,
        lcc_config=LCCConfig(n_helpers=6, privacy_threshold=2, reconstruction_threshold=3),
        quantization_config=QuantizationConfig(precision_bits=16),
        simulation_config=SimulationConfig(random_seed=23, active_helpers=4),
    )

    plain_result = plain_model.fit(features, initial_centroids)
    secure_result = secure_model.fit_secure(features, initial_centroids)

    np.testing.assert_array_equal(secure_result.labels, plain_result.labels)
    np.testing.assert_allclose(
        secure_result.centroids,
        plain_result.centroids,
        atol=2e-5,
        rtol=0.0,
    )
