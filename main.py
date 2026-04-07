from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from lcc_lib import (  # noqa: E402
    ClusteringConfig,
    LCCConfig,
    PlainKMeans,
    QuantizationConfig,
    SecureAggregator,
    SecureClustering,
    SimulationConfig,
)


def run_secure_aggregation_demo() -> None:
    aggregator = SecureAggregator(
        lcc_config=LCCConfig(n_helpers=5, privacy_threshold=2, reconstruction_threshold=3),
        quantization_config=QuantizationConfig(precision_bits=16),
        simulation_config=SimulationConfig(random_seed=7, active_helpers=4),
    )

    client_vectors = np.array(
        [
            [0.25, 1.50, -0.75],
            [1.25, -0.50, 0.50],
            [0.50, 0.25, 1.25],
            [-0.25, 0.75, 0.25],
        ],
        dtype=np.float64,
    )
    weights = np.array([1.0, 2.0, 1.0, 3.0], dtype=np.float64)

    plaintext_sum = client_vectors.sum(axis=0)
    plaintext_mean = client_vectors.mean(axis=0)
    plaintext_weighted_mean = np.average(client_vectors, axis=0, weights=weights)

    secure_sum = aggregator.aggregate_sum(client_vectors)
    secure_mean = aggregator.aggregate_mean(client_vectors)
    secure_weighted_mean = aggregator.aggregate_weighted_mean(client_vectors, weights)

    print("Secure aggregation demo")
    print(f"Plaintext sum:        {plaintext_sum}")
    print(f"Secure sum:           {secure_sum}")
    print(f"Plaintext mean:       {plaintext_mean}")
    print(f"Secure mean:          {secure_mean}")
    print(f"Plaintext wmean:      {plaintext_weighted_mean}")
    print(f"Secure weighted mean: {secure_weighted_mean}")


def run_secure_clustering_demo() -> None:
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

    lcc_config = LCCConfig(n_helpers=6, privacy_threshold=2, reconstruction_threshold=3)
    quantization_config = QuantizationConfig(precision_bits=16)
    simulation_config = SimulationConfig(random_seed=11, active_helpers=4)
    clustering_config = ClusteringConfig(n_clusters=2, max_iterations=10, tolerance=1e-9)

    plain_model = PlainKMeans(config=clustering_config)
    secure_model = SecureClustering(
        config=clustering_config,
        lcc_config=lcc_config,
        quantization_config=quantization_config,
        simulation_config=simulation_config,
    )

    plain_result = plain_model.fit(features, initial_centroids)
    secure_result = secure_model.fit_secure(features, initial_centroids)

    print("\nSecure clustering demo")
    print(f"Plaintext centroids:\n{plain_result.centroids}")
    print(f"Secure centroids:\n{secure_result.centroids}")
    print(f"Plaintext labels: {plain_result.labels}")
    print(f"Secure labels:    {secure_result.labels}")


def main() -> None:
    run_secure_aggregation_demo()
    run_secure_clustering_demo()


if __name__ == "__main__":
    main()
