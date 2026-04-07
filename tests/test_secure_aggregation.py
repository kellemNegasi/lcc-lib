from __future__ import annotations

import numpy as np

from lcc_lib import LCCConfig, QuantizationConfig, SecureAggregator, SimulationConfig


def test_secure_sum_and_mean_match_plaintext() -> None:
    aggregator = SecureAggregator(
        lcc_config=LCCConfig(n_helpers=5, privacy_threshold=2, reconstruction_threshold=3),
        quantization_config=QuantizationConfig(precision_bits=16),
        simulation_config=SimulationConfig(random_seed=13, active_helpers=4),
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

    plaintext_sum = client_vectors.sum(axis=0)
    plaintext_mean = client_vectors.mean(axis=0)

    secure_sum = aggregator.aggregate_sum(client_vectors)
    secure_mean = aggregator.aggregate_mean(client_vectors)

    np.testing.assert_allclose(secure_sum, plaintext_sum, atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(secure_mean, plaintext_mean, atol=1e-8, rtol=0.0)


def test_secure_weighted_mean_matches_plaintext() -> None:
    aggregator = SecureAggregator(
        lcc_config=LCCConfig(n_helpers=6, privacy_threshold=2, reconstruction_threshold=3),
        quantization_config=QuantizationConfig(precision_bits=16),
        simulation_config=SimulationConfig(random_seed=19, active_helpers=5),
    )

    client_vectors = np.array(
        [
            [0.5, 1.0],
            [2.0, -1.0],
            [1.5, 0.5],
        ],
        dtype=np.float64,
    )
    weights = np.array([1.0, 3.0, 2.0], dtype=np.float64)

    plaintext = np.average(client_vectors, axis=0, weights=weights)
    secure = aggregator.aggregate_weighted_mean(client_vectors, weights)

    np.testing.assert_allclose(secure, plaintext, atol=1e-8, rtol=0.0)
