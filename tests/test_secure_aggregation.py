from __future__ import annotations

import numpy as np
import pytest

from lcc_lib.aggregation.flattening import flatten_tensor_list, restore_tensor_list
from lcc_lib.aggregation.secure_aggregator import (
    SecureAggregationConfig,
    SecureAggregationResult,
    SecureAggregator,
)
from lcc_lib.coding.field_ops import FieldConfig
from lcc_lib.coding.share_codec import ShareEncodingConfig
from lcc_lib.quantization.quantizer import QuantizationConfig
from lcc_lib.runtime.in_memory_helpers import InMemoryHelperRuntime


def _build_aggregator(*, compute_mean: bool = False) -> SecureAggregator:
    return SecureAggregator(
        SecureAggregationConfig(
            field_config=FieldConfig(modulus=2_147_483_647),
            quantization=QuantizationConfig(
                field_modulus=2_147_483_647,
                scale=100_000,
            ),
            encoding=ShareEncodingConfig(
                num_helpers=5,
                privacy_threshold=2,
                reconstruction_threshold=3,
                seed=11,
            ),
            compute_mean=compute_mean,
        )
    )


def test_secure_aggregation_matches_plain_sum_and_restores_shapes() -> None:
    aggregator = _build_aggregator(compute_mean=False)
    client_payloads = [
        [np.array([0.25, -1.5]), np.array([[1.0, 2.0]])],
        [np.array([1.25, 0.5]), np.array([[0.5, -0.5]])],
        [np.array([-0.75, 1.0]), np.array([[0.25, 1.5]])],
    ]

    result = aggregator.aggregate(client_payloads, round_id=3, client_ids=["a", "b", "c"])

    expected_flat, layout = flatten_tensor_list(
        [
            sum(payload[0] for payload in client_payloads),
            sum(payload[1] for payload in client_payloads),
        ]
    )
    np.testing.assert_allclose(result.aggregated_flat_vector, expected_flat, atol=1e-5, rtol=0.0)
    restored = restore_tensor_list(result.aggregated_flat_vector, layout)
    np.testing.assert_allclose(result.aggregated_tensors[0], restored[0], atol=1e-5, rtol=0.0)
    np.testing.assert_allclose(result.aggregated_tensors[1], restored[1], atol=1e-5, rtol=0.0)
    assert result.num_contributors == 3
    assert result.helper_ids == (0, 1, 2, 3, 4)


def test_secure_aggregation_can_compute_mean_deterministically() -> None:
    aggregator_a = _build_aggregator(compute_mean=True)
    aggregator_b = _build_aggregator(compute_mean=True)
    client_vectors = [
        np.array([0.5, 1.0, -0.5], dtype=np.float64),
        np.array([1.5, -2.0, 0.5], dtype=np.float64),
        np.array([-1.0, 0.0, 1.0], dtype=np.float64),
    ]

    result_a = aggregator_a.aggregate(client_vectors, round_id=1)
    result_b = aggregator_b.aggregate(client_vectors, round_id=1)

    np.testing.assert_allclose(
        result_a.aggregated_flat_vector,
        np.mean(np.stack(client_vectors, axis=0), axis=0),
        atol=1e-5,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        result_a.aggregated_flat_vector,
        result_b.aggregated_flat_vector,
        atol=0.0,
        rtol=0.0,
    )
    assert result_a.max_abs_error == pytest.approx(result_b.max_abs_error)


def test_in_memory_helper_runtime_rejects_invalid_share_shape() -> None:
    runtime = InMemoryHelperRuntime(
        field_config=FieldConfig(modulus=2_147_483_647),
        helper_evaluation_points=(11, 12, 13),
    )
    runtime.start_round(7)
    runtime.upload_share(7, "client-1", 0, np.array([1, 2, 3], dtype=np.int64))

    with pytest.raises(ValueError, match="expected share length 3"):
        runtime.upload_share(7, "client-2", 1, np.array([1, 2], dtype=np.int64))


def test_helper_runtime_round_isolation() -> None:
    aggregator = _build_aggregator(compute_mean=False)

    result_one = aggregator.aggregate(
        [np.array([1.0, 2.0]), np.array([0.5, -0.5])],
        round_id=11,
    )
    result_two = aggregator.aggregate(
        [np.array([3.0, -1.0]), np.array([1.0, 4.0])],
        round_id=12,
    )

    np.testing.assert_allclose(
        result_one.aggregated_flat_vector,
        np.array([1.5, 1.5]),
        atol=1e-5,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        result_two.aggregated_flat_vector,
        np.array([4.0, 3.0]),
        atol=1e-5,
        rtol=0.0,
    )


def test_flatten_and_restore_round_trip() -> None:
    tensors = [
        np.arange(6, dtype=np.float64).reshape(2, 3),
        np.array([1.5, -2.5], dtype=np.float64),
    ]

    flat_vector, layout = flatten_tensor_list(tensors)
    restored = restore_tensor_list(flat_vector, layout)

    np.testing.assert_allclose(restored[0], tensors[0], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(restored[1], tensors[1], atol=0.0, rtol=0.0)
