from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from lcc_lib.coding.decoder import LCCDecoder
from lcc_lib.coding.encoder import LCCEncoder
from lcc_lib.coding.quantization import FieldQuantizer
from lcc_lib.config import LCCConfig, QuantizationConfig, SimulationConfig
from lcc_lib.runtime.simulator import LocalSimulationRuntime
from lcc_lib.utils.validation import ensure_safe_quantized_sum, stack_client_payloads, validate_lcc_config


@dataclass(frozen=True)
class SecureAggregationTrace:
    """Debug metadata from the last secure aggregation round."""

    helper_ids: tuple[int, ...]
    evaluation_points: tuple[int, ...]
    helper_payloads: np.ndarray
    decoded_field_value: np.ndarray


class SecureAggregator:
    """Secure aggregation over helper-node shares using Lagrange-coded decoding.

    The protocol is linear: clients encode local payloads into helper shares,
    helpers sum those shares, and the aggregate is reconstructed by interpolating
    the aggregated polynomial at the secret point.
    """

    def __init__(
        self,
        lcc_config: LCCConfig,
        quantization_config: QuantizationConfig,
        simulation_config: SimulationConfig | None = None,
    ) -> None:
        validate_lcc_config(lcc_config)
        self.lcc_config = lcc_config
        self.quantization_config = quantization_config
        self.quantizer = FieldQuantizer(quantization_config)
        self.encoder = LCCEncoder(
            prime=self.quantization_config.prime,
            source_points=self.lcc_config.source_points,
            evaluation_points=self.lcc_config.helper_points,
        )
        self.decoder = LCCDecoder(prime=self.quantization_config.prime)
        self.runtime = LocalSimulationRuntime(
            lcc_config=lcc_config,
            simulation_config=simulation_config or SimulationConfig(),
        )
        self._mask_rng = np.random.default_rng(
            (simulation_config or SimulationConfig()).random_seed
        )
        self.last_trace: SecureAggregationTrace | None = None

    def aggregate_sum(self, client_vectors: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        """Securely sum client payloads and return the decoded result."""

        client_arrays = stack_client_payloads(client_vectors, dtype=np.float64)
        ensure_safe_quantized_sum(
            client_arrays,
            scale=self.quantization_config.scale,
            prime=self.quantization_config.prime,
        )
        field_payloads = self.quantizer.quantize(client_arrays)
        decoded_field_sum = self._aggregate_field_payloads(field_payloads)
        return self.quantizer.dequantize(decoded_field_sum)

    def aggregate_mean(self, client_vectors: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        """Securely compute the arithmetic mean of client payloads."""

        client_arrays = stack_client_payloads(client_vectors, dtype=np.float64)
        secure_sum = self.aggregate_sum(client_arrays)
        return secure_sum / client_arrays.shape[0]

    def aggregate_weighted_mean(
        self,
        client_vectors: Sequence[np.ndarray] | np.ndarray,
        weights: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Securely compute a weighted mean using linear weighted sums."""

        client_arrays = stack_client_payloads(client_vectors, dtype=np.float64)
        weight_array = np.asarray(weights, dtype=np.float64)
        if weight_array.ndim != 1 or weight_array.shape[0] != client_arrays.shape[0]:
            raise ValueError("Weights must be one-dimensional and match the number of clients.")
        weighted_payloads = client_arrays * weight_array.reshape((-1,) + (1,) * (client_arrays.ndim - 1))
        weighted_sum = self.aggregate_sum(weighted_payloads)
        weight_total = float(weight_array.sum())
        if weight_total == 0.0:
            raise ValueError("The total weight must be non-zero.")
        return weighted_sum / weight_total

    def aggregate_integer_sum(
        self, client_payloads: Sequence[np.ndarray] | np.ndarray
    ) -> np.ndarray:
        """Securely sum integer payloads without float quantization."""

        client_arrays = stack_client_payloads(client_payloads, dtype=np.int64)
        ensure_safe_quantized_sum(client_arrays, scale=1, prime=self.quantization_config.prime)
        field_payloads = np.mod(client_arrays, self.quantization_config.prime).astype(np.int64)
        decoded = self._aggregate_field_payloads(field_payloads)
        midpoint = (self.quantization_config.prime - 1) // 2
        signed = decoded.copy()
        mask = signed > midpoint
        signed[mask] -= self.quantization_config.prime
        return signed.astype(np.int64, copy=False)

    def _aggregate_field_payloads(self, field_payloads: np.ndarray) -> np.ndarray:
        helper_accumulator = np.zeros(
            (self.lcc_config.n_helpers,) + field_payloads.shape[1:], dtype=np.int64
        )

        for client_payload in field_payloads:
            source_values = self._build_masked_source_values(client_payload)
            encoded = self.encoder.encode(source_values).shares
            helper_accumulator = np.mod(
                helper_accumulator + encoded, self.quantization_config.prime
            )

        responses = self.runtime.collect_helper_responses(helper_accumulator)
        response_payloads = np.stack([response.payload for response in responses], axis=0)
        response_points = tuple(response.evaluation_point for response in responses)
        decoded = self.decoder.decode(
            shares=response_payloads,
            evaluation_points=response_points,
            target_points=(self.lcc_config.secret_point,),
        )[0]

        self.last_trace = SecureAggregationTrace(
            helper_ids=tuple(response.helper_id for response in responses),
            evaluation_points=response_points,
            helper_payloads=response_payloads,
            decoded_field_value=decoded,
        )
        return decoded

    def _build_masked_source_values(self, secret_payload: np.ndarray) -> np.ndarray:
        masks = self._mask_rng.integers(
            low=0,
            high=self.quantization_config.prime,
            size=(self.lcc_config.privacy_threshold,) + secret_payload.shape,
            dtype=np.int64,
        )
        return np.concatenate((secret_payload[np.newaxis, ...], masks), axis=0)
