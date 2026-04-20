from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from lcc_lib.aggregation.flattening import (
    FlattenedTensorLayout,
    flatten_tensor_list,
    restore_tensor_list,
)
from lcc_lib.coding.field_ops import FieldConfig
from lcc_lib.coding.share_codec import ShareEncodingConfig, ShareEncoder, ShareReconstructor
from lcc_lib.quantization.quantizer import QuantizationConfig, Quantizer
from lcc_lib.runtime.in_memory_helpers import InMemoryHelperRuntime


@dataclass(frozen=True)
class SecureAggregationConfig:
    """Configuration bundle for the protocol-first secure aggregation flow."""

    field_config: FieldConfig = field(default_factory=FieldConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    encoding: ShareEncodingConfig = field(default_factory=ShareEncodingConfig)
    compute_mean: bool = False


@dataclass(frozen=True)
class SecureAggregationResult:
    """Output of one secure aggregation round."""

    round_id: int
    aggregated_flat_vector: np.ndarray
    aggregated_tensors: list[np.ndarray]
    num_contributors: int
    helper_ids: tuple[int, ...]
    helper_evaluation_points: tuple[int, ...]
    max_abs_error: float


class SecureAggregator:
    """Protocol-first secure aggregation over in-memory simulated helpers."""

    def __init__(self, config: SecureAggregationConfig) -> None:
        self.config = config
        self.quantizer = Quantizer(config.quantization)
        self.encoder = ShareEncoder(config.field_config, config.encoding)
        self.reconstructor = ShareReconstructor(config.field_config, config.encoding)
        self.runtime = InMemoryHelperRuntime(
            field_config=config.field_config,
            helper_evaluation_points=config.encoding.helper_evaluation_points,
        )

    def aggregate(
        self,
        client_vectors: Sequence[np.ndarray | Sequence[np.ndarray]],
        round_id: int,
        client_ids: list[str] | None = None,
    ) -> SecureAggregationResult:
        """Aggregate one round of client payloads through simulated helpers."""

        if not client_vectors:
            raise ValueError("client_vectors must contain at least one client payload.")

        resolved_client_ids = client_ids or [f"client-{index}" for index in range(len(client_vectors))]
        if len(resolved_client_ids) != len(client_vectors):
            raise ValueError("client_ids must match the number of client payloads.")

        flattened_vectors, layout = self._flatten_client_payloads(client_vectors)
        self._ensure_safe_quantized_aggregate(flattened_vectors)
        plaintext = np.sum(flattened_vectors, axis=0)

        self.runtime.start_round(round_id)
        try:
            for client_id, vector in zip(resolved_client_ids, flattened_vectors, strict=True):
                shares = self.encoder.encode(self.quantizer.quantize(vector))
                for share in shares:
                    self.runtime.upload_share(
                        round_id=round_id,
                        client_id=client_id,
                        helper_id=share.helper_id,
                        share=share.payload,
                    )
            helper_payloads = self.runtime.finalize_round(round_id)
            reconstructed = self.reconstructor.reconstruct(helper_payloads)
        finally:
            self.runtime.reset_round(round_id)

        dequantized = self.quantizer.dequantize(reconstructed)
        if self.config.compute_mean:
            plaintext = plaintext / len(flattened_vectors)
            dequantized = dequantized / len(flattened_vectors)

        restored = restore_tensor_list(dequantized, layout)
        return SecureAggregationResult(
            round_id=round_id,
            aggregated_flat_vector=dequantized,
            aggregated_tensors=restored,
            num_contributors=len(flattened_vectors),
            helper_ids=tuple(payload.helper_id for payload in helper_payloads),
            helper_evaluation_points=tuple(
                payload.evaluation_point for payload in helper_payloads
            ),
            max_abs_error=float(np.max(np.abs(dequantized - plaintext))),
        )

    def _flatten_client_payloads(
        self,
        client_vectors: Sequence[np.ndarray | Sequence[np.ndarray]],
    ) -> tuple[list[np.ndarray], FlattenedTensorLayout]:
        layout: FlattenedTensorLayout | None = None
        flattened_vectors: list[np.ndarray] = []

        for payload in client_vectors:
            tensors = self._normalize_payload(payload)
            flat_vector, payload_layout = flatten_tensor_list(tensors)
            if layout is None:
                layout = payload_layout
            elif payload_layout != layout:
                raise ValueError("All client payloads must share the same tensor layout.")
            flattened_vectors.append(flat_vector)

        if layout is None:
            raise ValueError("client_vectors must contain at least one payload.")
        return flattened_vectors, layout

    def _normalize_payload(self, payload: np.ndarray | Sequence[np.ndarray]) -> list[np.ndarray]:
        if isinstance(payload, np.ndarray):
            return [np.asarray(payload, dtype=np.float64)]
        tensors = [np.asarray(tensor, dtype=np.float64) for tensor in payload]
        if not tensors:
            raise ValueError("Each client payload must contain at least one tensor.")
        return tensors

    def _ensure_safe_quantized_aggregate(self, flattened_vectors: Sequence[np.ndarray]) -> None:
        stacked = np.stack(flattened_vectors, axis=0)
        max_component_sum = float(np.max(np.sum(np.abs(stacked), axis=0)))
        signed_bound = self.config.quantization.signed_bound
        if max_component_sum * self.config.quantization.scale > signed_bound:
            raise ValueError(
                "Quantized aggregate may overflow the finite field. "
                "Use a larger modulus or a smaller scale."
            )
