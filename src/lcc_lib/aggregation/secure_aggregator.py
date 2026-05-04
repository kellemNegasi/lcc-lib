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


@dataclass(frozen=True)
class EncodedClientUpdate:
    """Client payload after local flattening, weighting, quantization, and sharing."""

    client_id: str
    layout: FlattenedTensorLayout
    helper_shares: tuple[EncodedShare, ...]


class ClientPayloadEncoder:
    """Client-local encoder that produces one helper share per configured helper."""

    def __init__(self, config: SecureAggregationConfig) -> None:
        self.config = config
        self.quantizer = Quantizer(config.quantization)

    def encode(
        self,
        payload: np.ndarray | Sequence[np.ndarray],
        *,
        client_id: str,
        round_id: int = 0,
        weight: int | float = 1.0,
    ) -> EncodedClientUpdate:
        tensors = _normalize_payload(payload)
        flat_vector, layout = flatten_tensor_list(tensors)
        weighted_vector = flat_vector * float(weight)
        # The current in-process simulation derives a per-client seed from a
        # simple character-code sum. That keeps the prototype deterministic, but
        # different client ids can collide (for example, permutations of the
        # same characters), which would make those clients reuse identical masks
        # in the same round and therefore produce correlated coded weights.
        # TODO: Replace this with a collision-resistant, round-scoped seed
        # derivation and signed client identity binding once the helper/client
        # transport is formalized.
        stable_hash = sum(ord(character) for character in str(client_id))
        encoding_config = ShareEncodingConfig(
            num_helpers=self.config.encoding.num_helpers,
            privacy_threshold=self.config.encoding.privacy_threshold,
            reconstruction_threshold=self.config.encoding.reconstruction_threshold,
            secret_point=self.config.encoding.secret_point,
            helper_point_start=self.config.encoding.helper_point_start,
            seed=int(self.config.encoding.seed + stable_hash + (int(round_id) * 10_000)),
        )
        encoder = ShareEncoder(self.config.field_config, encoding_config)
        shares = tuple(encoder.encode(self.quantizer.quantize(weighted_vector)))
        return EncodedClientUpdate(
            client_id=str(client_id),
            layout=layout,
            helper_shares=shares,
        )


class EncodedShareAggregator:
    """Server-side aggregator for pre-encoded client helper shares."""

    def __init__(self, config: SecureAggregationConfig) -> None:
        self.config = config
        self.quantizer = Quantizer(config.quantization)
        self.reconstructor = ShareReconstructor(config.field_config, config.encoding)
        self.runtime = InMemoryHelperRuntime(
            field_config=config.field_config,
            helper_evaluation_points=config.encoding.helper_evaluation_points,
        )

    def aggregate_encoded(
        self,
        client_updates: Sequence[EncodedClientUpdate],
        *,
        round_id: int,
    ) -> SecureAggregationResult:
        if not client_updates:
            raise ValueError("client_updates must contain at least one encoded payload.")

        layout = client_updates[0].layout
        for update in client_updates[1:]:
            if update.layout != layout:
                raise ValueError("All encoded client payloads must share the same tensor layout.")

        self.runtime.start_round(round_id)
        try:
            for update in client_updates:
                for share in update.helper_shares:
                    self.runtime.upload_share(
                        round_id=round_id,
                        client_id=update.client_id,
                        helper_id=share.helper_id,
                        share=share.payload,
                    )
            helper_payloads = self.runtime.finalize_round(round_id)
            reconstructed = self.reconstructor.reconstruct(helper_payloads)
        finally:
            self.runtime.reset_round(round_id)

        dequantized = self.quantizer.dequantize(reconstructed)
        restored = restore_tensor_list(dequantized, layout)
        return SecureAggregationResult(
            round_id=round_id,
            aggregated_flat_vector=dequantized,
            aggregated_tensors=restored,
            num_contributors=len(client_updates),
            helper_ids=tuple(payload.helper_id for payload in helper_payloads),
            helper_evaluation_points=tuple(
                payload.evaluation_point for payload in helper_payloads
            ),
            max_abs_error=float("nan"),
        )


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

        flattened_vectors, layout = _flatten_client_payloads(client_vectors)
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

    def _ensure_safe_quantized_aggregate(self, flattened_vectors: Sequence[np.ndarray]) -> None:
        stacked = np.stack(flattened_vectors, axis=0)
        max_component_sum = float(np.max(np.sum(np.abs(stacked), axis=0)))
        signed_bound = self.config.quantization.signed_bound
        if max_component_sum * self.config.quantization.scale > signed_bound:
            raise ValueError(
                "Quantized aggregate may overflow the finite field. "
                "Use a larger modulus or a smaller scale."
            )


def _flatten_client_payloads(
    client_vectors: Sequence[np.ndarray | Sequence[np.ndarray]],
) -> tuple[list[np.ndarray], FlattenedTensorLayout]:
    layout: FlattenedTensorLayout | None = None
    flattened_vectors: list[np.ndarray] = []

    for payload in client_vectors:
        tensors = _normalize_payload(payload)
        flat_vector, payload_layout = flatten_tensor_list(tensors)
        if layout is None:
            layout = payload_layout
        elif payload_layout != layout:
            raise ValueError("All client payloads must share the same tensor layout.")
        flattened_vectors.append(flat_vector)

    if layout is None:
        raise ValueError("client_vectors must contain at least one payload.")
    return flattened_vectors, layout


def _normalize_payload(payload: np.ndarray | Sequence[np.ndarray]) -> list[np.ndarray]:
    if isinstance(payload, np.ndarray):
        return [np.asarray(payload, dtype=np.float64)]
    tensors = [np.asarray(tensor, dtype=np.float64) for tensor in payload]
    if not tensors:
        raise ValueError("Each client payload must contain at least one tensor.")
    return tensors
