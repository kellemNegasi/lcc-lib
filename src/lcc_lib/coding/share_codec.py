from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from lcc_lib.coding.decoder import LCCDecoder
from lcc_lib.coding.encoder import LCCEncoder
from lcc_lib.coding.field_ops import FieldConfig


@dataclass(frozen=True)
class ShareEncodingConfig:
    """Configuration for helper-share generation and reconstruction."""

    num_helpers: int = 5
    privacy_threshold: int = 2
    reconstruction_threshold: int | None = None
    secret_point: int = 0
    helper_point_start: int = 11
    seed: int = 0

    def __post_init__(self) -> None:
        if self.num_helpers <= 0:
            raise ValueError("num_helpers must be positive.")
        if self.privacy_threshold < 0:
            raise ValueError("privacy_threshold must be non-negative.")
        if self.resolved_reconstruction_threshold < self.privacy_threshold + 1:
            raise ValueError(
                "reconstruction_threshold must be at least privacy_threshold + 1."
            )
        if self.resolved_reconstruction_threshold > self.num_helpers:
            raise ValueError("reconstruction_threshold cannot exceed num_helpers.")

    @property
    def resolved_reconstruction_threshold(self) -> int:
        return self.reconstruction_threshold or (self.privacy_threshold + 1)

    @property
    def source_points(self) -> tuple[int, ...]:
        return (self.secret_point, *range(1, self.privacy_threshold + 1))

    @property
    def helper_evaluation_points(self) -> tuple[int, ...]:
        return tuple(
            range(self.helper_point_start, self.helper_point_start + self.num_helpers)
        )


@dataclass(frozen=True)
class EncodedShare:
    """One helper share produced from a quantized client vector."""

    helper_id: int
    evaluation_point: int
    payload: np.ndarray


class ShareEncoder:
    """Encode a 1D quantized vector into one share per helper."""

    def __init__(self, field_config: FieldConfig, config: ShareEncodingConfig) -> None:
        self.field_config = field_config
        self.config = config
        self._encoder = LCCEncoder(
            prime=field_config.modulus,
            source_points=config.source_points,
            evaluation_points=config.helper_evaluation_points,
        )
        self._rng = np.random.default_rng(config.seed)

    def encode(self, quantized_vector: np.ndarray) -> list[EncodedShare]:
        """Encode one quantized client vector into helper-specific shares."""

        vector = np.asarray(quantized_vector, dtype=np.int64)
        if vector.ndim != 1:
            raise ValueError("quantized_vector must be one-dimensional.")

        masks = self._rng.integers(
            low=0,
            high=self.field_config.modulus,
            size=(self.config.privacy_threshold, vector.shape[0]),
            dtype=np.int64,
        )
        source_values = np.concatenate((vector[np.newaxis, :], masks), axis=0)
        encoded = self._encoder.encode(source_values).shares
        return [
            EncodedShare(
                helper_id=helper_id,
                evaluation_point=evaluation_point,
                payload=encoded[helper_id],
            )
            for helper_id, evaluation_point in enumerate(
                self.config.helper_evaluation_points
            )
        ]


class ShareReconstructor:
    """Reconstruct an aggregated vector from helper aggregate payloads."""

    def __init__(self, field_config: FieldConfig, config: ShareEncodingConfig) -> None:
        self.field_config = field_config
        self.config = config
        self._decoder = LCCDecoder(prime=field_config.modulus)

    def reconstruct(self, helper_payloads: Sequence[object]) -> np.ndarray:
        """Recover the aggregate secret from helper aggregate responses."""

        if len(helper_payloads) < self.config.resolved_reconstruction_threshold:
            raise ValueError(
                "Not enough helper payloads for reconstruction. "
                f"Need at least {self.config.resolved_reconstruction_threshold}, "
                f"got {len(helper_payloads)}."
            )

        evaluation_points = tuple(
            int(getattr(payload, "evaluation_point")) for payload in helper_payloads
        )
        shares = np.stack(
            [np.asarray(getattr(payload, "payload"), dtype=np.int64) for payload in helper_payloads],
            axis=0,
        )
        decoded = self._decoder.decode(
            shares=shares,
            evaluation_points=evaluation_points,
            target_points=(self.config.secret_point,),
        )
        return decoded[0]
