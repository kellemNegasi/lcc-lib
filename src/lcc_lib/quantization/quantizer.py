from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuantizationConfig:
    """Configuration for deterministic float <-> finite-field conversion.

    The modulus is assumed to be a large odd prime. Values are rounded to the
    nearest multiple of ``1 / scale`` before mapping into the field.
    """

    field_modulus: int = 2_147_483_647
    scale: int = 1 << 16

    def __post_init__(self) -> None:
        if self.field_modulus <= 2:
            raise ValueError("field_modulus must be greater than 2.")
        if self.scale <= 0:
            raise ValueError("scale must be strictly positive.")

    @property
    def signed_bound(self) -> int:
        """Largest signed integer representable without wrap-around."""

        return (self.field_modulus - 1) // 2


class Quantizer:
    """Round-trip vectors between floating-point and field representations."""

    def __init__(self, config: QuantizationConfig) -> None:
        self.config = config

    def quantize(self, vector: np.ndarray) -> np.ndarray:
        """Quantize one vector into ``GF(q)`` coordinates.

        The caller is responsible for ensuring that the eventual aggregate stays
        within ``[-signed_bound, signed_bound]`` after scaling.
        """

        values = np.asarray(vector, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("Cannot quantize non-finite values.")

        scaled = np.rint(values * self.config.scale)
        if np.any(np.abs(scaled) > self.config.signed_bound):
            raise ValueError(
                "Quantized value exceeds the signed field range. "
                "Use a larger modulus or a smaller scale."
            )

        integers = scaled.astype(np.int64, copy=False)
        return np.mod(integers, self.config.field_modulus).astype(np.int64, copy=False)

    def dequantize(self, field_vector: np.ndarray) -> np.ndarray:
        """Map field coordinates back to signed floating-point values."""

        values = np.asarray(field_vector, dtype=np.int64)
        signed = values.copy()
        signed[signed > self.config.signed_bound] -= self.config.field_modulus
        return signed.astype(np.float64, copy=False) / self.config.scale
