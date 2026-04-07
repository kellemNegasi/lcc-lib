from __future__ import annotations

import numpy as np

from lcc_lib.config import QuantizationConfig
from lcc_lib.coding.field import from_field_signed, to_field


class FieldQuantizer:
    """Quantize floating-point arrays into a finite field and back."""

    def __init__(self, config: QuantizationConfig) -> None:
        self.config = config

    @property
    def prime(self) -> int:
        return self.config.prime

    @property
    def scale(self) -> int:
        return self.config.scale

    def quantize(self, values: np.ndarray) -> np.ndarray:
        scaled = np.rint(np.asarray(values, dtype=np.float64) * self.scale).astype(np.int64)
        return to_field(scaled, self.prime)

    def dequantize(self, values: np.ndarray) -> np.ndarray:
        signed = from_field_signed(np.asarray(values, dtype=np.int64), self.prime)
        return signed.astype(np.float64) / self.scale
