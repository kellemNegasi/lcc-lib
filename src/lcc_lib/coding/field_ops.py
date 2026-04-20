from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FieldConfig:
    """Finite-field parameters shared by coding and runtime modules.

    The modulus is assumed to be prime; this module does not perform an
    expensive primality check on construction.
    """

    modulus: int = 2_147_483_647

    def __post_init__(self) -> None:
        if self.modulus <= 2:
            raise ValueError("modulus must be greater than 2.")


def add_mod(left: np.ndarray, right: np.ndarray, field_config: FieldConfig) -> np.ndarray:
    """Return ``left + right`` in ``GF(q)``."""

    return np.mod(
        np.asarray(left, dtype=np.int64) + np.asarray(right, dtype=np.int64),
        field_config.modulus,
    ).astype(np.int64, copy=False)


def sub_mod(left: np.ndarray, right: np.ndarray, field_config: FieldConfig) -> np.ndarray:
    """Return ``left - right`` in ``GF(q)``."""

    return np.mod(
        np.asarray(left, dtype=np.int64) - np.asarray(right, dtype=np.int64),
        field_config.modulus,
    ).astype(np.int64, copy=False)


def mul_mod(left: np.ndarray, right: np.ndarray, field_config: FieldConfig) -> np.ndarray:
    """Return elementwise ``left * right`` in ``GF(q)``."""

    return np.mod(
        np.asarray(left, dtype=np.int64) * np.asarray(right, dtype=np.int64),
        field_config.modulus,
    ).astype(np.int64, copy=False)


def to_field(values: np.ndarray, field_config: FieldConfig) -> np.ndarray:
    """Map signed integers into their finite-field representation."""

    return np.mod(np.asarray(values, dtype=np.int64), field_config.modulus).astype(
        np.int64, copy=False
    )


def from_field_signed(values: np.ndarray, field_config: FieldConfig) -> np.ndarray:
    """Map field values back to signed integers centered around zero."""

    midpoint = (field_config.modulus - 1) // 2
    signed = np.asarray(values, dtype=np.int64).copy()
    signed[signed > midpoint] -= field_config.modulus
    return signed
