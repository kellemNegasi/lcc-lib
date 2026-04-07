from __future__ import annotations

import numpy as np


def modular_inverse(value: int, prime: int) -> int:
    """Return the multiplicative inverse of `value` in GF(prime)."""

    value = int(value) % prime
    if value == 0:
        raise ZeroDivisionError("Zero does not have a modular inverse.")
    return pow(value, -1, prime)


def divide_mod(numerator: int, denominator: int, prime: int) -> int:
    """Compute numerator / denominator in GF(prime)."""

    return (int(numerator) % prime) * modular_inverse(denominator, prime) % prime


def product_mod(values: list[int] | tuple[int, ...], prime: int) -> int:
    """Compute the finite-field product of a sequence of integers."""

    result = 1
    for value in values:
        result = (result * (int(value) % prime)) % prime
    return result


def to_field(array: np.ndarray, prime: int) -> np.ndarray:
    """Map integer arrays into the finite field."""

    return np.mod(array.astype(np.int64, copy=False), prime).astype(np.int64, copy=False)


def from_field_signed(array: np.ndarray, prime: int) -> np.ndarray:
    """Map finite-field values back to signed integers."""

    midpoint = (prime - 1) // 2
    signed = np.asarray(array, dtype=np.int64).copy()
    mask = signed > midpoint
    signed[mask] -= prime
    return signed
