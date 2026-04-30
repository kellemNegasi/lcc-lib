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


def matmul_mod(matrix: np.ndarray, values: np.ndarray, prime: int) -> np.ndarray:
    """Compute ``matrix @ values`` in ``GF(prime)`` without overflowing ``int64``.

    NumPy integer matmul/tensordot accumulates products before reduction, which can
    corrupt results when field elements and interpolation coefficients are both large.
    This helper keeps all accumulation reduced modulo ``prime``.
    """

    lhs = np.asarray(matrix, dtype=np.int64)
    rhs = np.asarray(values, dtype=np.int64)
    if lhs.ndim != 2:
        raise ValueError("matrix must be two-dimensional.")
    if rhs.ndim < 1:
        raise ValueError("values must have at least one dimension.")
    if lhs.shape[1] != rhs.shape[0]:
        raise ValueError(
            "matrix column count must match the leading dimension of values. "
            f"Got {lhs.shape[1]} and {rhs.shape[0]}."
        )

    trailing_shape = rhs.shape[1:]
    result = np.zeros((lhs.shape[0], *trailing_shape), dtype=np.int64)
    prime_int = int(prime)

    for row_index, row in enumerate(lhs):
        accumulator = np.zeros(trailing_shape, dtype=object)
        for col_index, coefficient in enumerate(row):
            coefficient_int = int(coefficient) % prime_int
            if coefficient_int == 0:
                continue
            term = (np.asarray(rhs[col_index], dtype=object) * coefficient_int) % prime_int
            accumulator = (accumulator + term) % prime_int
        result[row_index] = np.asarray(accumulator, dtype=np.int64)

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
