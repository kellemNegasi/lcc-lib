from __future__ import annotations

import numpy as np

from lcc_lib.coding.field import divide_mod, product_mod


def lagrange_evaluation_matrix(
    source_points: np.ndarray | list[int] | tuple[int, ...],
    target_points: np.ndarray | list[int] | tuple[int, ...],
    prime: int,
) -> np.ndarray:
    """Build the linear map that evaluates a polynomial at target points.

    The caller supplies known polynomial values at `source_points`. The returned
    matrix `M` satisfies `target_values = M @ source_values` in GF(prime) for any
    polynomial with degree < len(source_points).
    """

    source = np.asarray(source_points, dtype=np.int64)
    target = np.asarray(target_points, dtype=np.int64)
    if source.ndim != 1 or target.ndim != 1:
        raise ValueError("Source and target points must be one-dimensional.")
    if len(np.unique(source)) != len(source):
        raise ValueError("Source points must be distinct.")
    if len(source) == 0:
        raise ValueError("At least one source point is required.")

    matrix = np.zeros((len(target), len(source)), dtype=np.int64)

    for row_index, target_point in enumerate(target):
        for column_index, source_point in enumerate(source):
            numerator_terms = [
                int(target_point) - int(other_point)
                for other_index, other_point in enumerate(source)
                if other_index != column_index
            ]
            denominator_terms = [
                int(source_point) - int(other_point)
                for other_index, other_point in enumerate(source)
                if other_index != column_index
            ]
            numerator = product_mod(numerator_terms, prime)
            denominator = product_mod(denominator_terms, prime)
            matrix[row_index, column_index] = divide_mod(numerator, denominator, prime)

    return matrix
