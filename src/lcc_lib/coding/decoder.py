from __future__ import annotations

import numpy as np

from lcc_lib.coding.field import matmul_mod
from lcc_lib.coding.lagrange import lagrange_evaluation_matrix


class LCCDecoder:
    """Decode helper evaluations back to selected target points."""

    def __init__(self, prime: int) -> None:
        self.prime = prime

    def decode(
        self,
        shares: np.ndarray,
        evaluation_points: tuple[int, ...] | list[int] | np.ndarray,
        target_points: tuple[int, ...] | list[int] | np.ndarray,
    ) -> np.ndarray:
        evaluation = tuple(int(point) for point in evaluation_points)
        targets = tuple(int(point) for point in target_points)
        if shares.shape[0] != len(evaluation):
            raise ValueError(
                "Shares must provide one payload per evaluation point. "
                f"Expected {len(evaluation)}, got {shares.shape[0]}."
            )

        decoding_matrix = lagrange_evaluation_matrix(
            source_points=evaluation,
            target_points=targets,
            prime=self.prime,
        )
        return matmul_mod(decoding_matrix, shares, self.prime)
