from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lcc_lib.coding.lagrange import lagrange_evaluation_matrix


@dataclass(frozen=True)
class EncodedShares:
    """Encoded helper shares for a single client payload."""

    evaluation_points: tuple[int, ...]
    shares: np.ndarray


class LCCEncoder:
    """Encode source-point values into helper-point evaluations."""

    def __init__(
        self,
        prime: int,
        source_points: tuple[int, ...],
        evaluation_points: tuple[int, ...],
    ) -> None:
        self.prime = prime
        self.source_points = source_points
        self.evaluation_points = evaluation_points
        self.encoding_matrix = lagrange_evaluation_matrix(
            source_points=self.source_points,
            target_points=self.evaluation_points,
            prime=self.prime,
        )

    def encode(self, source_values: np.ndarray) -> EncodedShares:
        """Encode values specified at `source_points` to helper shares."""

        if source_values.shape[0] != len(self.source_points):
            raise ValueError(
                "Source values must provide one payload per source point. "
                f"Expected {len(self.source_points)}, got {source_values.shape[0]}."
            )
        shares = np.tensordot(self.encoding_matrix, source_values, axes=(1, 0))
        shares = np.mod(shares, self.prime).astype(np.int64, copy=False)
        return EncodedShares(
            evaluation_points=self.evaluation_points,
            shares=shares,
        )
