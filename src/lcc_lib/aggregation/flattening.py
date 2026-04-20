from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class TensorLayoutEntry:
    """Shape metadata for one tensor inside a flattened payload."""

    shape: tuple[int, ...]
    size: int


@dataclass(frozen=True)
class FlattenedTensorLayout:
    """Layout metadata required to restore a flat vector into tensors."""

    entries: tuple[TensorLayoutEntry, ...]

    @property
    def total_size(self) -> int:
        return int(sum(entry.size for entry in self.entries))


def flatten_tensor_list(tensors: Sequence[np.ndarray]) -> tuple[np.ndarray, FlattenedTensorLayout]:
    """Flatten a tensor list into a contiguous 1D vector plus restore metadata."""

    if not tensors:
        raise ValueError("At least one tensor is required to build a flattened payload.")

    arrays = [np.asarray(tensor, dtype=np.float64) for tensor in tensors]
    layout = FlattenedTensorLayout(
        entries=tuple(
            TensorLayoutEntry(shape=tuple(array.shape), size=int(array.size))
            for array in arrays
        )
    )
    flat_vector = np.concatenate([array.reshape(-1) for array in arrays], axis=0)
    return flat_vector.astype(np.float64, copy=False), layout


def restore_tensor_list(
    flat_vector: np.ndarray,
    layout: FlattenedTensorLayout,
) -> list[np.ndarray]:
    """Restore a flattened vector into tensors with the original shapes."""

    vector = np.asarray(flat_vector, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError("flat_vector must be one-dimensional.")
    if vector.shape[0] != layout.total_size:
        raise ValueError(
            f"Expected flat vector length {layout.total_size}, got {vector.shape[0]}."
        )

    restored: list[np.ndarray] = []
    offset = 0
    for entry in layout.entries:
        next_offset = offset + entry.size
        restored.append(vector[offset:next_offset].reshape(entry.shape).copy())
        offset = next_offset
    return restored
