from __future__ import annotations

import numpy as np


def assign_to_nearest_centroid(features: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Assign each row in `features` to the nearest centroid."""

    distances = np.linalg.norm(
        features[:, np.newaxis, :] - centroids[np.newaxis, :, :],
        axis=2,
    )
    return np.argmin(distances, axis=1)


def centroid_shift(previous: np.ndarray, updated: np.ndarray) -> float:
    """Return the Frobenius norm between two centroid matrices."""

    return float(np.linalg.norm(updated - previous))
