from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HelperNode:
    """Description of a helper participating in a secure round."""

    helper_id: int
    evaluation_point: int


@dataclass(frozen=True)
class HelperResponse:
    """Helper output returned to the decoder."""

    helper_id: int
    evaluation_point: int
    payload: np.ndarray
