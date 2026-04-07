from __future__ import annotations

from dataclasses import dataclass


DEFAULT_PRIME = 2_147_483_647


@dataclass(frozen=True)
class LCCConfig:
    """Configuration for helper topology and Lagrange-coded reconstruction."""

    n_helpers: int = 5
    privacy_threshold: int = 2
    reconstruction_threshold: int | None = None
    secret_point: int = 0
    helper_point_start: int = 11

    @property
    def minimum_reconstruction_threshold(self) -> int:
        return self.privacy_threshold + 1

    @property
    def resolved_reconstruction_threshold(self) -> int:
        return self.reconstruction_threshold or self.minimum_reconstruction_threshold

    @property
    def mask_points(self) -> tuple[int, ...]:
        return tuple(range(1, self.privacy_threshold + 1))

    @property
    def source_points(self) -> tuple[int, ...]:
        return (self.secret_point, *self.mask_points)

    @property
    def helper_points(self) -> tuple[int, ...]:
        return tuple(
            range(self.helper_point_start, self.helper_point_start + self.n_helpers)
        )


@dataclass(frozen=True)
class QuantizationConfig:
    """Configuration for float <-> finite field conversion."""

    prime: int = DEFAULT_PRIME
    precision_bits: int = 16

    @property
    def scale(self) -> int:
        return 1 << self.precision_bits


@dataclass(frozen=True)
class ClusteringConfig:
    """Configuration for the plaintext and secure clustering loops."""

    n_clusters: int
    max_iterations: int = 20
    tolerance: float = 1e-6


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for local helper-response simulation."""

    random_seed: int = 0
    active_helpers: int | None = None
    shuffle_helpers: bool = True
