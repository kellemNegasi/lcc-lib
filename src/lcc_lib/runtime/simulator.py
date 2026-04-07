from __future__ import annotations

import numpy as np

from lcc_lib.config import LCCConfig, SimulationConfig
from lcc_lib.runtime.entities import HelperNode, HelperResponse


class LocalSimulationRuntime:
    """Local helper-node simulator with optional missing responses."""

    def __init__(self, lcc_config: LCCConfig, simulation_config: SimulationConfig) -> None:
        self.lcc_config = lcc_config
        self.simulation_config = simulation_config
        self.rng = np.random.default_rng(simulation_config.random_seed)
        self.helpers = tuple(
            HelperNode(helper_id=index, evaluation_point=point)
            for index, point in enumerate(lcc_config.helper_points)
        )

    def collect_helper_responses(self, helper_payloads: np.ndarray) -> list[HelperResponse]:
        if helper_payloads.shape[0] != len(self.helpers):
            raise ValueError(
                "Helper payloads must align with configured helpers. "
                f"Expected {len(self.helpers)}, got {helper_payloads.shape[0]}."
            )

        active_count = (
            self.simulation_config.active_helpers
            if self.simulation_config.active_helpers is not None
            else len(self.helpers)
        )
        if active_count < self.lcc_config.resolved_reconstruction_threshold:
            raise ValueError(
                "Not enough helper responses for reconstruction. "
                f"Need at least {self.lcc_config.resolved_reconstruction_threshold}, "
                f"got {active_count}."
            )

        helper_indices = np.arange(len(self.helpers))
        if self.simulation_config.shuffle_helpers:
            helper_indices = self.rng.permutation(helper_indices)
        selected_indices = np.sort(helper_indices[:active_count])

        return [
            HelperResponse(
                helper_id=self.helpers[index].helper_id,
                evaluation_point=self.helpers[index].evaluation_point,
                payload=helper_payloads[index],
            )
            for index in selected_indices
        ]
