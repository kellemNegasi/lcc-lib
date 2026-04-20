from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lcc_lib.coding.field_ops import FieldConfig, add_mod


@dataclass(frozen=True)
class HelperNode:
    """In-process helper that receives one share per client per round."""

    helper_id: int
    evaluation_point: int


@dataclass(frozen=True)
class HelperAggregate:
    """Per-helper aggregate payload returned after a round is finalized."""

    helper_id: int
    evaluation_point: int
    payload: np.ndarray
    num_contributors: int


@dataclass
class _RoundState:
    vector_length: int | None = None
    contributor_ids: set[str] = field(default_factory=set)
    uploads_by_helper: dict[int, set[str]] = field(default_factory=dict)
    running_sums: dict[int, np.ndarray] = field(default_factory=dict)


class InMemoryHelperRuntime:
    """Round-scoped helper simulator for secure aggregation."""

    def __init__(
        self,
        field_config: FieldConfig,
        helper_evaluation_points: tuple[int, ...],
    ) -> None:
        self.field_config = field_config
        self.helpers = tuple(
            HelperNode(helper_id=index, evaluation_point=point)
            for index, point in enumerate(helper_evaluation_points)
        )
        self._rounds: dict[int, _RoundState] = {}

    def start_round(self, round_id: int) -> None:
        if round_id in self._rounds:
            raise ValueError(f"Round {round_id} is already active.")
        self._rounds[round_id] = _RoundState(
            uploads_by_helper={helper.helper_id: set() for helper in self.helpers}
        )

    def upload_share(
        self,
        round_id: int,
        client_id: str,
        helper_id: int,
        share: np.ndarray,
    ) -> None:
        round_state = self._get_round_state(round_id)
        helper = self._get_helper(helper_id)
        share_array = np.asarray(share, dtype=np.int64)
        if share_array.ndim != 1:
            raise ValueError("Each uploaded share must be a one-dimensional array.")

        if round_state.vector_length is None:
            round_state.vector_length = int(share_array.shape[0])
        elif share_array.shape[0] != round_state.vector_length:
            raise ValueError(
                f"Round {round_id} expected share length {round_state.vector_length}, "
                f"got {share_array.shape[0]} for helper {helper.helper_id}."
            )

        if client_id in round_state.uploads_by_helper[helper.helper_id]:
            raise ValueError(
                f"Duplicate share upload for round {round_id}, client '{client_id}', "
                f"helper {helper.helper_id}."
            )

        round_state.contributor_ids.add(client_id)
        round_state.uploads_by_helper[helper.helper_id].add(client_id)
        current_sum = round_state.running_sums.get(helper.helper_id)
        if current_sum is None:
            round_state.running_sums[helper.helper_id] = np.mod(
                share_array, self.field_config.modulus
            ).astype(np.int64, copy=False)
            return
        round_state.running_sums[helper.helper_id] = add_mod(
            current_sum,
            share_array,
            self.field_config,
        )

    def finalize_round(self, round_id: int) -> list[HelperAggregate]:
        round_state = self._get_round_state(round_id)
        if round_state.vector_length is None or not round_state.contributor_ids:
            raise ValueError(f"Round {round_id} has no uploaded shares.")

        expected_contributors = len(round_state.contributor_ids)
        aggregates: list[HelperAggregate] = []
        for helper in self.helpers:
            contributor_count = len(round_state.uploads_by_helper[helper.helper_id])
            if contributor_count != expected_contributors:
                raise ValueError(
                    f"Round {round_id} is incomplete for helper {helper.helper_id}. "
                    f"Expected {expected_contributors} uploads, got {contributor_count}."
                )
            helper_sum = round_state.running_sums.get(helper.helper_id)
            if helper_sum is None:
                raise ValueError(
                    f"Round {round_id} is missing an aggregate for helper {helper.helper_id}."
                )
            aggregates.append(
                HelperAggregate(
                    helper_id=helper.helper_id,
                    evaluation_point=helper.evaluation_point,
                    payload=helper_sum.copy(),
                    num_contributors=expected_contributors,
                )
            )
        return aggregates

    def reset_round(self, round_id: int) -> None:
        self._rounds.pop(round_id, None)

    def _get_round_state(self, round_id: int) -> _RoundState:
        try:
            return self._rounds[round_id]
        except KeyError as exc:
            raise ValueError(f"Round {round_id} has not been started.") from exc

    def _get_helper(self, helper_id: int) -> HelperNode:
        try:
            return self.helpers[helper_id]
        except IndexError as exc:
            raise ValueError(f"Unknown helper_id {helper_id}.") from exc
