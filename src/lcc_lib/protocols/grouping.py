from __future__ import annotations

import numpy as np

from lcc_lib.protocols.aggregation import SecureAggregator
from lcc_lib.utils.validation import validate_group_ids


class GroupedSecureReducer:
    """Secure grouped reductions built from linear secure aggregation."""

    def __init__(self, aggregator: SecureAggregator) -> None:
        self.aggregator = aggregator

    def secure_groupby_sum(
        self, values: np.ndarray, group_ids: np.ndarray, n_groups: int
    ) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        groups = np.asarray(group_ids, dtype=np.int64)
        validate_group_ids(groups, n_groups=n_groups, n_rows=values.shape[0])

        contributions = np.zeros((values.shape[0], n_groups, values.shape[1]), dtype=np.float64)
        contributions[np.arange(values.shape[0]), groups] = values
        return self.aggregator.aggregate_sum(contributions)

    def secure_groupby_count(self, group_ids: np.ndarray, n_groups: int) -> np.ndarray:
        groups = np.asarray(group_ids, dtype=np.int64)
        validate_group_ids(groups, n_groups=n_groups, n_rows=groups.shape[0])

        contributions = np.zeros((groups.shape[0], n_groups), dtype=np.int64)
        contributions[np.arange(groups.shape[0]), groups] = 1
        return self.aggregator.aggregate_integer_sum(contributions)

    def secure_groupby_mean(
        self,
        values: np.ndarray,
        group_ids: np.ndarray,
        n_groups: int,
        previous_means: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        grouped_sums = self.secure_groupby_sum(values, group_ids, n_groups)
        grouped_counts = self.secure_groupby_count(group_ids, n_groups)

        if previous_means is None:
            means = np.zeros_like(grouped_sums)
        else:
            means = np.asarray(previous_means, dtype=np.float64).copy()

        non_empty = grouped_counts > 0
        means[non_empty] = grouped_sums[non_empty] / grouped_counts[non_empty, np.newaxis]
        return grouped_sums, grouped_counts, means
