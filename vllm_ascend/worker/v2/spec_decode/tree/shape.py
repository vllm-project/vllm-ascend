# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-only tree dimensions shared by configuration, capture and publication."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TreeShape:
    """Separate draft depth K, root-excluded storage B and published nodes S.

    Node 0 is the accepted root; token/parent/depth storage contains nodes
    1..B. S is a host shape supplied by the builder, never a device readback.
    The drafter's query width is model-owned: anchor/shift-label handling must
    not be inferred from the target verification capacity.
    """

    depth: int
    budget: int
    topk: int

    def __post_init__(self) -> None:
        if self.depth < 1 or self.budget < self.depth or self.topk < 1:
            raise ValueError("Tree dimensions require depth >= 1, budget >= depth and topk >= 1")

    @property
    def target_query_len(self) -> int:
        """Maximum target rows per request, including its accepted root."""
        return 1 + self.budget

    def validate_selected_nodes(self, count: int) -> int:
        """Validate the builder's host publication width against target capacity."""
        if not 0 <= count < self.target_query_len:
            raise ValueError(f"Selected tree nodes {count} exceed capacity {self.target_query_len - 1}")
        return count
