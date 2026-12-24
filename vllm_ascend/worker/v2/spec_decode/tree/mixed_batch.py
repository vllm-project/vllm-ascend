# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host batch geometry. Never infer query counts from NPU tensor contents."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TreeMixedBatch:
    starts: tuple[int, ...]
    drafts: tuple[int, ...]

    @property
    def mixed(self):
        return 0 in self.drafts

    @classmethod
    def from_batch(cls, batch, budget):
        n = batch.num_reqs
        starts = tuple(map(int, batch.query_start_loc_np[: n + 1]))
        drafts = tuple(map(int, batch.num_draft_tokens_per_req[:n]))
        if len(drafts) != n or starts[0] != 0 or starts[-1] != batch.num_tokens:
            raise ValueError("Invalid tree batch extents")
        for start, end, count in zip(starts, starts[1:], drafts):
            if count < 0 or count > budget or (count and end - start != count + 1):
                raise ValueError("Expected one root and a topological draft prefix")
        return cls(starts, drafts)
