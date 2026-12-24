# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host batch geometry. Never infer query counts from NPU tensor contents."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TreeMixedBatch:
    starts: tuple[int, ...]
    drafts: tuple[int, ...]
    linear_lengths: tuple[int, ...]

    @property
    def mixed(self):
        return any(self.linear_lengths)

    @classmethod
    def from_batch(cls, batch, budget):
        n = batch.num_reqs
        starts = tuple(map(int, batch.query_start_loc_np[: n + 1]))
        drafts = tuple(map(int, batch.num_draft_tokens_per_req[:n]))
        if n <= 0 or len(starts) != n + 1 or len(drafts) != n or starts[0] != 0 or starts[-1] != batch.num_tokens:
            raise ValueError("Invalid tree batch extents")
        phases = getattr(batch, "is_prefilling_np", None)
        if phases is not None and len(phases) < n:
            raise ValueError("Missing tree request phases")
        linear_lengths = []
        for i, (start, end, count) in enumerate(zip(starts, starts[1:], drafts)):
            size = end - start
            prompt = phases is not None and phases[i]
            if size <= 0 or count < 0 or count > budget or (count and not prompt and size != count + 1):
                raise ValueError("Expected one root and a topological draft prefix")
            if prompt:
                # A prompt tail can include placeholder drafts. Never publish
                # them as real prompt history or follow a reused slot's parents.
                remaining = int(batch.prefill_len_np[i]) - int(batch.num_computed_prefill_tokens_np[i])
                if remaining <= 0:
                    raise ValueError("Empty prompt phase in tree verification")
                linear_lengths.append(min(size, remaining))
            else:
                linear_lengths.append(0 if count else size)
        return cls(starts, drafts, tuple(linear_lengths))
