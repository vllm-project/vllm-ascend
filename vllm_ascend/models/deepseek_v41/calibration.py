# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 scratch ring pages for adaptive-verification calibration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm_ascend.attention.dsa_v41 import DeepseekV41StateBackend

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


# TODO(vllm-project/vllm): Remove C2Calibration and NPUModelRunner.profile_adaptive_verification()
# once upstream set_dummy_context() reserves isolated non-zero state pages and filters oversized
# calibration batches (upstream currently assigns block 0 and overlaps shared-pool KV reads).
class C2Calibration:
    """Assign disjoint non-zero scratch ring pages during adaptive profiling."""

    def __init__(self, ring_groups: tuple[int, ...], num_blocks: int):
        self.ring_groups = ring_groups
        self.num_blocks = num_blocks

    @classmethod
    def for_runner(cls, runner: NPUModelRunner) -> C2Calibration | None:
        ring_groups = tuple(
            i
            for i, groups in enumerate(runner.attn_groups)
            if any(group.backend is DeepseekV41StateBackend for group in groups)
        )
        if not ring_groups:
            return None
        # V4.1 places state, SWA and long KV in one shared device pool.
        return cls(ring_groups, runner.kv_cache_config.num_blocks)

    def fits(self, num_reqs: int) -> bool:
        # Block zero is reserved for padding.
        return 0 < num_reqs < self.num_blocks

    def prepare(self, tables: tuple[torch.Tensor, ...], num_reqs: int) -> None:
        """Reserve the last N pages for writes. Page zero stays read-only."""
        if len(tables) <= max(self.ring_groups):
            return
        for i in self.ring_groups:
            tables[i].zero_()
        if not self.fits(num_reqs):
            return
        first = self.num_blocks - num_reqs
        ring = tables[self.ring_groups[0]]
        pages = torch.arange(first, self.num_blocks, dtype=ring.dtype, device=ring.device)
        for i, table in enumerate(tables):
            if i in self.ring_groups:
                table[:num_reqs, 0].copy_(pages)
            else:
                # Core permits synthetic reads to wrap, but a shared physical
                # page must not be read as KV while a compressor writes to it.
                table[:num_reqs].remainder_(first)
