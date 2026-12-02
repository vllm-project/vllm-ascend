# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Publish an Ascend C8 refill plan over a Core-owned HiSparse cache."""

from typing import TYPE_CHECKING

import torch

from vllm_ascend.hisparse.cache_ops import HOST_PLAN_BITMAP_WORDS

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle


class AscendHiSparseCacheHandle:
    def __init__(self, cache: "HiSparseCacheHandle") -> None:
        self.cache = cache

    def swap_in(
        self,
        request_ids: torch.Tensor,
        logical_topk: torch.Tensor,
        block_size: int,
        num_valid_rows: torch.Tensor,
        *,
        shared_rows: slice | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Let the fused attention launch refill each layer's Hot cache.

        The leader resolves residency on the compute stream. Followers reuse
        its plan with their own payloads on the same stream, including replay.
        """
        cache = self.cache
        runtime = cache.runtime
        ops = runtime.cache_ops
        assert ops.workspace is not None and cache.view is not None
        if ops.overlap_host_cache is None:
            # The alias belongs to this binding. Its lifetime follows the
            # registered Host pool and the graph that consumes it.
            host = runtime.host_cache.unsqueeze(1)
            ops.overlap_host_cache = torch.ops._C_ascend.hisparse_mapped_host_view(
                host, ops.host_mapping.address_of(host)
            )
        rows, topk = logical_topk.shape
        if shared_rows is None:
            shared_rows = runtime._step_rows(rows)
        group = runtime.index_group
        shared = group.shared_topk
        physical = shared.physical_topk_indices[shared_rows]
        plan_width = topk + HOST_PLAN_BITMAP_WORDS
        plan = ops.workspace.first_refs[: rows * plan_width].view(rows, plan_width)
        if runtime.is_group_leader:
            assert runtime.hot.block_size == block_size
            ops.hisparse_resolve_residency(
                runtime.host_cache,
                runtime.hot.cache,
                runtime.hot_block_table,
                logical_topk,
                shared.device_topk_rows[shared_rows],
                group.device_global_indices,
                group.lru_slots,
                runtime.request_state_indices,
                runtime.region_stride,
                runtime.max_union_rows,
                group.swap_stats,
                physical,
                runtime.hot.attention_block_stride,
                request_ids.contiguous(),
                cache.source_block_table,
                block_size,
                None,
                None,
                None,
                None,
                cache.block_table,
                cache.view.block_size,
                num_valid_rows,
                overlap_plan=plan,
            )
        return physical, plan, ops.overlap_host_cache
