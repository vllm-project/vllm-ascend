# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Decode plan for fused C8 attention over a Core-owned cache handle."""

from typing import TYPE_CHECKING

import torch

from vllm_ascend.hisparse.cache_ops import HOST_PLAN_BITMAP_PAD_WORDS

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle


class AscendHiSparseCacheHandle:
    def __init__(self, cache: "HiSparseCacheHandle") -> None:
        self.cache = cache

    def resident_indices(
        self,
        request_ids: torch.Tensor,
        logical_topk: torch.Tensor,
        num_valid_rows: torch.Tensor,
    ) -> torch.Tensor | None:
        """Map a fully resident Target batch without touching Hot state."""
        from vllm_ascend.ops.triton.hisparse import RESIDENT_C8_MAX_TABLE_COLUMNS, map_resident_c8_indices

        cache = self.cache
        if (
            cache.block_table is None
            or cache.view is None
            or not 0 < cache.block_table.size(1) <= RESIDENT_C8_MAX_TABLE_COLUMNS
        ):
            return None
        runtime = cache.runtime
        shared = runtime.index_group.shared_topk
        physical = shared.physical_topk_indices[runtime._step_rows(logical_topk.size(0))]
        if runtime.is_group_leader:
            map_resident_c8_indices(
                logical_topk,
                request_ids,
                runtime.request_state_indices,
                cache.block_table,
                num_valid_rows,
                physical,
                block_size=cache.view.block_size,
                stride_rows=cache.view.attention_block_stride,
                num_blocks=cache.view.cache.size(0),
            )
        return physical

    def swap_in(
        self,
        request_ids: torch.Tensor,
        logical_topk: torch.Tensor,
        block_size: int,
        num_valid_rows: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve on the consumer stream and let the fused op refill Hot.

        Each group follows Core's speculative row schedule. Only the leader
        mutates its tags/LRU, then each layer applies the same plan to its own
        payload. The plan scratch belongs to the binding and is consumed in
        order on the compute stream, including when the graph is replayed.
        """
        cache = self.cache
        runtime = cache.runtime
        ops = runtime.cache_ops
        assert ops.workspace is not None and cache.view is not None
        # The alias is owned by this binding and must be recreated after a rebind.
        if ops.overlap_host_cache is None:
            host = runtime.host_cache.unsqueeze(1)
            ops.overlap_host_cache = torch.ops._C_ascend.hisparse_mapped_host_view(
                host, ops.host_mapping.address_of(host)
            )
        group = runtime.index_group
        rows, topk = logical_topk.shape
        shared_rows = runtime._step_rows(rows)
        shared = group.shared_topk
        physical = shared.physical_topk_indices[shared_rows]
        # The resolver writes one bit per 32 compact positions in the suffix.
        plan_width = topk + HOST_PLAN_BITMAP_PAD_WORDS
        plan = ops.workspace.first_refs[: rows * plan_width].view(rows, plan_width)
        if runtime.is_group_leader:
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
                compact_attention_only=True,
            )
        return physical, plan, ops.overlap_host_cache
