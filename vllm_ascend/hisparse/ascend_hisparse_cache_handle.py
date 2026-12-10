# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Publish an Ascend C8 refill plan over a Core-owned HiSparse cache."""

from typing import TYPE_CHECKING

import torch

from vllm_ascend.hisparse.cache_ops import HOST_PLAN_BITMAP_WORDS

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle


class AscendHiSparseCacheHandle:
    def __init__(
        self, cache: "HiSparseCacheHandle", *, leader_only: bool = False, fuse_prefetched_followers: bool = False
    ) -> None:
        self.cache = cache
        self.leader_only = leader_only
        self.fuse_prefetched_followers = fuse_prefetched_followers
        if fuse_prefetched_followers and not cache.runtime.is_group_leader:
            runtime = cache.runtime
            group = runtime.index_group
            if not hasattr(group, "_ascend_c8_all_hit_plan"):
                rows, topk = group.shared_topk.physical_topk_indices.shape
                # Read-only group storage is initialized before warmup and graph capture.
                plan = torch.full((rows, topk + HOST_PLAN_BITMAP_WORDS), -1, dtype=torch.int32, device=runtime.device)
                plan[:, topk:].zero_()
                group._ascend_c8_all_hit_plan = plan

    def all_hit_inputs(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        plan = self.cache.runtime.index_group._ascend_c8_all_hit_plan
        if not 0 < rows <= plan.shape[0]:
            raise ValueError("HiSparse follower rows exceed the all-hit plan capacity")
        return plan[:rows], self._mapped_host_cache()

    def _mapped_host_cache(self) -> torch.Tensor:
        runtime = self.cache.runtime
        ops = runtime.cache_ops
        if ops.overlap_host_cache is None:
            # The alias follows this layer's registered pool and graph binding.
            host = runtime.host_cache.unsqueeze(1)
            ops.overlap_host_cache = torch.ops._C_ascend.hisparse_mapped_host_view(
                host, ops.host_mapping.address_of(host)
            )
        return ops.overlap_host_cache

    def swap_in(
        self,
        request_ids: torch.Tensor,
        logical_topk: torch.Tensor,
        block_size: int,
        num_valid_rows: torch.Tensor,
        *,
        prefetch_followers: bool = False,
        metadata=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Let the fused attention launch refill each layer's Hot cache.

        The leader resolves on the compute stream. Followers can reuse its
        signed plan or gather from the compact list on the group copy stream.
        """
        cache = self.cache
        runtime = cache.runtime
        ops = runtime.cache_ops
        assert ops.workspace is not None and cache.view is not None
        host = self._mapped_host_cache()
        rows, topk = logical_topk.shape
        group = runtime.index_group
        if prefetch_followers and getattr(group, "_ascend_pending_follower_rows", None) is not None:
            raise RuntimeError("HiSparse follower prefetch tail was not released")
        shared_rows = runtime._step_rows(rows)
        shared = group.shared_topk
        physical = shared.physical_topk_indices[shared_rows]
        plan_width = topk + HOST_PLAN_BITMAP_WORDS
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
                shared.swap_host_physical_rows[shared_rows] if prefetch_followers else None,
                shared.swap_device_physical_rows[shared_rows] if prefetch_followers else None,
                shared.swap_counts[shared_rows] if prefetch_followers else None,
                cache.block_table,
                cache.view.block_size,
                num_valid_rows,
                overlap_plan=plan,
            )
            if prefetch_followers:
                if ops.urma_group is None or not ops.urma_group.stage_all_followers_urma(
                    cache, shared_rows, metadata
                ):
                    self._stage_followers(shared_rows, first=True)
                    if len(group.followers) > 1:
                        group._ascend_pending_follower_rows = shared_rows
        return physical, plan, host

    def release_prefetch_tail(self, rows: int, *, after_f1_pack: bool = False) -> None:
        runtime = self.cache.runtime
        group = runtime.index_group
        shared_rows = getattr(group, "_ascend_pending_follower_rows", None)
        if shared_rows is None:
            return
        if after_f1_pack:
            step = group.leader._swap_step
            valid_step = (
                runtime is group.followers[0]
                and runtime._swap_step == step
                and not runtime._swap_staged
                and shared_rows == slice(rows * (step - 1), rows * step)
                and all(
                    follower._swap_step + 1 == step and not follower._swap_staged for follower in group.followers[1:]
                )
            )
        else:
            valid_step = (
                shared_rows.stop - shared_rows.start == rows and group.leader._swap_step == runtime._swap_step + 1
            )
        if not valid_step:
            raise RuntimeError("HiSparse follower prefetch tail has a different decode step")
        group._ascend_pending_follower_rows = None
        self._stage_followers(shared_rows, first=False)

    def _stage_followers(self, shared_rows: slice, *, first: bool) -> None:
        group = self.cache.runtime.index_group
        followers = group.followers[:1] if first else group.followers[1:]
        group.copy_stream.wait_stream(torch.accelerator.current_stream())
        with group.copy_stream:
            for follower in followers:
                follower._swap_rows(shared_rows)
                if follower._layer_ready_event is None:
                    follower._layer_ready_event = torch.Event()
                follower._layer_ready_event.record(group.copy_stream)
                follower._swap_staged = True
