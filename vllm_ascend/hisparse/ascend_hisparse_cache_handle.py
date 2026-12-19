# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Publish an Ascend C8 refill plan over a Core-owned HiSparse cache."""

from operator import attrgetter

import torch
from vllm.v1.hisparse.runtime import HiSparseCacheHandle
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.hisparse.cache_ops import HOST_PLAN_BITMAP_WORDS

# Select the Core API once, but always read the current cache binding.
if hasattr(HiSparseCacheHandle, "resolve_residency"):
    get_residency_resolver = attrgetter("resolve_residency")
    get_host_block_table = attrgetter("host_block_table")
    get_hot_stride = attrgetter("hot_buffer_stride")
else:
    get_residency_resolver = attrgetter("swap_in")
    get_host_block_table = attrgetter("source_block_table")
    get_hot_stride = attrgetter("region_stride")


class AscendHiSparseCacheHandle:
    def __init__(self, cache: HiSparseCacheHandle) -> None:
        self.cache = cache
        if cache.runtime.is_group_leader:
            # The runtime group owns scratch and has no reference back to the
            # MLA routing group. This marker only reserves the bitmap suffix.
            cache.runtime.index_group._ascend_c8_plan = True
        else:
            runtime = cache.runtime
            rows, topk = runtime.index_group.shared_topk.physical_topk_indices.shape
            device = runtime.device

            def allocate():
                plan = torch.full((rows, topk + HOST_PLAN_BITMAP_WORDS), -1, dtype=torch.int32, device=device)
                plan[:, topk:].zero_()
                return plan

            # The bitmap and plan never change. Mutable resolver output and Host
            # bindings retain their original group and layer lifetimes.
            key = ("ascend_hisparse_all_hit", device, torch.int32, rows, topk, HOST_PLAN_BITMAP_WORDS)
            self._all_hit_plan = current_workspace_manager().get_persistent_resource(key, allocate)

    @staticmethod
    def available() -> bool:
        """Require the packed overload, its Host alias and a plan-capable resolver."""
        ops = torch.ops._C_ascend
        try:
            return (
                ops.hisparse_c8_ops_available()
                and ops.npu_fused_sparse_attention_overlap.c8.has_kernel_for_dispatch_key("PrivateUse1")
                and ops.hisparse_mapped_host_view.default.has_kernel_for_dispatch_key("CPU")
                and ops.hisparse_resolve_residency.c8.has_kernel_for_dispatch_key("PrivateUse1")
            )
        except AttributeError:
            return False

    def prepare_group(self) -> bool:
        """Bind all Host aliases before the leader changes residency or queues a follower."""
        ops = self.cache.runtime.cache_ops
        if ops.overlap_host_cache is None:
            # create_cache_ops enforces the same capacity and workspace across the group.
            if ops.attention_capacity < ops.workspace.max_topk:
                return False
            shared = len(self.cache.index_group_caches) > 1
            try:
                # Bind the leader last so its alias indicates a complete group binding.
                for member in reversed(self.cache.index_group_caches):
                    if shared and member.draft_layer:
                        return False
                    runtime = member.runtime
                    ops = runtime.cache_ops
                    host = runtime.host_cache.unsqueeze(1)
                    ops.overlap_host_cache = torch.ops._C_ascend.hisparse_mapped_host_view(
                        host, ops.host_mapping.address_of(host)
                    )
            except (AttributeError, NotImplementedError, ValueError):
                return False
            except RuntimeError as exc:
                if not str(exc).startswith("HiSparse requires a registered contiguous host cache"):
                    raise
                return False
        return True

    def all_hit_inputs(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        plan = self._all_hit_plan
        if not 0 < rows <= plan.shape[0]:
            raise ValueError("HiSparse follower rows exceed the all-hit plan capacity")
        return plan[:rows], self.cache.runtime.cache_ops.overlap_host_cache

    def swap_in(
        self,
        request_ids: torch.Tensor,
        logical_topk: torch.Tensor,
        block_size: int,
        num_valid_rows: torch.Tensor,
        *,
        prefetch_followers: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve the leader and optionally emit a compact refill list for its followers."""
        cache = self.cache
        runtime = cache.runtime
        ops = runtime.cache_ops
        assert ops.workspace is not None and cache.view is not None
        host = ops.overlap_host_cache
        assert host is not None
        rows, topk = logical_topk.shape
        group = runtime.index_group
        if prefetch_followers and getattr(group, "_ascend_pending_follower_rows", None) is not None:
            raise RuntimeError("HiSparse follower prefetch tail was not released")
        shared_rows = runtime._step_rows(rows)
        shared = group.shared_topk
        physical = shared.physical_topk_indices[shared_rows]
        plan_width = topk + HOST_PLAN_BITMAP_WORDS
        plan = ops.workspace.first_refs[: rows * plan_width].view(rows, plan_width)
        host_block_table = get_host_block_table(cache)
        assert host_block_table is not None
        ops.hisparse_resolve_residency(
            runtime.host_cache,
            runtime.hot.cache,
            runtime.hot_block_table,
            logical_topk,
            shared.device_topk_rows[shared_rows],
            group.device_global_indices,
            group.lru_slots,
            runtime.request_state_indices,
            get_hot_stride(runtime),
            runtime.max_union_rows,
            group.swap_stats,
            physical,
            runtime.hot.attention_block_stride,
            request_ids.contiguous(),
            host_block_table,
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
            group.followers[0]._stage_this_layer(shared_rows)
            if len(group.followers) > 1:
                group._ascend_pending_follower_rows = shared_rows
        return physical, plan, host

    def release_prefetch_tail(self, rows: int) -> None:
        runtime = self.cache.runtime
        group = runtime.index_group
        shared_rows = getattr(group, "_ascend_pending_follower_rows", None)
        if shared_rows is None:
            return
        step = group.leader._swap_step
        valid_step = (
            runtime is group.followers[0]
            and shared_rows == slice(rows * (step - 1), rows * step)
            and runtime._swap_step + 1 == step
            and runtime._swap_staged
            and all(follower._swap_step + 1 == step and not follower._swap_staged for follower in group.followers[1:])
        )
        if not valid_step:
            raise RuntimeError("HiSparse follower prefetch tail has a different decode step")
        group._ascend_pending_follower_rows = None
        self._stage_prefetch_tail(shared_rows)

    def _stage_prefetch_tail(self, shared_rows: slice) -> None:
        # Core's _stage_this_layer waits on compute for every layer. F2 and
        # later followers share a single dependency, but need distinct events
        # for Core's wait_for_staged_swap to consume them independently.
        group = self.cache.runtime.index_group
        group.copy_stream.wait_stream(torch.accelerator.current_stream())
        with group.copy_stream:
            for follower in group.followers[1:]:
                follower._swap_rows(shared_rows)
                if follower._layer_ready_event is None:
                    follower._layer_ready_event = torch.Event()
                follower._layer_ready_event.record(group.copy_stream)
                follower._swap_staged = True
