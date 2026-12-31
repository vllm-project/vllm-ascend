# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Publish an Ascend C8 refill plan over a Core-owned HiSparse cache."""

from operator import attrgetter
from weakref import proxy

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.v1.hisparse.runtime import HiSparseCacheHandle
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.hisparse.cache_ops import HOST_PLAN_BITMAP_WORDS
from vllm_ascend.utils import vllm_version_is

# Select the Core API once, but always read the current cache binding.
get_residency_resolver = attrgetter("resolve_residency")
get_host_block_table = attrgetter("host_block_table")
get_hot_stride = attrgetter("hot_buffer_stride")


class AscendHiSparseCacheHandle:
    def __init__(self, cache: HiSparseCacheHandle) -> None:
        self.cache = cache
        runtime = cache.runtime
        # Core sets draft_layer on the handle immediately before binding the
        # runtime. Expose it to the backend without owning the handle.
        runtime._ascend_c8_cache = proxy(cache)
        if runtime.is_group_leader:
            runtime.index_group.use_c8_overlap = False
        else:
            rows, topk = runtime.index_group.shared_topk.physical_topk_indices.shape
            device = runtime.device

            def allocate():
                with torch.inference_mode(False):
                    plan = torch.full((rows, topk + HOST_PLAN_BITMAP_WORDS), -1, dtype=torch.int32, device=device)
                    plan[:, topk:].zero_()
                return plan

            # The bitmap and plan never change. Mutable resolver output and Host
            # bindings retain their original group and layer lifetimes.
            key = ("ascend_hisparse_all_hit", device, torch.int32, rows, topk, HOST_PLAN_BITMAP_WORDS)
            self._all_hit_plan = current_workspace_manager().get_persistent_resource(key, allocate)

    @staticmethod
    def disable_group(cache: HiSparseCacheHandle) -> None:
        """Disable C8 overlap for the entire group before workspace preparation and binding."""
        group = cache.runtime.index_group
        group.use_c8_overlap = False
        for member in (group.leader, *group.followers):
            member._ascend_c8_cache = None

    @property
    def is_active(self) -> bool:
        return bool(getattr(self.cache.runtime.index_group, "use_c8_overlap", False))

    def refresh_c8_overlap(self, attn_metadata) -> bool:
        """Decide once per group and batch whether C8 overlap is active."""
        cache = self.cache
        group = cache.runtime.index_group
        ops = cache.runtime.cache_ops
        if (
            attn_metadata is None
            or not attn_metadata.c8_overlap
            or getattr(group.leader, "_ascend_c8_cache", None) is None
            or ops is None
            or ops.overlap_host_cache is None
        ):
            active = False
        elif attn_metadata.num_prefills:
            # Only the forward context knows whether a mixed batch is running eagerly.
            active = (
                not group.followers
                and not cache.draft_layer
                and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
            )
        else:
            # v0.36.0 keeps the per-batch fields on the cache handle itself;
            # vLLM main moved them under the forward view.
            prefetch = cache.prefetch_decode_group if vllm_version_is("0.36.0") else cache.forward.prefetch_decode_group
            active = prefetch or not group.followers
        group.use_c8_overlap = active
        return active

    def enable_gather_plan(self) -> None:
        self.cache.runtime.index_group._ascend_gather_plan = True

    def all_hit_inputs(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        plan = self._all_hit_plan
        if not 0 < rows <= plan.shape[0]:
            raise ValueError("HiSparse follower rows exceed the all-hit plan capacity")
        host = self.cache.runtime.cache_ops.overlap_host_cache
        assert host is not None
        return plan[:rows], host

    def resolve_residency(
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
        if vllm_version_is("0.36.0"):
            shared_rows = runtime._step_rows(rows)
            first_request = 0
        else:
            shared_rows = runtime._step_rows(rows, cache.forward.token_offset)
            first_request = cache.forward.request_offset
        shared = group.shared_topk
        physical = shared.physical_topk_indices[shared_rows]
        plan_width = ops.workspace.plan_width(topk)
        plan = ops.workspace.first_refs[: rows * plan_width].view(rows, plan_width)
        host_block_table = get_host_block_table(cache)
        assert host_block_table is not None
        hot_block_table = runtime.hot_block_table
        request_state_indices = runtime.request_state_indices
        if first_request:
            # Request IDs are local to this microbatch, while the tables cover the whole step.
            assert request_state_indices is not None
            hot_block_table = hot_block_table[first_request:]
            request_state_indices = request_state_indices[first_request:]
            host_block_table = host_block_table[first_request:]
        request_ids = request_ids.contiguous()
        ops.hisparse_resolve_residency(
            runtime.host_cache,
            runtime.hot.cache,
            hot_block_table,
            logical_topk,
            shared.device_topk_rows[shared_rows],
            group.device_global_indices,
            group.lru_slots,
            request_state_indices,
            get_hot_stride(runtime),
            runtime.max_union_rows,
            group.swap_stats,
            physical,
            runtime.hot.attention_block_stride,
            request_ids,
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
            if getattr(ops, "urma_group", None) is not None:
                ops.urma_group.stage_c8_plan(plan, physical, request_ids, num_valid_rows)
            self._stage_followers(shared_rows)
        return physical, plan, host

    def _stage_followers(self, shared_rows: slice) -> None:
        # Match Core's single copy-stream submission for the whole group.
        # The fused operator handles the leader. Followers still wait on
        # separate events so each can run as soon as its own rows are ready.
        group = self.cache.runtime.index_group
        group.copy_stream.wait_stream(torch.accelerator.current_stream())
        with group.copy_stream:
            for follower in group.followers:
                follower._swap_rows(shared_rows)
                if not vllm_version_is("0.36.0"):
                    follower._mark_staged(group.copy_stream)
                    continue
                if follower._layer_ready_event is None:
                    follower._layer_ready_event = torch.Event()
                follower._layer_ready_event.record(group.copy_stream)
                follower._swap_staged = True
