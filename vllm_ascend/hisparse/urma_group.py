# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Stage a four-layer decode group from the compact plan produced by Core."""

from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, partial
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.hisparse.cache_ops import _cache_layout


def bind_urma_group(runtime, ops, *, fuse_leader: bool = False) -> None:
    """Bind one context to the leader and the followers sharing its local arena."""
    if not get_current_hardware_profile().supports(HardwareCapability.HISPARSE_URMA_PREFETCH):
        return
    group = runtime.index_group
    pool = ops.host_mapping._urma_pool
    try:
        row_bytes, _, _, _ = _cache_layout(runtime.host_cache, runtime.hot.cache)
    except ValueError:
        return
    if (
        runtime.kv_dtype != torch.float8_e4m3fn
        or row_bytes != 656
        or group.shared_topk.swap_host_physical_rows.numel() >= 2**31
    ):
        return
    if runtime is group.leader:
        from .urma_prefetch import prepare_prefetch

        ops.urma_prefetch_resources = prepare_prefetch(runtime)
        ops.urma_group = UrmaGroup()
        physical = group.shared_topk.physical_topk_indices if fuse_leader else None
        if physical is not None and ops.attention_capacity and 0 < physical.shape[1] <= 2048:
            host = runtime.host_cache.view(-1, 1, row_bytes)
            ops.leader_host = torch.ops._C_ascend.hisparse_mapped_host_view(host, ops.host_mapping.address_of(host))
            ops.leader_plan = torch.empty_like(physical, memory_format=torch.contiguous_format)
    else:
        leader_ops = group.leader.cache_ops
        if pool is getattr(leader_ops.host_mapping, "_urma_pool", None):
            ops.urma_group = leader_ops.urma_group


@cache
def shared_copy_stream(device: torch.device):
    from .urma_sync import _pointer

    class ProducerStream(torch.npu.Stream):
        def wait_event(self, event):
            # SyncLaunch waits bypass the task queue. Submit any event
            # recorded by Core on the current compute stream first.
            current = torch.npu.current_stream(self.device)
            if current.stream_id != self.stream_id:
                _pointer(current)
            super().wait_event(event)

    # One per NPU, from torch_npu's separate SyncLaunch pool. Normal
    # Shared Experts and the priority URMA lanes use other pools.
    return ProducerStream(device=device, is_sync_launch=1)


def register_urma_index_layer(builder, has_indexer, vllm_config, *, row_width, kv_cache_dtype):
    """Construct the same Core index group with an independently pooled producer."""
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

    group = builder.current_group
    if has_indexer or group is None:
        # Core reserves one extra row in the physical index/count buffers.
        logical = builder.logical_topk_indices
        rows = builder.max_decode_rows + 1
        group = HiSparseMLAIndexGroup(
            logical_topk_indices=logical,
            physical_topk_indices=logical.new_empty((rows, logical.shape[1])),
            valid_topk_counts=logical.new_empty((rows,), dtype=torch.int32),
            side_stream=shared_copy_stream(logical.device),
            logical_topk_ready=torch.Event(),
            physical_topk_ready=torch.Event(),
            has_indexer=has_indexer,
        )
        builder.current_group = group
    return group, group.register_layer(vllm_config, row_width=row_width, kv_cache_dtype=kv_cache_dtype)


@dataclass
class _GroupCapture:
    leader: Any
    followers: tuple
    signed_plan: torch.Tensor | None = None
    ticket: Any = None
    next_follower: int = 0


class UrmaGroup:
    def __init__(self):
        # Core calls compact gather for both grouped and individual swaps. Only
        # replace the calls made synchronously inside this leader's swap_in.
        self._capture: ContextVar[_GroupCapture | None] = ContextVar("hisparse_urma_group", default=None)

    def select_swap_in(self, cache, metadata, *, fuse_leader: bool = False):
        from .urma_sync import capturing

        leader = cache.runtime
        group = leader.index_group
        if (
            not cache.prefetch_decode_group
            or metadata.num_prefills
            or metadata.pcp_has_global_prefill
            or metadata.num_decode_tokens != metadata.num_actual_tokens
            or metadata.num_decode_tokens == 0
            or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
            or not leader.backend.is_current_stream_capturing()
            or not capturing()
        ):
            return cache.swap_in, None

        followers = tuple(group.followers)
        members = cache.index_group_caches
        if (
            len(followers) != 3
            or len(members) != 4
            or cache is not members[0]
            or leader is not group.leader
            or any(member.draft_layer for member in members)
        ):
            return cache.swap_in, None
        for runtime, member in zip(followers, members[1:], strict=True):
            if (
                member.runtime is not runtime
                or runtime.index_group is not group
                or runtime.device != leader.device
                or getattr(runtime.cache_ops, "urma_group", None) is not self
            ):
                return cache.swap_in, None

        plan = leader.cache_ops.leader_plan if fuse_leader else None
        plan = None if plan is None else plan[: metadata.num_decode_tokens]
        capture = _GroupCapture(leader, followers, signed_plan=plan)
        return partial(self._swap_in, cache, capture), plan

    def signed_plan_for(self, ops):
        capture = self._capture.get()
        if capture is not None and ops is capture.leader.cache_ops:
            return capture.signed_plan
        return None

    def _swap_in(self, cache, capture, *args, **kwargs):
        token = self._capture.set(capture)
        try:
            result = cache.swap_in(*args, **kwargs)
            if capture.signed_plan is not None and capture.ticket is None:
                raise RuntimeError("Core skipped the compact refill while capturing HiSparse leader fusion")
            if capture.ticket is not None and capture.next_follower != len(capture.followers):
                raise RuntimeError("Core finished the HiSparse group before all followers were staged")
            return result
        finally:
            self._capture.reset(token)

    def gather_follower(self, ops, source_rows, destination_rows, counts) -> bool:
        """Publish the follower refills and indicate which gathers are handled."""
        from .urma_sync import defer_follower_wait

        capture = self._capture.get()
        if capture is None:
            return False
        stream = capture.leader.index_group.copy_stream
        if ops is capture.leader.cache_ops and capture.ticket is None:
            from .urma_prefetch import prefetch_followers

            capture.ticket = prefetch_followers(
                capture.leader, capture.followers, source_rows, destination_rows, counts, stream
            )
            return capture.signed_plan is not None
        index = capture.next_follower
        if capture.ticket is None or index >= len(capture.followers) or ops is not capture.followers[index].cache_ops:
            raise RuntimeError("Unexpected compact gather order while recording HiSparse URMA follower waits")
        defer_follower_wait(ops, capture.ticket, index)
        capture.next_follower += 1
        return True
