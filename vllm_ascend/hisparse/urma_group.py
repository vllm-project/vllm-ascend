# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Stage follower URMA prefetch for four-layer HiSparse FULL decode groups on Ascend 950."""

from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.hisparse.cache_ops import _cache_layout


def bind_urma_group(runtime, ops) -> None:
    """Bind one URMA prefetch context to the leader and followers sharing its local arena."""
    if not get_current_hardware_profile().supports(HardwareCapability.HISPARSE_URMA_PREFETCH):
        return
    group = runtime.index_group
    pool = ops.host_mapping._urma_pool
    if pool is None:
        return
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
    else:
        leader_ops = group.leader.cache_ops
        if pool is getattr(leader_ops.host_mapping, "_urma_pool", None):
            ops.urma_group = leader_ops.urma_group


@cache
def shared_copy_stream(device: torch.device):
    from .urma_sync import _pointer

    class ProducerStream(torch.npu.Stream):
        def wait_event(self, event):
            # SyncLaunch waits bypass the task queue. Flush any event recorded
            # on the compute stream before issuing the wait.
            current = torch.npu.current_stream(self.device)
            if current.stream_id != self.stream_id:
                _pointer(current)
            super().wait_event(event)

    return ProducerStream(device=device, is_sync_launch=1)


def register_urma_index_layer(builder, has_indexer, vllm_config, *, row_width, kv_cache_dtype):
    """Construct the HiSparse index group with an independently pooled SyncLaunch producer."""
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

    group = builder.current_group
    if has_indexer or group is None:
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
    ticket: Any = None
    next_follower: int = 0


class UrmaGroup:
    def __init__(self):
        self._capture: ContextVar[_GroupCapture | None] = ContextVar("hisparse_urma_group", default=None)

    def _eligible_followers(self, cache, metadata):
        from .urma_sync import capturing

        leader = cache.runtime
        group = leader.index_group
        if (
            not cache.prefetch_decode_group
            or metadata is None
            or metadata.num_prefills
            or metadata.pcp_has_global_prefill
            or metadata.num_decode_tokens != metadata.num_actual_tokens
            or metadata.num_decode_tokens == 0
            or get_forward_context().cudagraph_runtime_mode not in (CUDAGraphMode.FULL, CUDAGraphMode.NONE)
            or not leader.backend.is_current_stream_capturing()
            or not capturing()
        ):
            return None

        followers = tuple(group.followers)
        members = cache.index_group_caches
        if (
            len(followers) != 3
            or len(members) != 4
            or cache is not members[0]
            or any(getattr(member, "draft_layer", False) for member in members)
            or any(follower.cache_ops.urma_group is not self for follower in followers)
            or leader.cache_ops.urma_prefetch_resources is None
        ):
            return None
        return followers

    def stage_all_followers_urma(self, cache, shared_rows: slice, metadata) -> bool:
        """Cooperative hook for AscendHiSparseCacheHandle (PR #23973).

        When Leader runs fused C8 overlap with `prefetch_followers=True`, replace
        the split AIV follower gathers with one SIMT+URMA prefetch for all three
        followers on `copy_stream`.
        """
        from .urma_prefetch import prefetch_followers
        from .urma_sync import defer_follower_wait

        followers = self._eligible_followers(cache, metadata)
        if followers is None:
            return False
        leader = cache.runtime
        group = leader.index_group
        shared = group.shared_topk
        group.copy_stream.wait_stream(torch.accelerator.current_stream())
        with group.copy_stream:
            ticket = prefetch_followers(
                leader,
                followers,
                shared.swap_host_physical_rows[shared_rows],
                shared.swap_device_physical_rows[shared_rows],
                shared.swap_counts[shared_rows],
                group.copy_stream,
            )
            for layer, follower in enumerate(followers):
                if follower._layer_ready_event is None:
                    follower._layer_ready_event = torch.Event()
                follower._layer_ready_event.record(group.copy_stream)
                follower._swap_staged = True
                defer_follower_wait(follower.cache_ops, ticket, layer)
        return True

    def select_swap_in(self, cache, metadata):
        """Standalone hook when URMA follower prefetch is enabled without C8 overlap."""
        followers = self._eligible_followers(cache, metadata)
        if followers is None:
            return cache.swap_in

        leader = cache.runtime

        def _swap_in(*args, **kwargs):
            capture = _GroupCapture(leader, followers)
            token = self._capture.set(capture)
            try:
                result = cache.swap_in(*args, **kwargs)
            finally:
                self._capture.reset(token)
            if capture.next_follower not in (0, len(followers)):
                raise RuntimeError("HiSparse URMA intercepted only part of a four-layer decode group")
            return result

        return _swap_in

    def gather_follower(self, ops, source, destination, counts) -> bool:
        from .urma_prefetch import prefetch_followers
        from .urma_sync import defer_follower_wait

        capture = self._capture.get()
        if capture is None:
            return False
        if capture.next_follower >= len(capture.followers) or ops is not capture.followers[capture.next_follower].cache_ops:
            return False
        if capture.next_follower == 0:
            capture.ticket = prefetch_followers(
                capture.leader,
                capture.followers,
                source,
                destination,
                counts,
                capture.leader.index_group.copy_stream,
            )
        defer_follower_wait(ops, capture.ticket, capture.next_follower)
        capture.next_follower += 1
        return True
