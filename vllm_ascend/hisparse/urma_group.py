# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Stage a four-layer decode group from the compact plan produced by Core."""

from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.hisparse.cache_ops import _cache_layout


def bind_urma_group(runtime, ops) -> None:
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
    else:
        leader_ops = group.leader.cache_ops
        if pool is getattr(leader_ops.host_mapping, "_urma_pool", None):
            ops.urma_group = leader_ops.urma_group


@dataclass
class _GroupCapture:
    leader: Any
    followers: tuple
    ticket: Any = None
    next_follower: int = 0


class UrmaGroup:
    def __init__(self):
        # Core calls compact gather for both grouped and individual swaps. Only
        # replace the calls made synchronously inside this leader's swap_in.
        self._capture: ContextVar[_GroupCapture | None] = ContextVar("hisparse_urma_group", default=None)

    def select_swap_in(self, cache, metadata):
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
            return cache.swap_in

        followers = tuple(group.followers)
        members = cache.index_group_caches
        if (
            len(followers) != 3
            or len(members) != 4
            or cache is not members[0]
            or leader is not group.leader
            or any(member.draft_layer for member in members)
        ):
            return cache.swap_in
        for runtime, member in zip(followers, members[1:], strict=True):
            if (
                member.runtime is not runtime
                or runtime.index_group is not group
                or runtime.device != leader.device
                or getattr(runtime.cache_ops, "urma_group", None) is not self
            ):
                return cache.swap_in

        return partial(self._swap_in, cache, _GroupCapture(leader, followers))

    def _swap_in(self, cache, capture, *args, **kwargs):
        token = self._capture.set(capture)
        try:
            result = cache.swap_in(*args, **kwargs)
            if capture.ticket is not None and capture.next_follower != len(capture.followers):
                raise RuntimeError("Core finished the HiSparse group before all URMA follower waits were recorded")
            return result
        finally:
            self._capture.reset(token)

    def gather_follower(self, ops, source_rows, destination_rows, counts) -> bool:
        """Publish before Core gathers the leader, then replace each follower gather with its own wait."""
        capture = self._capture.get()
        if capture is None:
            return False
        stream = capture.leader.index_group.copy_stream
        if ops is capture.leader.cache_ops and capture.ticket is None:
            from .urma_prefetch import prefetch_followers

            capture.ticket = prefetch_followers(
                capture.leader, capture.followers, source_rows, destination_rows, counts, stream
            )
            return False
        index = capture.next_follower
        if capture.ticket is None or index >= len(capture.followers) or ops is not capture.followers[index].cache_ops:
            raise RuntimeError("Unexpected compact gather order while recording HiSparse URMA follower waits")
        capture.ticket.wait_layer(index, stream)
        capture.next_follower += 1
        return True
