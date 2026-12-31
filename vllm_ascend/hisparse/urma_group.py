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
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.cache_ops import _cache_layout
from vllm_ascend.hisparse.utils import is_urma_prefetch_enabled
from vllm_ascend.utils import vllm_version_is


@cache
def validate_urma_runtime() -> None:
    """Check device and SDK support once per worker process across HiSparse layers."""
    if not get_current_hardware_profile().supports(HardwareCapability.HISPARSE_URMA_PREFETCH):
        raise RuntimeError("HiSparse URMA prefetch requires Ascend 950 URMA capability")
    try:
        from memfabric_hybrid import offload

        _ = offload.OffloadConfig, offload.Scene.SHARED, offload.Executor.AICPU
        for method in ("get_dva", "sparse_copy"):
            if not callable(getattr(offload.Offload, method, None)):
                raise RuntimeError(f"MemFabric Offload requires a callable {method}")
    except Exception as exc:
        raise RuntimeError(f"HiSparse URMA prefetch requires MemFabric SHARED+AICPU: {exc}") from exc


def prepare_urma_descriptor_banks(leaders, vllm_config, manager) -> None:
    """Profile only groups that can use rank-local URMA during FULL decode."""
    if not is_urma_prefetch_enabled(vllm_config):
        return

    from .host_pool import uses_memfabric_pd
    from .urma_prefetch import profile_descriptor_bank

    # The private C8 split experiments are scoped to disaggregated Decode.
    pd_decode = uses_memfabric_pd(vllm_config.kv_transfer_config)
    eligible = 0
    ready = 0
    for leader in leaders:
        runtime = leader.runtime
        group = runtime.index_group
        if (
            len(group.followers) != 3
            or len(leader.index_group_caches) != 4
            or any(member.draft_layer for member in leader.index_group_caches)
            or any(
                layer.kv_dtype != torch.float8_e4m3fn or layer.row_width != C8_ROW_BYTES
                for layer in (runtime, *group.followers)
            )
        ):
            continue
        eligible += 1
        # A gather plan has a wider tail and no C8 ticket consumer.
        split_eligible = pd_decode and not getattr(group, "_ascend_gather_plan", False)
        profile_descriptor_bank(group, manager, split_eligible=split_eligible, group_index=eligible)
        if group._ascend_urma_bank is not None:
            ready += 1

    if eligible == 0:
        raise RuntimeError("enable_hisparse_urma_prefetch=true found no eligible 1+3 FP8 C8 HiSparse decode groups")
    if ready != eligible:
        raise RuntimeError(
            f"enable_hisparse_urma_prefetch=true failed to allocate URMA descriptor banks "
            f"for {eligible - ready} of {eligible} eligible groups"
        )

    logger.info("HiSparse URMA profiled %d/%d ready groups.", ready, len(leaders))


def bind_urma_group(runtime, ops) -> None:
    """Bind a profiled leader or share its URMA dispatcher with a follower."""
    group = runtime.index_group
    if getattr(ops.host_mapping, "_urma_pool", None) is None:
        raise RuntimeError("A profiled HiSparse URMA group requires an AICPU host pool")
    try:
        _cache_layout(runtime.host_cache, runtime.hot.cache)
    except ValueError as exc:
        raise RuntimeError(f"Invalid HiSparse URMA cache layout: {exc}") from exc

    if runtime is not group.leader:
        leader_ops = group.leader.cache_ops
        if leader_ops is None or leader_ops.urma_group is None:
            raise RuntimeError("Bind the HiSparse URMA leader before its followers")
        if ops.host_mapping._urma_pool is not getattr(leader_ops.host_mapping, "_urma_pool", None):
            raise RuntimeError("HiSparse URMA follower and leader must share the same AICPU host pool")
        ops.urma_group = leader_ops.urma_group
        return

    from .urma_prefetch import prepare_prefetch

    ops.urma_prefetch_workspace = prepare_prefetch(runtime)
    ops.urma_group = UrmaGroup()


@cache
def shared_copy_stream(device: torch.device):
    from .urma_sync import _pointer

    class ProducerStream(torch.npu.Stream):
        _ascend_urma_producer = True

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
        producer = shared_copy_stream(logical.device)
        group = HiSparseMLAIndexGroup(
            logical_topk_indices=logical,
            physical_topk_indices=logical.new_empty((rows, logical.shape[1])),
            valid_topk_counts=logical.new_empty((rows,), dtype=torch.int32),
            side_stream=producer,
            logical_topk_ready=torch.Event(),
            physical_topk_ready=torch.Event(),
            has_indexer=has_indexer,
        )
        builder.current_group = group
    index = group.register_layer(vllm_config, row_width=row_width, kv_cache_dtype=kv_cache_dtype)
    if index == 0 and getattr(group.side_stream, "_ascend_urma_producer", False):
        group.cache(index).runtime.index_group._ascend_urma_producer_stream = group.side_stream
    return group, index


@dataclass
class _GroupCapture:
    leader: Any
    followers: tuple
    ticket: Any = None
    next_follower: int = 0
    c8_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None


def resolve_direct(cache, resolver, *args, **kwargs):
    return resolver(*args, **kwargs), None


def select_batch_resolver(cache, metadata):
    """Select once on the leader after prepare_for_batch, before any layer executes."""
    if metadata is None or metadata.num_decode_tokens == 0:
        return resolve_direct
    group = getattr(cache.runtime.cache_ops, "urma_group", None)
    if group is None or not group.eligible_for_batch(cache, metadata):
        return resolve_direct
    return group.resolve_and_wait


class UrmaGroup:
    def __init__(self):
        self._capture: ContextVar[_GroupCapture | None] = ContextVar("hisparse_urma_group", default=None)

    def eligible_for_batch(self, cache, metadata) -> bool:
        from .urma_prefetch import MAX_URMA_ROWS
        from .urma_sync import capturing

        leader = cache.runtime
        group = leader.index_group
        prefetch = cache.prefetch_decode_group if vllm_version_is("0.36.0") else cache.forward.prefetch_decode_group
        if (
            not prefetch
            or metadata.num_prefills
            or metadata.pcp_has_global_prefill
            or metadata.num_decode_tokens != metadata.num_actual_tokens
            or metadata.num_decode_tokens > MAX_URMA_ROWS
            or get_forward_context().cudagraph_runtime_mode not in (CUDAGraphMode.FULL, CUDAGraphMode.NONE)
            or not leader.backend.is_current_stream_capturing()
            or not capturing()
        ):
            return False

        followers = group.followers
        members = cache.index_group_caches
        return (
            len(followers) == 3
            and len(members) == 4
            and cache is members[0]
            and not any(getattr(member, "draft_layer", False) for member in members)
            and all(follower.cache_ops.urma_group is self for follower in followers)
            and leader.cache_ops.urma_prefetch_workspace is not None
        )

    def resolve_and_wait(self, cache, resolver, *args, **kwargs):
        """Return the resolver output and any C8 plan ticket needed by this follower."""
        from .urma_sync import wait_for_follower

        runtime = cache.runtime
        if not runtime.is_group_leader:
            physical = resolver(*args, **kwargs)
            return physical, wait_for_follower(runtime.cache_ops)

        followers = tuple(runtime.index_group.followers)
        capture = _GroupCapture(runtime, followers)
        token = self._capture.set(capture)
        try:
            physical = resolver(*args, **kwargs)
        finally:
            self._capture.reset(token)
        if capture.next_follower != len(followers):
            raise RuntimeError(
                f"HiSparse URMA expected {len(followers)} follower gathers in order, got {capture.next_follower}"
            )
        return physical, None

    def stage_c8_plan(self, plan, physical, request_ids, num_valid_rows) -> None:
        """Only the active leader capture can opt into the C8 split."""
        capture = self._capture.get()
        if capture is not None and capture.leader.cache_ops.urma_prefetch_workspace.split is not None:
            capture.c8_inputs = plan, physical, request_ids, num_valid_rows

    def gather_follower(self, ops, source, destination, counts) -> bool:
        from .urma_prefetch import prefetch_followers
        from .urma_sync import defer_follower_wait

        capture = self._capture.get()
        if capture is None or ops is capture.leader.cache_ops:
            return False
        if (
            capture.next_follower >= len(capture.followers)
            or ops is not capture.followers[capture.next_follower].cache_ops
        ):
            raise RuntimeError("HiSparse URMA received out-of-order or unexpected follower gather")
        if capture.next_follower == 0:
            capture.ticket = prefetch_followers(
                capture.leader,
                capture.followers,
                source,
                destination,
                counts,
                capture.leader.index_group.copy_stream,
                c8_inputs=capture.c8_inputs,
            )
        defer_follower_wait(ops, capture.ticket, capture.next_follower)
        capture.next_follower += 1
        return True
