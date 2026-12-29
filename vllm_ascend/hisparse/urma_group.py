# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Stage follower URMA prefetch for four-layer HiSparse FULL decode groups on Ascend 950."""

from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cache, lru_cache
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.hisparse.cache_ops import _cache_layout
from vllm_ascend.hisparse.config import parse_urma_prefetch_enabled
from vllm_ascend.hisparse.host_pool import uses_memfabric_pd
from vllm_ascend.utils import vllm_version_is


def resolve_urma_prefetch_enabled(config) -> bool:
    """Validate explicit URMA opt-in for layer construction, profiling and allocation."""
    if config is None or not parse_urma_prefetch_enabled(config):
        return False

    parallel = None
    if uses_memfabric_pd(config.kv_transfer_config):
        p = config.parallel_config
        parallel = (
            p.tensor_parallel_size,
            p.pipeline_parallel_size,
            p.prefill_context_parallel_size,
            p.decode_context_parallel_size,
        )
    graph = config.compilation_config.cudagraph_mode
    _validate_urma_prefetch(
        parallel, config.model_config.enforce_eager, graph is not None and graph.has_full_cudagraphs()
    )
    if graph is not None and graph.separate_routine():
        _validate_urma_decode_graphs(config)
    return True


def _validate_urma_decode_graphs(config) -> None:
    # The combined capture grid can contain only prefill or draft graphs.
    compilation = config.compilation_config
    sizes = getattr(compilation, "decode_cudagraph_capture_request_sizes", None)
    if sizes is None:
        return
    if not sizes:
        raise ValueError(
            "enable_hisparse_urma_prefetch=true requires at least one FULL decode graph. "
            "Leave decode_cudagraph_capture_request_sizes unset or provide a nonempty list."
        )
    if getattr(compilation, "max_cudagraph_capture_size", None) is None:
        return  # Core has not resolved the capture grid yet.

    from vllm.config.compilation import decode_cudagraph_capture_max_tokens, decode_cudagraph_capture_shapes

    from .urma_prefetch import MAX_URMA_ROWS

    query_len = config.uniform_decode_query_len
    if config.speculative_config is not None and config.speculative_config.enable_adaptive_verification:
        tokens = config.get_varlen_decode_cudagraph_token_sizes(query_len)
    else:
        # Match Core's clipping at the token budget for each target query length.
        shapes = decode_cudagraph_capture_shapes(
            sizes, config.get_decode_cudagraph_query_lens(query_len), decode_cudagraph_capture_max_tokens(compilation)
        )
        tokens = [n * q for n, q in shapes]
    if not any(0 < n <= MAX_URMA_ROWS for n in tokens):
        raise ValueError(
            f"enable_hisparse_urma_prefetch=true requires a FULL target decode graph with at most {MAX_URMA_ROWS} "
            "tokens. Check decode_cudagraph_capture_request_sizes and max_decode_cudagraph_capture_tokens."
        )


@lru_cache(maxsize=32)
def _validate_urma_prefetch(pd_parallel: tuple[int, int, int, int] | None, eager: bool, full_graph: bool) -> None:
    """Cache immutable inputs only. A collocated worker can own a private pool even under TP."""
    if pd_parallel is not None and pd_parallel != (1, 1, 1, 1):
        raise ValueError(
            "enable_hisparse_urma_prefetch=true requires TP=PP=PCP=DCP=1 on P/D Decode workers. "
            f"Got (TP, PP, PCP, DCP) = {pd_parallel}. Disable URMA prefetch to keep this configuration."
        )
    if eager or not full_graph:
        raise ValueError(
            "enable_hisparse_urma_prefetch=true requires FULL graph capture for decode with enforce_eager=False. "
            "Use FULL_DECODE_ONLY or FULL_AND_PIECEWISE."
        )
    reason = _urma_runtime_error()
    if reason is not None:
        raise RuntimeError(f"enable_hisparse_urma_prefetch=true requires SHARED+AICPU: {reason}")


def _urma_runtime_error() -> str | None:
    if not get_current_hardware_profile().supports(HardwareCapability.HISPARSE_URMA_PREFETCH):
        return "Ascend 950 URMA prefetch capability unavailable"
    try:
        from memfabric_hybrid import offload

        _ = offload.OffloadConfig, offload.Scene.SHARED, offload.Executor.AICPU
        for method in ("get_dva", "sparse_copy"):
            if not callable(getattr(offload.Offload, method, None)):
                return f"MemFabric Offload requires a callable {method}"
        from .urma_prefetch import _device_builder

        _device_builder()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def profiled_urma_bank_state(vllm_config) -> tuple[bool, int, int]:
    """Inspect the current worker's profiled leader banks without process-global state."""
    forward_context = getattr(getattr(vllm_config, "compilation_config", None), "static_forward_context", None)
    if not isinstance(forward_context, dict) or not forward_context:
        return False, 0, 0
    groups = []
    seen = set()
    for layer in forward_context.values():
        cache = getattr(layer, "hisparse_cache", None)
        if cache is None:
            continue
        runtime = getattr(cache, "runtime", None)
        group = getattr(runtime, "index_group", None)
        if runtime is None or group is None or runtime is not getattr(group, "leader", None):
            continue
        if id(group) not in seen:
            seen.add(id(group))
            groups.append(group)
    if not groups or not any(getattr(g, "_ascend_urma_profiled", False) for g in groups):
        return False, len(groups), 0
    ready = sum(1 for g in groups if getattr(g, "_ascend_urma_bank", None) is not None)
    return True, len(groups), ready


def prepare_urma_descriptor_banks(leaders, vllm_config, manager) -> None:
    """Profile only groups that can use rank-local URMA during FULL decode."""
    for leader in leaders:
        group = leader.runtime.index_group
        group._ascend_urma_bank = None
        group._ascend_urma_profiled = True
        group._ascend_urma_bind_round = None

    if not resolve_urma_prefetch_enabled(vllm_config):
        return

    from .urma_prefetch import profile_descriptor_bank

    eligible = 0
    ready_groups = []
    for leader in leaders:
        runtime = leader.runtime
        group = runtime.index_group
        if (
            len(group.followers) != 3
            or len(leader.index_group_caches) != 4
            or any(member.draft_layer for member in leader.index_group_caches)
            or any(
                layer.kv_dtype != torch.float8_e4m3fn or layer.row_width != 656 for layer in (runtime, *group.followers)
            )
            or group.shared_topk.swap_host_physical_rows.numel() >= 2**31
        ):
            continue
        eligible += 1
        profile_descriptor_bank(group, manager)
        if group._ascend_urma_bank is not None:
            ready_groups.append(group)

    if eligible == 0:
        raise RuntimeError("enable_hisparse_urma_prefetch=true found no eligible 1+3 FP8 C8 HiSparse decode groups")
    if len(ready_groups) != eligible:
        raise RuntimeError(
            f"enable_hisparse_urma_prefetch=true failed to allocate URMA descriptor banks "
            f"for {eligible - len(ready_groups)} of {eligible} eligible groups"
        )

    bind_round = _BindRound(len(ready_groups))
    for group in ready_groups:
        group._ascend_urma_bind_round = bind_round
    logger.info("HiSparse URMA profiled %d/%d ready groups.", len(ready_groups), len(leaders))


@dataclass
class _BindRound:
    """Count a group once all three followers have joined."""

    total: int
    bound: set[int] = field(default_factory=set)

    def finish_group(self, group) -> None:
        self.bound.add(id(group))
        if len(self.bound) == self.total:
            logger.info("HiSparse URMA bound %d/%d ready groups.", len(self.bound), self.total)
            self.bound.clear()  # Core can unbind and rebind without profiling again.


def bind_urma_group(runtime, ops) -> None:
    """Only report a group as bound when the leader and all followers share one dispatcher."""
    group = runtime.index_group
    if getattr(group, "_ascend_urma_bank", None) is None:
        return
    bind_round = group._ascend_urma_bind_round
    try:
        _bind_urma_member(runtime, ops)
        if runtime is group.leader:
            bind_round.bound.discard(id(group))
            group._ascend_urma_pending = {id(follower) for follower in group.followers}
        else:
            group._ascend_urma_pending.remove(id(runtime))
    except Exception:
        # Core unbinds all groups on failure, even those already counted.
        bind_round.bound.clear()
        raise
    if not group._ascend_urma_pending:
        bind_round.finish_group(group)


def _bind_urma_member(runtime, ops) -> None:
    group = runtime.index_group
    if getattr(ops.host_mapping, "_urma_pool", None) is None:
        raise RuntimeError("A profiled HiSparse URMA group requires an AICPU host pool")
    if not get_current_hardware_profile().supports(HardwareCapability.HISPARSE_URMA_PREFETCH):
        raise RuntimeError("HiSparse URMA prefetch is unavailable on the current device")
    try:
        row_bytes, _, _, _ = _cache_layout(runtime.host_cache, runtime.hot.cache)
    except ValueError as exc:
        raise RuntimeError(f"Invalid HiSparse URMA cache layout: {exc}") from exc
    if runtime.kv_dtype != torch.float8_e4m3fn or row_bytes != 656:
        raise RuntimeError(f"HiSparse URMA requires 656-byte FP8 C8 rows, got {row_bytes} bytes and {runtime.kv_dtype}")
    if group.shared_topk.swap_host_physical_rows.numel() >= 2**31:
        raise RuntimeError("HiSparse URMA swap plan exceeds the int32 indexing limit")
    if runtime is not group.leader:
        leader_ops = group.leader.cache_ops
        if leader_ops is None or leader_ops.urma_group is None:
            raise RuntimeError("Bind the HiSparse URMA leader before its followers")
        if ops.host_mapping._urma_pool is not getattr(leader_ops.host_mapping, "_urma_pool", None):
            raise RuntimeError("HiSparse URMA follower and leader must share the same AICPU host pool")
        ops.urma_group = leader_ops.urma_group
        return

    from .urma_prefetch import prepare_prefetch

    workspace = prepare_prefetch(runtime)
    if workspace is None:
        raise RuntimeError("HiSparse URMA leader lost its profiled descriptor bank")
    ops.urma_prefetch_workspace = workspace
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


def resolve_direct(cache, resolver, *args, **kwargs):
    return resolver(*args, **kwargs)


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
        """Stage all followers on the leader. Join each copy only at its consumer."""
        from .urma_sync import wait_for_follower

        runtime = cache.runtime
        if not runtime.is_group_leader:
            physical = resolver(*args, **kwargs)
            wait_for_follower(runtime.cache_ops)
            return physical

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
        return physical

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
            )
        defer_follower_wait(ops, capture.ticket, capture.next_follower)
        capture.next_follower += 1
        return True
