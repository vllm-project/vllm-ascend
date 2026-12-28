# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Stage AICPU follower prefetch for four-layer HiSparse FULL decode groups."""

from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum, auto
from functools import cache, lru_cache
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.cache_ops import _cache_layout
from vllm_ascend.hisparse.urma_layout import NUM_FOLLOWERS
from vllm_ascend.utils import vllm_version_is


class PrefetchMode(Enum):
    DISABLED = auto()
    COLLOCATED = auto()
    PD_MTE = auto()
    PD_URMA = auto()
    PD_URMA_AUTO = auto()
    SDMA = auto()
    PD_SDMA = auto()

    @property
    def enabled(self) -> bool:
        return self not in (PrefetchMode.DISABLED, PrefetchMode.PD_MTE)

    @property
    def is_sdma(self) -> bool:
        return self in (PrefetchMode.SDMA, PrefetchMode.PD_SDMA)

    @property
    def explicit(self) -> bool:
        return self.is_sdma or self is PrefetchMode.PD_URMA

    @property
    def option(self) -> str:
        return "hisparse_sdma_prefetch" if self.is_sdma else "hisparse_shared_urma"

    def accepts(self, runtime, width: int) -> bool:
        dtype = torch.int8 if self.is_sdma else torch.float8_e4m3fn
        return (
            width == C8_ROW_BYTES
            and runtime.kv_dtype == dtype
            and (not self.is_sdma or getattr(runtime, "rows_per_unit", 1) == 1)
        )


def _requested_mode(transfer) -> PrefetchMode:
    from .host_pool import memfabric_pd_options, sdma_prefetch_requested

    pd, extra = memfabric_pd_options(transfer)
    if pd and extra is None:
        return PrefetchMode.DISABLED  # No Decode-side follower pool on the producer.
    if sdma_prefetch_requested(transfer):
        if extra is None:
            if transfer.kv_connector == "MultiConnector":
                raise ValueError("hisparse_sdma_prefetch=true requires MemFabric PD with MultiConnector")
            return PrefetchMode.SDMA
        if "hisparse_shared_urma" in extra:
            raise ValueError("Remove hisparse_shared_urma when enabling hisparse_sdma_prefetch")
        # Mooncake defaults to device_urma independently of the local refill.
        protocol = extra.get("memfabric_transfer_protocol")
        if not isinstance(protocol, str) or protocol.strip().lower() not in ("sdma", "device_rdma"):
            raise ValueError("Set memfabric_transfer_protocol to sdma or device_rdma on both A3 P/D endpoints")
        return PrefetchMode.PD_SDMA

    if extra is None:
        return PrefetchMode.COLLOCATED
    if "hisparse_shared_urma" not in extra:
        return PrefetchMode.PD_URMA_AUTO
    requested = extra["hisparse_shared_urma"]
    if not isinstance(requested, bool):
        raise ValueError("MooncakeConnectorV2 hisparse_shared_urma must be a JSON boolean")
    return PrefetchMode.PD_URMA if requested else PrefetchMode.PD_MTE


def resolve_prefetch_mode(config) -> PrefetchMode:
    """Share the deployment decision across layer construction, profiling and allocation."""
    if config is None:
        return PrefetchMode.DISABLED
    mode = _requested_mode(getattr(config, "kv_transfer_config", None))
    if not mode.enabled:
        return mode
    if config.attention_config.hisparse_config is None:
        if mode.explicit:
            raise ValueError(f"{mode.option}=true requires HiSparse")
        return PrefetchMode.DISABLED
    if mode is not PrefetchMode.COLLOCATED:
        p = config.parallel_config
        parallel: tuple[int, ...] = (
            p.pipeline_parallel_size,
            p.prefill_context_parallel_size,
            p.decode_context_parallel_size,
        )
        # LOCAL has no cross-rank communicator. Only SHARED+AICPU PD requires TP=1.
        if not mode.is_sdma:
            parallel = (p.tensor_parallel_size, *parallel)
        if any(size != 1 for size in parallel):
            if not mode.explicit:
                return PrefetchMode.PD_MTE
            axes = "PP=PCP=DCP" if mode.is_sdma else "TP=PP=PCP=DCP"
            raise ValueError(f"{mode.option}=true requires {axes}=1, got {parallel}")

    graph = config.compilation_config.cudagraph_mode
    full_graph = graph is not None and graph.has_full_cudagraphs() and not config.model_config.enforce_eager
    return _select_prefetch_mode(mode, full_graph)


@lru_cache(maxsize=32)
def _select_prefetch_mode(mode: PrefetchMode, full_graph: bool) -> PrefetchMode:
    """Cache only the worker's SDK probe and graph eligibility."""
    fallback = PrefetchMode.PD_MTE if mode is PrefetchMode.PD_URMA_AUTO else PrefetchMode.DISABLED
    if not full_graph:
        if mode.explicit:
            raise ValueError(f"{mode.option}=true requires FULL graph capture with enforce_eager=False")
        return fallback

    reason = _aicpu_runtime_error(sdma=mode.is_sdma)
    if reason is None:
        return mode
    if mode.explicit:
        scene = "LOCAL" if mode.is_sdma else "SHARED"
        raise RuntimeError(f"{mode.option}=true requires {scene}+AICPU: {reason}")
    if mode is PrefetchMode.PD_URMA_AUTO:
        logger.info_once("HiSparse PD URMA auto-disabled (%s); using SHARED+MTE.", reason)
    return fallback


def _capability(sdma: bool) -> HardwareCapability:
    return HardwareCapability.HISPARSE_SDMA_PREFETCH if sdma else HardwareCapability.HISPARSE_URMA_PREFETCH


def _aicpu_runtime_error(*, sdma: bool = False) -> str | None:
    if not get_current_hardware_profile().supports(_capability(sdma)):
        if sdma:
            return "Ascend A3 SDMA prefetch capability unavailable"
        return "Ascend 950 URMA prefetch capability unavailable"
    try:
        from memfabric_hybrid import offload

        _ = offload.OffloadConfig, offload.Scene.LOCAL if sdma else offload.Scene.SHARED, offload.Executor.AICPU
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
    """Profile only groups that can use rank-local AICPU prefetch during FULL decode."""
    for leader in leaders:
        group = leader.runtime.index_group
        group._ascend_urma_bank = None
        group._ascend_urma_profiled = True
        group._ascend_urma_bind_round = None

    mode = resolve_prefetch_mode(vllm_config)
    if not mode.enabled:
        return

    from .urma_prefetch import profile_descriptor_bank

    eligible = 0
    ready_groups = []
    for leader in leaders:
        runtime = leader.runtime
        group = runtime.index_group
        if (
            getattr(group, "_ascend_urma_producer_failed", False)
            or len(group.followers) != NUM_FOLLOWERS
            or len(leader.index_group_caches) != NUM_FOLLOWERS + 1
            or any(member.draft_layer for member in leader.index_group_caches)
            or any(not mode.accepts(layer, layer.row_width) for layer in (runtime, *group.followers))
            or group.shared_topk.swap_host_physical_rows.numel() >= 2**31
        ):
            continue
        eligible += 1
        profile_descriptor_bank(group, manager)
        if group._ascend_urma_bank is not None:
            ready_groups.append(group)

    if not ready_groups:
        if mode.explicit:
            if eligible == 0:
                dtype = "INT8" if mode.is_sdma else "FP8"
                raise RuntimeError(f"{mode.option}=true found no eligible 1+3 {dtype} C8 HiSparse decode groups")
            raise RuntimeError(
                f"{mode.option}=true failed to allocate AICPU descriptor banks for all {eligible} eligible groups"
            )
        fallback = "SHARED+MTE" if mode is PrefetchMode.PD_URMA_AUTO else "mapped host"
        logger.info(
            "HiSparse AICPU profiled 0/%d ready groups (mode=%s, eligible=%d); skipping AICPU pool and using %s.",
            len(leaders),
            mode.name.lower(),
            eligible,
            fallback,
        )
        return

    bind_round = _BindRound(len(ready_groups), mode)
    for group in ready_groups:
        group._ascend_urma_bind_round = bind_round
    logger.info(
        "HiSparse AICPU profiled %d/%d ready groups (mode=%s, eligible=%d).",
        len(ready_groups),
        len(leaders),
        mode.name.lower(),
        eligible,
    )


@dataclass
class _BindRound:
    """Count a group once, after a failure or after all three followers join."""

    total: int
    mode: PrefetchMode
    completed: int = 0
    bound: int = 0

    def finish_group(self, success: bool) -> None:
        self.completed += 1
        self.bound += int(success)
        if self.completed < self.total:
            return
        bound = self.bound
        self.completed = self.bound = 0  # Core can unbind and rebind without profiling again.
        if bound == 0:
            if self.mode.explicit:
                raise RuntimeError(f"{self.mode.option}=true failed to bind any of {self.total} AICPU-ready groups")
            logger.warning(
                "HiSparse AICPU bound 0/%d ready groups (mode=auto); keeping active Host pool DVA on AIV gather path.",
                self.total,
            )
            return
        logger.info(
            "HiSparse AICPU bound %d/%d ready groups (mode=%s).",
            bound,
            self.total,
            "explicit" if self.mode.explicit else "auto",
        )


def bind_urma_group(runtime, ops) -> None:
    """Only report a group as bound when the leader and all followers share one dispatcher."""
    group = runtime.index_group
    if ops.host_mapping._urma_pool is None or getattr(group, "_ascend_urma_bank", None) is None:
        return
    if runtime is group.leader:
        group._ascend_urma_pending = {id(follower) for follower in group.followers}
    elif id(runtime) not in group._ascend_urma_pending:
        return  # Already failed this group on an earlier member.
    else:
        group._ascend_urma_pending.remove(id(runtime))

    _bind_urma_member(runtime, ops)
    if ops.urma_group is None:
        group._ascend_urma_pending.clear()
    if not group._ascend_urma_pending:
        group._ascend_urma_bind_round.finish_group(ops.urma_group is not None)


def _bind_urma_member(runtime, ops) -> None:
    group = runtime.index_group
    mode = group._ascend_urma_bind_round.mode
    if not get_current_hardware_profile().supports(_capability(mode.is_sdma)):
        return
    try:
        row_bytes, _, _, _ = _cache_layout(runtime.host_cache, runtime.hot.cache)
    except ValueError:
        return
    if not mode.accepts(runtime, row_bytes) or group.shared_topk.swap_host_physical_rows.numel() >= 2**31:
        return
    if runtime is not group.leader:
        leader_ops = group.leader.cache_ops
        if ops.host_mapping._urma_pool is getattr(leader_ops.host_mapping, "_urma_pool", None):
            ops.urma_group = leader_ops.urma_group
        return

    from .urma_prefetch import prepare_prefetch

    try:
        workspace = prepare_prefetch(runtime)
    except (RuntimeError, MemoryError, OSError, ValueError) as exc:
        logger.warning_once("HiSparse AICPU workspace unavailable (%s), using AIV gather.", str(exc))
        return
    if workspace is not None:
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


def register_prefetch_index_layer(builder, has_indexer, vllm_config, *, row_width, kv_cache_dtype):
    """Construct the HiSparse index group with an independently pooled SyncLaunch producer."""
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

    group = builder.current_group
    if has_indexer or group is None:
        logical = builder.logical_topk_indices
        rows = builder.max_decode_rows + 1
        # Only stream creation can safely retry before Core mutates the group.
        try:
            producer = shared_copy_stream(logical.device)
        except (RuntimeError, OSError, TypeError, AttributeError) as exc:
            if resolve_prefetch_mode(vllm_config).explicit:
                raise
            logger.warning_once("HiSparse AICPU producer unavailable (%s), using a standard index group.", str(exc))
            fallback, index = builder.register_layer(
                has_indexer, vllm_config, row_width=row_width, kv_cache_dtype=kv_cache_dtype
            )
            fallback.cache(index).runtime.index_group._ascend_urma_producer_failed = True
            return fallback, index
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
            len(followers) == NUM_FOLLOWERS
            and len(members) == NUM_FOLLOWERS + 1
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
                f"HiSparse AICPU expected {len(followers)} follower gathers in order, got {capture.next_follower}"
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
            raise RuntimeError("HiSparse AICPU received out-of-order or unexpected follower gather")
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
