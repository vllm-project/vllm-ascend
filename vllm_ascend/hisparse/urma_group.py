# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Stage follower URMA prefetch for four-layer HiSparse FULL decode groups on Ascend 950."""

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
from vllm_ascend.hisparse.cache_ops import _cache_layout
from vllm_ascend.utils import vllm_version_is


class UrmaMode(Enum):
    DISABLED = auto()
    COLLOCATED = auto()
    PD_MTE = auto()
    PD_URMA = auto()
    PD_URMA_AUTO = auto()

    @property
    def enabled(self) -> bool:
        return self in (UrmaMode.COLLOCATED, UrmaMode.PD_URMA, UrmaMode.PD_URMA_AUTO)

    @property
    def is_pd_urma(self) -> bool:
        return self in (UrmaMode.PD_URMA, UrmaMode.PD_URMA_AUTO)

    @property
    def explicit(self) -> bool:
        return self is UrmaMode.PD_URMA


def resolve_urma_mode(config) -> UrmaMode:
    """Share the deployment decision across layer construction, profiling and allocation."""
    from .host_pool import memfabric_pd_options

    if config is None:
        return UrmaMode.DISABLED
    transfer = getattr(config, "kv_transfer_config", None)
    pd, extra = memfabric_pd_options(transfer)
    pd_policy = None
    parallel = None
    if extra is not None:
        if "hisparse_shared_urma" in extra:
            requested = extra["hisparse_shared_urma"]
            if not isinstance(requested, bool):
                raise ValueError("MooncakeConnectorV2 hisparse_shared_urma must be a JSON boolean")
            if not requested:
                return UrmaMode.PD_MTE
            pd_policy = "required"
        else:
            pd_policy = "auto"
        p = config.parallel_config
        parallel = (
            p.tensor_parallel_size,
            p.pipeline_parallel_size,
            p.prefill_context_parallel_size,
            p.decode_context_parallel_size,
        )
    elif pd:
        # A producer has no Decode-side follower pool.
        return UrmaMode.DISABLED

    if config.attention_config.hisparse_config is None:
        if pd_policy == "required":
            raise ValueError("hisparse_shared_urma=true requires HiSparse")
        return UrmaMode.DISABLED
    graph = config.compilation_config.cudagraph_mode
    return _select_urma_mode(
        pd_policy, parallel, config.model_config.enforce_eager, graph is not None and graph.has_full_cudagraphs()
    )


@lru_cache(maxsize=32)
def _select_urma_mode(
    pd_policy: str | None, pd_parallel: tuple[int, int, int, int] | None, eager: bool, full_graph: bool
) -> UrmaMode:
    """Cache immutable inputs only. A collocated worker owns its pool even under TP."""
    required = pd_policy == "required"
    auto_pd = pd_policy == "auto"
    if pd_policy is not None and pd_parallel != (1, 1, 1, 1):
        if required:
            raise ValueError(f"hisparse_shared_urma=true requires TP=PP=PCP=DCP=1, got {pd_parallel}")
        return UrmaMode.PD_MTE
    if eager or not full_graph:
        if required:
            raise ValueError("hisparse_shared_urma=true requires FULL graph capture with enforce_eager=False")
        return UrmaMode.PD_MTE if auto_pd else UrmaMode.DISABLED

    reason = _urma_runtime_error()
    if reason is not None:
        if required:
            raise RuntimeError(f"hisparse_shared_urma=true requires SHARED+AICPU: {reason}")
        if auto_pd:
            logger.info_once("HiSparse PD URMA auto-disabled (%s); using SHARED+MTE.", reason)
            return UrmaMode.PD_MTE
        return UrmaMode.DISABLED
    if required:
        return UrmaMode.PD_URMA
    if auto_pd:
        return UrmaMode.PD_URMA_AUTO
    return UrmaMode.COLLOCATED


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

    mode = resolve_urma_mode(vllm_config)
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
            or len(group.followers) != 3
            or len(leader.index_group_caches) != 4
            or any(member.draft_layer for member in leader.index_group_caches)
            or any(
                layer.kv_dtype != torch.float8_e4m3fn or layer.row_width != 656 for layer in (runtime, *group.followers)
            )
            or group.shared_topk.swap_host_physical_rows.numel() >= 2**31
        ):
            continue
        eligible += 1
        profile_descriptor_bank(group, manager, pd_decode=mode.is_pd_urma)
        if group._ascend_urma_bank is not None:
            ready_groups.append(group)

    if not ready_groups:
        if mode.explicit:
            if eligible == 0:
                raise RuntimeError("hisparse_shared_urma=true found no eligible 1+3 FP8 C8 HiSparse decode groups")
            raise RuntimeError(
                f"hisparse_shared_urma=true failed to allocate URMA descriptor banks for all {eligible} eligible groups"
            )
        fallback = "SHARED+MTE" if mode is UrmaMode.PD_URMA_AUTO else "mapped host"
        logger.info(
            "HiSparse URMA profiled 0/%d ready groups (mode=%s, eligible=%d); skipping AICPU pool and using %s.",
            len(leaders),
            mode.name.lower(),
            eligible,
            fallback,
        )
        return

    bind_round = _BindRound(len(ready_groups), mode.explicit)
    for group in ready_groups:
        group._ascend_urma_bind_round = bind_round
    logger.info(
        "HiSparse URMA profiled %d/%d ready groups (mode=%s, eligible=%d).",
        len(ready_groups),
        len(leaders),
        mode.name.lower(),
        eligible,
    )


@dataclass
class _BindRound:
    """Count a group once, after a failure or after all three followers join."""

    total: int
    explicit: bool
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
            if self.explicit:
                raise RuntimeError(f"hisparse_shared_urma=true failed to bind any of {self.total} URMA-ready groups")
            logger.warning(
                "HiSparse URMA bound 0/%d ready groups (mode=auto); keeping active Host pool DVA on AIV gather path.",
                self.total,
            )
            return
        logger.info(
            "HiSparse URMA bound %d/%d ready groups (mode=%s).",
            bound,
            self.total,
            "explicit" if self.explicit else "auto",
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
    if not get_current_hardware_profile().supports(HardwareCapability.HISPARSE_URMA_PREFETCH):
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
    if runtime is not group.leader:
        leader_ops = group.leader.cache_ops
        if ops.host_mapping._urma_pool is getattr(leader_ops.host_mapping, "_urma_pool", None):
            ops.urma_group = leader_ops.urma_group
        return

    from .urma_prefetch import prepare_prefetch

    try:
        workspace = prepare_prefetch(runtime)
    except (RuntimeError, MemoryError, OSError, ValueError) as exc:
        logger.warning_once("HiSparse URMA workspace unavailable (%s), using AIV gather.", str(exc))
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


def register_urma_index_layer(builder, has_indexer, vllm_config, *, row_width, kv_cache_dtype):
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
            if resolve_urma_mode(vllm_config).explicit:
                raise
            logger.warning_once("HiSparse URMA producer unavailable (%s), using a standard index group.", str(exc))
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
    c8_inputs: tuple[torch.Tensor, torch.Tensor] | None = None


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

    def stage_c8_plan(self, plan, physical) -> None:
        """Only the active leader capture can opt into the C8 split."""
        capture = self._capture.get()
        if capture is not None and capture.leader.cache_ops.urma_prefetch_workspace.split is not None:
            capture.c8_inputs = plan, physical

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
