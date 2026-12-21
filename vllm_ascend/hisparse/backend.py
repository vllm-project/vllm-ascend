# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Core HiSparse backend: NPU streams, mapped Host memory and DMA."""

from __future__ import annotations

import importlib
import weakref
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import logger
from vllm.v1.hisparse.backend import HiSparseBackend

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.utils import get_aux_stream, vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseIndexGroup, HiSparseRuntime
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
    from vllm_ascend.hisparse.host_pool import MappedHostTensor


def initialize_worker_dma(worker) -> None:
    from vllm_ascend.hisparse.recycled_invalidate import RecycledGroupInvalidator

    if worker.is_host_writer:
        # Core stages int64 slots; the Ascend slot producer uses int32.
        staging = worker._slot_mapping_staging
        slots = worker.cache_handles[0].slot_mapping
        if staging is not None and not staging.num_tokens and slots.device.type == "npu":
            if slots.dtype == torch.int32:
                staging.slots = torch.empty(staging.slots.shape, dtype=slots.dtype, device="cpu", pin_memory=True)
    worker._ascend_recycled_invalidator = RecycledGroupInvalidator.bind(worker)


def packed_cache_row_capacity(cache: torch.Tensor) -> int:
    """Return the physical row span of a packed cache, including inter-block gaps."""
    block_stride = cache.stride(0) // cache.stride(1)
    return (cache.size(0) - 1) * block_stride + cache.size(1)


def _allocate_resolver_workspace(runtime: HiSparseRuntime):
    from vllm_ascend.hisparse.cache_ops import ResolverWorkspace

    return ResolverWorkspace(
        max_rows=runtime.max_swap_rows,
        hot_size=runtime.region_stride if vllm_version_is("0.35.0") else runtime.hot_buffer_stride,
        max_union_rows=runtime.max_union_rows,
        device=runtime.device,
        max_topk=runtime.index_group.shared_topk.device_topk_rows.shape[1],
        overlap=getattr(runtime, "_ascend_c8_cache", None) is not None,
    )


def _bind_overlap_host_cache(runtime: HiSparseRuntime, ops: HiSparseNPUOps) -> None:
    """Only a fully bound group may publish the leader's refill plan."""
    group = runtime.index_group
    leader_ops = ops if runtime is group.leader else group.leader.cache_ops
    if runtime is not group.leader and leader_ops.overlap_host_cache is None:
        return
    cache = getattr(runtime, "_ascend_c8_cache", None)
    assert ops.workspace is not None
    if (
        cache is not None
        and ops.attention_capacity >= ops.workspace.max_topk
        and not (group.followers and cache.draft_layer)
    ):
        host = runtime.host_cache.unsqueeze(1)
        address = ops.host_mapping.address_of(host)
        ops.overlap_host_cache = torch.ops._C_ascend.hisparse_mapped_host_view(host, address)
        return
    # Bindings are leader-first. An ineligible follower disables overlap for this binding.
    leader_ops.overlap_host_cache = None


def _allocate_attention_lengths(runtime: HiSparseRuntime) -> tuple[torch.Tensor, torch.Tensor] | None:
    if runtime.kv_dtype not in (torch.int8, torch.float8_e4m3fn):
        return None
    return (
        torch.arange(runtime.max_swap_rows + 1, dtype=torch.int32, device=runtime.device),
        torch.empty((1,), dtype=torch.int32, device=runtime.device),
    )


_DECODE_HOST_TASK_MIN_MULTI_FOLLOWERS = 2


def _decode_host_task_follower_count(runtime: HiSparseRuntime) -> int | None:
    """Return the number of followers in this runtime's index group, if known."""
    group = getattr(runtime, "index_group", None)
    followers = getattr(group, "followers", None)
    if followers is None:
        return None
    return len(followers)


def _decode_host_task_scope_allows(runtime: HiSparseRuntime, cfg: Any) -> bool:
    """Whether ``decode_scope`` lets this layer's swap use the in-graph HostTask.

    ``decode_scope="all"`` keeps the original behavior (every decode swap).
    ``decode_scope="followers"`` keeps the Triton kernel on index-group leaders,
    whose ``_layer_ready_event`` is on the compute critical path, and stages only
    follower layers, whose swaps are hidden behind the leader's attention/MLP
    compute. Every layer is a leader in a single-layer group, so such groups and
    models with an indexer on every layer stay on the kernel.

    ``decode_scope="multi_follower"`` narrows ``"followers"`` to groups with at
    least two follower layers. A lone follower (for example the truncated
    L6/L7 group of the A2 L8 layout) has too little hidden SFA gather work to
    pay for a host callback and can expose callback tail latency, so it stays
    on the Triton kernel. Unknown group geometry is refused conservatively.
    """
    if not cfg.decode:
        return False
    if cfg.decode_scope == "followers":
        return not runtime.is_group_leader
    if cfg.decode_scope == "multi_follower":
        if runtime.is_group_leader:
            return False
        followers = _decode_host_task_follower_count(runtime)
        return followers is not None and followers >= _DECODE_HOST_TASK_MIN_MULTI_FOLLOWERS
    return True


def _decode_prefetch_guard(runtime: HiSparseRuntime, group: Any) -> Callable[[], bool] | None:
    """Return a probe of this layer's ``prefetch_decode_group`` flag, or None.

    ``HiSparseCacheHandle.prepare_group_for_batch`` sets the flag on every
    cache handle of an index group at the start of each forward (true for a
    decode / verification batch, false when followers must stage themselves
    through ``_stage_this_layer``). The flag lives on the cache handle, not
    on the runtime, so find the handle by its runtime identity. The weakref
    avoids tying the ops instance to the handle/runtime lifetime.
    Upstream ``HiSparseIndexGroup`` does not expose its cache handles (only
    ``HiSparseMLAIndexGroup`` holds a ``caches`` list), so this normally
    returns None. That is not an error: the capture call path
    (``_resolve_and_stage_group`` vs ``_stage_this_layer``) is the
    authoritative signal, and ``create_cache_ops`` substitutes a
    ``lambda: False`` sentinel so an unidentifiable caller still falls back to
    the Triton kernel. This probe is kept as a best-effort fallback for a
    layout that does expose the handle.
    """
    for cache in getattr(group, "caches", ()) or ():
        if getattr(cache, "runtime", None) is runtime:
            ref = weakref.ref(cache)

            def _probe(ref: Any = ref) -> bool:
                handle = ref()
                return bool(handle is not None and getattr(handle, "prefetch_decode_group", False))

            return _probe
    return None


def _decode_prefetch_never() -> bool:
    """Sentinel probe for hybrid followers: unidentifiable callers fall back.

    The capture call path is checked first in
    ``HiSparseNPUOps._try_decode_host_task``; this probe only applies when the
    caller cannot be identified, in which case the Triton kernel is kept.
    """
    return False


# Rollout guard thresholds: only the 8-layer L8 topology at device_buffer_size
# 32768 was model-validated on A2. These are warning-only (no default or
# behavior change).
_DECODE_HOST_TASK_VALIDATED_LAYERS = 8
_DECODE_HOST_TASK_LOW_BUFFER_THRESHOLD = 32768


def _read_num_hidden_layers() -> int | None:
    """Best-effort ``num_hidden_layers`` from the current vLLM config, or None.

    The model config is only readable when vLLM has published it (worker init /
    engine context). Every failure returns None so the guard can never break
    model initialisation; it also means the large-model warning is skipped when
    the config is not readable.
    """
    try:
        from vllm.config import get_current_vllm_config_or_none
        from vllm_ascend import ascend_config

        config = get_current_vllm_config_or_none() or ascend_config._INIT_VLLM_CONFIG
        if config is None:
            return None
        model_config = getattr(config, "model_config", None)
        sources = (
            getattr(model_config, "hf_text_config", None),
            getattr(model_config, "hf_config", None),
            model_config,
        )
        for source in sources:
            if source is None:
                continue
            value = getattr(source, "num_hidden_layers", None)
            if isinstance(value, int):
                return value
            text_config = getattr(source, "text_config", None)
            value = getattr(text_config, "num_hidden_layers", None)
            if isinstance(value, int):
                return value
    except Exception:
        return None
    return None


def _warn_decode_host_task_config(runtime: HiSparseRuntime, cfg: Any) -> None:
    """Warn once about measured-risky decode HostTask configurations.

    Pure diagnostics: never raises, never changes a default, never disables the
    path. The thresholds/numbers are the A2 L8 measurements recorded in
    ``docs/source/user_guide/configuration/additional_config.md``.
    """
    if not getattr(cfg, "decode", False):
        return
    if getattr(cfg, "decode_scope", "all") == "all":
        logger.warning_once(
            'HiSparse hisparse_cpu_gather.decode=true with decode_scope="all" stages every decode layer; '
            "A2 L8 1M measured +5.94% decode vs Triton at device_buffer_size=32768 (all-layer mode is not "
            'break-even). Use decode_scope="followers" or decode=false.'
        )
    region_stride = getattr(runtime, "region_stride", None)
    if not isinstance(region_stride, int):
        region_stride = getattr(runtime, "device_buffer_size", None)
    if isinstance(region_stride, int) and region_stride < _DECODE_HOST_TASK_LOW_BUFFER_THRESHOLD:
        logger.warning_once(
            f"HiSparse decode HostTask with effective device_buffer_size/region_stride={region_stride} "
            f"(< {_DECODE_HOST_TASK_LOW_BUFFER_THRESHOLD}): A2 L8 1M measured +7.41% decode hybrid at 8192 "
            "(and +10.3% for the earlier sync hybrid); hybrid is unmeasured at the derived default 4096, "
            "which is the fastest Triton configuration. Prefer decode=false at low device_buffer_size."
        )
    num_layers = _read_num_hidden_layers()
    if num_layers is not None and num_layers > _DECODE_HOST_TASK_VALIDATED_LAYERS:
        logger.warning_once(
            f"HiSparse decode HostTask on a {num_layers}-layer model: only the 8-layer L8 topology was "
            "model-validated on A2. A full 78-layer model with the same index sharing would stage up to 57 "
            "follower callbacks/step over 19 tight first-follower windows (config-derived, not measured), so "
            "expect a larger regression; measure before enabling."
        )


@torch.inference_mode(False)
def prepare_hisparse_workspaces(forward_context: dict[str, Any]) -> None:
    """Create real next-binding storage before Worker memory profiling.

    Core fixes group geometry when loading the model. Retain one scratch owner
    per actual group, and fresh C8 lengths for each consumed binding generation.
    Core's total-consumption measurement includes these retained allocations.
    """
    from vllm.v1.worker.workspace import current_workspace_manager

    prefetch_groups: dict[torch.device, list[HiSparseIndexGroup]] = {}
    for layer in forward_context.values():
        cache = getattr(layer, "hisparse_cache", None)
        if cache is None:
            continue
        runtime = cache.runtime
        group = runtime.index_group
        workspace = getattr(group, "_ascend_profiled_resolver", None)
        if workspace is None:
            # Identity, not shape, separates groups. The manager key does not
            # retain the runtime or any Host-pool/Graph owner.
            key = ("ascend_hisparse_resolver", object())
            workspace = current_workspace_manager().get_persistent_resource(
                key, lambda runtime=runtime: _allocate_resolver_workspace(runtime)
            )
            group._ascend_profiled_resolver = workspace
            if getattr(group.leader, "_ascend_c8_cache", None) is not None and group.followers:
                prefetch_groups.setdefault(runtime.device, []).append(group)
        if not hasattr(runtime, "_ascend_profiled_cache_ops"):
            runtime._ascend_profiled_cache_ops = workspace, _allocate_attention_lengths(runtime)

    for device, groups in prefetch_groups.items():
        stream = get_aux_stream(device, "hisparse_prefetch")
        for group in groups:
            group.copy_stream = stream


def ensure_hisparse_prefetch_streams(forward_context: dict[str, Any]) -> None:
    """Re-select shared prefetch streams in capture warmup if capture aliases their pool slot."""
    if torch.npu.is_current_stream_capturing():
        return
    prefetch_groups: dict[torch.device, list[HiSparseIndexGroup]] = {}
    seen: set[int] = set()
    for layer in forward_context.values():
        cache = getattr(layer, "hisparse_cache", None)
        if cache is None:
            continue
        runtime = cache.runtime
        group = runtime.index_group
        if id(group) in seen:
            continue
        seen.add(id(group))
        if getattr(group.leader, "_ascend_c8_cache", None) is not None and group.followers:
            prefetch_groups.setdefault(runtime.device, []).append(group)
    for device, groups in prefetch_groups.items():
        stream = get_aux_stream(device, "hisparse_prefetch", avoid_current=True)
        for group in groups:
            group.copy_stream = stream


class AscendHiSparseBackend(HiSparseBackend):
    stats_dtype = torch.int64
    # Verified for row and page D2H on the installed A5 runtime. Use this
    # conservative bound so the driver never receives an oversized batch.
    _D2H_BATCH_LIMIT = 2047

    def __init__(self) -> None:
        self._failed_dma_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._dma_restore: ContextVar[tuple[bool, MappedHostTensor | None]] = ContextVar(
            "hisparse_dma_restore", default=(False, None)
        )

    @contextmanager
    def host_to_device_dma(self, mapping: MappedHostTensor | None = None):
        # Core's descriptor API shares one entry point for restore and writeback.
        token = self._dma_restore.set((True, mapping))
        try:
            yield
        finally:
            self._dma_restore.reset(token)

    def check_available(self) -> None:
        from vllm.config import get_current_vllm_config_or_none

        from vllm_ascend import ascend_config
        from vllm_ascend.hisparse.cache_ops import _load_resolver
        from vllm_ascend.hisparse.host_pool import install, validate_hisparse_pd_order
        from vllm_ascend.utils import bootstrap_custom_op_env

        config = get_current_vllm_config_or_none() or ascend_config._INIT_VLLM_CONFIG
        if config is not None:
            validate_hisparse_pd_order(config)
        install()
        if not hasattr(torch.ops._C_ascend, "swap_blocks_batch"):
            # A5 disables the global custom-op selection policy. HiSparse still
            # needs its explicit DMA dependency; load the extension lazily here
            # without changing that policy for unrelated model operators.
            bootstrap_custom_op_env()
            try:
                importlib.import_module("vllm_ascend.vllm_ascend_C")
            except ImportError as error:
                raise RuntimeError("Ascend HiSparse requires the compiled Ascend DMA extension.") from error
            if not hasattr(torch.ops._C_ascend, "swap_blocks_batch"):
                raise RuntimeError("Ascend HiSparse requires the Ascend swap_blocks_batch operator.")
        _load_resolver()

    def pin_tensor(self, tensor: torch.Tensor) -> None:
        from vllm_ascend.hisparse.host_pool import MappedHostTensor

        tensor._hisparse_registration = MappedHostTensor(tensor)

    def unpin_tensor(self, tensor: torch.Tensor) -> None:
        registration = tensor._hisparse_registration
        # OH-01 (fail closed): the decode HostTask callback/DMA holds raw pointers
        # into the host pool and the plan/cache tensors. Drain device work before
        # retiring the mapping; if the drain cannot be proven (quiesce negative =
        # sync/DMA/stats failure, positive = callback still in flight, or an
        # exception) keep the registration attribute so the upstream retry
        # contract still holds and raise instead of closing the mapping while
        # device pointers may still be live.
        quiesce_rc = 0
        quiesce_exc: BaseException | None = None
        try:
            from vllm_ascend.hisparse import decode_host_task

            quiesce_rc = int(decode_host_task.quiesce(getattr(registration, "device", None)))
        except Exception as exc:
            quiesce_exc = exc
            logger.exception("Failed to quiesce HiSparse decode HostTask before unpin")
        if quiesce_exc is not None or quiesce_rc != 0:
            message = (
                f"HiSparse decode HostTask quiesce did not drain device work (rc={quiesce_rc}); "
                "keeping the host mapping pinned and refusing unpin"
            )
            if quiesce_exc is not None:
                raise RuntimeError(message) from quiesce_exc
            raise RuntimeError(message)
        registration.close()
        del tensor._hisparse_registration

    def create_cache_ops(self, runtime: HiSparseRuntime) -> Any:
        from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps

        group = runtime.index_group
        prepared = getattr(runtime, "_ascend_profiled_cache_ops", None)
        if runtime is group.leader:
            workspace = prepared[0] if prepared is not None else _allocate_resolver_workspace(runtime)
        else:
            leader_ops = group.leader.cache_ops
            if not isinstance(leader_ops, HiSparseNPUOps):
                raise RuntimeError("Bind the HiSparse leader before follower caches.")
            workspace = leader_ops.workspace
        mapping = runtime.registered_host_pool._hisparse_registration
        attention_capacity = 0
        attention_block_stride = None
        attention_lengths = None
        is_c8 = runtime.kv_dtype in (torch.int8, torch.float8_e4m3fn)
        if is_c8:
            from vllm_ascend.hisparse.c8 import c8_storage_view

            # The resolver consumes virtual page rows. Attention consumes dense
            # addresses relative to its own layer view, including any HMA gaps.
            # Qualify the bound geometry once, without adding replay-time work.
            view, block, attention_block_stride, _ = c8_storage_view(runtime.hot.cache)
            attention_view, _, _, _ = c8_storage_view(runtime.hot.attention_cache)
            attention_capacity = view.shape[0]
            if block != runtime.hot.block_size or attention_capacity > attention_view.shape[0]:
                raise ValueError("HiSparse C8 resolver and Attention views have incompatible geometry")
            if runtime is not group.leader and (
                attention_capacity != group.leader.cache_ops.attention_capacity
                or attention_block_stride != group.leader.cache_ops.attention_block_stride
            ):
                raise ValueError("Shared HiSparse C8 indices require matching per-layer page geometry")
            # Decode query shapes are bounded by the resolver workspace. These
            # values describe immutable geometry, not the current valid rows.
            # Prepare them before capture and retain them with this binding;
            # a rebind gets its own table and current physical KV span.
            attention_lengths = prepared[1] if prepared is not None else _allocate_attention_lengths(runtime)
            assert attention_lengths is not None
            attention_lengths[1].fill_(attention_view.shape[0])
        elif getattr(runtime, "_ascend_compact_attention_rows", False):
            hot = runtime.hot
            view = hot.attention_cache
            attention_capacity = packed_cache_row_capacity(view)
            # Core can expose the gaps between hot blocks as extra attention rows.
            if (
                hot.cache.data_ptr() != view.data_ptr()
                or hot.cache.stride(1) != view.stride(1)
                or hot.cache.stride(0) != hot.attention_block_stride * view.stride(1)
                or packed_cache_row_capacity(hot.cache) > attention_capacity
            ):
                raise ValueError("HiSparse BF16 resolver and attention views have incompatible row mappings")

        cfg = get_ascend_config().hisparse_cpu_gather
        _warn_decode_host_task_config(runtime, cfg)
        decode_host_task = _decode_host_task_scope_allows(runtime, cfg)
        decode_prefetch_guard = None
        if decode_host_task and cfg.decode_scope in ("followers", "multi_follower"):
            # W2-07: a follower HOST task is hidden behind the leader's compute
            # only when the leader's _resolve_and_stage_group prefetch loop
            # records it. That capture call path is the authoritative signal and
            # is checked when the callback is recorded (see
            # HiSparseNPUOps._try_decode_host_task). A resolvable cache
            # handle's prefetch_decode_group flag is only a last-resort fallback
            # for callers that cannot be identified. The upstream
            # HiSparseIndexGroup does not expose its cache handles, so the probe
            # is normally None; never disable hybrid for that. The sentinel
            # below makes unidentifiable callers fall back to the Triton kernel
            # (decode_prefetch_off) while identified prefetch calls arm.
            decode_prefetch_guard = _decode_prefetch_guard(runtime, group)
            if decode_prefetch_guard is None:
                decode_prefetch_guard = _decode_prefetch_never
        if decode_host_task:
            decode_host_task = self._decode_host_task_enabled(runtime, mapping)
        ops = HiSparseNPUOps(
            mapping,
            workspace,
            attention_capacity=attention_capacity,
            attention_block_stride=attention_block_stride,
            attention_lengths=attention_lengths,
            decode_host_task=decode_host_task,
            decode_prefetch_guard=decode_prefetch_guard,
        )
        if is_c8:
            _bind_overlap_host_cache(runtime, ops)
        if prepared is not None:
            del runtime._ascend_profiled_cache_ops
        return ops

    @staticmethod
    def _decode_host_task_enabled(runtime: HiSparseRuntime, mapping: MappedHostTensor) -> bool:
        """Gate the HostTask by ``decode``/``decode_scope`` before preparing it.

        ``decode_scope="followers"`` refuses leader layers before any preparation
        (no C++ ``prepare``, no ``graph armed``/payload for them, and no fallback
        counter: keeping the Triton kernel on leaders is an intentional scope
        choice, not a failure). ``decode_scope="multi_follower"`` additionally
        refuses single-follower groups for the same reason. Eligible followers
        still go through ``_prepare_decode_host_task`` and its existing refusal
        rules; the per-batch prefetch guard is attached by ``create_cache_ops``
        and checked on every follower recording (``decode_prefetch_off``
        fallback).
        """
        cfg = get_ascend_config().hisparse_cpu_gather
        if not _decode_host_task_scope_allows(runtime, cfg):
            return False
        if cfg.decode_scope == "followers":
            logger.info_once(
                "HiSparse decode HostTask scope=followers: index-group leader layers keep the Triton "
                "gather kernel; follower layers use the in-graph HostTask."
            )
        elif cfg.decode_scope == "multi_follower":
            logger.info_once(
                "HiSparse decode HostTask scope=multi_follower: index-group leaders and single-follower "
                "groups keep the Triton gather kernel; followers in multi-follower groups use the in-graph "
                "HostTask."
            )
        return AscendHiSparseBackend._prepare_decode_host_task(runtime, mapping)

    @staticmethod
    def _prepare_decode_host_task(runtime: HiSparseRuntime, mapping: MappedHostTensor) -> bool:
        """Prepare the decode in-graph HostTask arenas once per ops instance.

        Any refusal disables the path for this ops instance (the Triton kernel
        stays) and never fails model initialisation.
        """
        cfg = get_ascend_config().hisparse_cpu_gather
        if not cfg.decode:
            return False
        from vllm_ascend.hisparse import decode_host_task

        if not bool(getattr(mapping, "cpu_readable", True)):
            logger.warning_once(
                "HiSparse decode HostTask disabled for a shared MemFabric host-pool follower: "
                "its host cache is a metadata-only view without a local CPU mapping"
            )
            return False
        if not decode_host_task.available():
            logger.warning_once("HiSparse decode HostTask library is unavailable; keeping the Triton kernel.")
            return False
        device = runtime.device
        device_index = device.index if device.index is not None else torch.npu.current_device()
        try:
            max_rows = int(runtime.max_swap_rows)
            topk = int(runtime.index_group.shared_topk.device_topk_rows.shape[1])
            # OH-07: prepare on the target device (CreateContextResources binds it
            # for every arena/DMA stream allocation; enqueue verifies it).
            with torch.npu.device(device):
                status = decode_host_task.prepare(device_index, max_rows, topk)
        except Exception:
            logger.exception("HiSparse decode HostTask prepare failed; keeping the Triton kernel")
            return False
        if status != 1:
            logger.warning_once(
                "HiSparse decode HostTask prepare refused (status=%s, max_rows=%d, topk=%d); "
                "keeping the Triton kernel.",
                status,
                max_rows,
                topk,
            )
            return False
        return True

    def validate_kv_cache_config(self, kv_cache_config: KVCacheConfig) -> None:
        from .binding import _validate_indexer_spec, get_hisparse_indexer_specs

        for spec in get_hisparse_indexer_specs(kv_cache_config).values():
            _validate_indexer_spec(spec)

    def prepare_kv_cache_views(
        self,
        kv_cache_config: KVCacheConfig,
        kv_caches: dict[str, Any],
        forward_context: dict[str, Any],
    ) -> None:
        from .binding import prepare_hisparse_cache_views

        prepare_hisparse_cache_views(kv_cache_config, kv_caches, forward_context)

    def is_current_stream_capturing(self) -> bool:
        return torch.npu.is_current_stream_capturing()

    def gather_device_rows(self, source: torch.Tensor, destination: torch.Tensor, row_ids: torch.Tensor) -> None:
        from .cache_ops import gather_resident_rows

        gather_resident_rows(source, destination, row_ids)

    if vllm_version_is("0.35.0"):
        gather_resident_rows = gather_device_rows

    def swap_blocks_batch(self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor) -> None:
        if self._failed_dma_batches:
            raise RuntimeError("HiSparse DMA submission previously failed; restart this worker.")
        limit = self._D2H_BATCH_LIMIT
        count = src.size(0)
        if count > limit and any(t.ndim != 1 or t.size(0) != count or not t.is_contiguous() for t in (src, dst, sizes)):
            raise ValueError("HiSparse DMA split requires equal-length contiguous descriptor arrays.")
        restoring, mapping = self._dma_restore.get()
        direction = 0 if restoring else 1
        try:
            if mapping is not None:
                self._restore_mapped_pages(src, dst, sizes, mapping)
                return
            submit = torch.ops._C_ascend.swap_blocks_batch
            if count <= limit:
                submit(src, dst, sizes, direction, prefer_small_async=True)
                return
            for start in range(0, count, limit):
                end = min(start + limit, count)
                # Keep every chunk on Core's current DMA stream and on the batch API.
                submit(src[start:end], dst[start:end], sizes[start:end], direction, prefer_small_async=False)
            logger.info_once("[hisparse] Oversized DMA descriptor batch submitted in bounded chunks.", scope="process")
        except BaseException:
            # Core publishes its completion only after this method returns. Retain
            # the original storage in the process-cached backend on an uncertain
            # partial submit; Core shutdown drains the stream before freeing payloads.
            self._failed_dma_batches.append((src, dst, sizes))
            raise

    def _restore_mapped_pages(
        self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor, mapping: MappedHostTensor
    ) -> None:
        from memfabric_hybrid import offload

        # Followers import a device mapping. Their CPU tensors only describe the owner's offsets.
        device = mapping.device
        mapped_src = src.to(device=device, non_blocking=True) + (mapping.device_ptr - mapping.host_address)
        device_dst = dst.to(device=device, non_blocking=True)
        lengths = sizes.to(device=device, dtype=torch.int32, non_blocking=True)
        num_descriptors = src.numel()
        count = torch.full((1,), num_descriptors, dtype=torch.int32, device=device)
        result = offload.sparse_copy(mapped_src, device_dst, lengths, count, device)
        if result not in (None, 0):
            raise RuntimeError(f"MemFabric HiSparse page restore failed: {result}")


class AscendSharedHostHiSparseBackend(AscendHiSparseBackend):
    """Expose shared Host support during Core cache planning."""

    supports_shared_host_pool = True
