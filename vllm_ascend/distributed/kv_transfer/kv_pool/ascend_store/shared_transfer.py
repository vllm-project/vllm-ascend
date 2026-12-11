# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared layouts executed through the pool's existing layerwise send queue.

This owns no scheduler, model state, or RPC server. The existing connector
supplies step metadata and layer readiness; the existing backend owns transport.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from typing import Any

import torch
import vllm.envs as envs
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import (
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, get_group_layer_layouts, get_group_layout
from vllm_ascend.core.kv_cache_interface import is_circular_kv_cache_spec, requires_padded_page_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    DRAIN_QUEUED_SAVES_POLL_INTERVAL_S,
    DRAIN_QUEUED_SAVES_TIMEOUT_S,
    TransferCompletionUnknown,
    query_block_hits,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
    DEVICE_BUFFER_ALIGNMENT,
    BufferDescriptor,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import _WholeBlockKVTransferThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerRecvingThread,
    KVCacheStoreLayerSendingThread,
    submit_layer_load_window,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    StoreLayerLoadTask,
    StoreLayerTask,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import KeyMetadata, block_hash_to_str
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import (
    MemCacheAllocationError,
    MemcacheStoreLayoutIO,
    MooncakeStoreLayoutIO,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import (
    PoolObject,
    RequestStateLayout,
    SharedPoolLayout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_block_digest, transfers_mtp_cache
from vllm_ascend.distributed.kv_transfer.utils.utils import (
    collect_storage_merged_register_regions,
)
from vllm_ascend.utils import vllm_version_is

DEFAULT_MAX_IN_FLIGHT_SAVE_JOBS = 128
# Bound speculative recurrent-state probes included in the single-RTT lookup
# batch (32 boundaries = 4K tokens at 128-token alignment); deeper hits fall
# back to one bounded exact-range batch up to attn_upper.
_MOONCAKE_LOOKUP_STATE_PROBE_LIMIT = 32


def target_group_specs(group, draft_names=()):
    """Use runner-provided ownership to keep the target object schema stable."""
    return {
        name: item
        for name, item in get_group_layer_layouts(group).items()
        if not getattr(item, "is_draft", False) and name not in draft_names
    }


def shared_draft_names(cache_config, modules=None):
    """Resolve auxiliary indexer ownership from its declared main cache.

    Ascend MRV2 builds indexer specs before tagging ordinary attention specs
    as draft. Use the same main/indexer name relation as that runner instead
    of assuming the indexer flag is populated, or guessing from layer numbers.
    """
    from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec, AscendSFAIndexerCacheSpec

    all_specs = {
        name: spec for group in cache_config.kv_cache_groups for name, spec in get_group_layer_layouts(group).items()
    }
    draft = {name for name, spec in all_specs.items() if getattr(spec, "is_draft", False)}
    if modules:
        # Current Core keeps ownership on the layer config, which grouping drops.
        draft.update(name for name in all_specs if getattr(modules.get(name), "is_draft_layer", False))
    for name, spec in all_specs.items():
        if isinstance(spec, AscendSFAIndexerCacheSpec) or (
            isinstance(spec, MLAAttentionSpec) and getattr(spec, "tokens_per_state", 1) > 1
        ):
            suffix = ".indexer.k_cache"
        elif isinstance(spec, AscendIndexerKPoolTailSpec):
            suffix = ".indexer.tail_cache"
        else:
            continue
        if name.endswith(suffix):
            main_name = name.removesuffix(suffix) + ".attn"
            if main_name in draft:
                draft.add(name)
    return draft


def shared_pool_uses_layerwise(config):
    # Full graph replay does not execute the Python layer callbacks. Keep
    # pool I/O at the runner's step boundaries whenever graphs may run.
    extra = config.kv_transfer_config.kv_connector_extra_config
    return bool(extra.get("use_layerwise", False)) and config.model_config.enforce_eager


def is_mooncake_shared_pool(config) -> bool:
    """Return True when config selects AscendStoreConnector's async Mooncake shared pool."""
    kv_transfer = getattr(config, "kv_transfer_config", None)
    if kv_transfer is None:
        return False
    if getattr(kv_transfer, "kv_connector", None) == "LayerwisePoolConnector":
        return False
    extra = kv_transfer.kv_connector_extra_config or {}
    return (
        "store_tp_size" in extra
        and extra.get("backend", "mooncake").lower() == "mooncake"
        and not extra.get("use_layerwise", False)
        and extra.get("load_async", False) is True
    )


def maybe_enable_dense_mamba_retention(vllm_config, kv_cache_config) -> bool:
    """Ensure full Mamba decode pages emit boundary offloads when save_decode_cache is on.

    When ``prefix_cache_retention_interval`` is ``0`` (Core's default sparse
    retention), MambaManager keeps only semantic/prefill boundaries and drops
    full decode checkpoints. Enabling dense retention (``None``) when Mooncake
    shared-pool decode saving is active lets Core materialize and hand off
    every completed Mamba page boundary for Store publication.
    """
    if kv_cache_config is None or not is_mooncake_shared_pool(vllm_config):
        return False
    extra = vllm_config.kv_transfer_config.kv_connector_extra_config or {}
    if not extra.get("save_decode_cache", False):
        return False
    has_mamba = any(
        isinstance(spec, MambaSpec)
        for group in getattr(kv_cache_config, "kv_cache_groups", ())
        for spec in get_group_layer_layouts(group).values()
    )
    if not has_mamba:
        return False
    if getattr(kv_cache_config, "prefix_cache_retention_interval", None) == 0:
        kv_cache_config.prefix_cache_retention_interval = None
        return True
    return False


def _uses_target_hidden_states(speculative_config) -> bool:
    if speculative_config is None:
        return False
    if hasattr(speculative_config, "uses_target_hidden_states"):
        return bool(speculative_config.uses_target_hidden_states)
    use_eagle = getattr(speculative_config, "use_eagle", None)
    return bool(use_eagle()) if callable(use_eagle) else False


def _uses_native_lookahead_hashes(config) -> bool:
    return is_mooncake_shared_pool(config) and getattr(config, "num_hash_lookahead_tokens", 0) > 0


def _committed_mamba_spec_and_caches(
    spec: MambaSpec,
    tensors: tuple[torch.Tensor, ...],
) -> tuple[MambaSpec, tuple[torch.Tensor, ...]]:
    """Trim RecoverSSM verification records, keeping only committed (conv, recurrent) state."""
    if len(spec.shapes) <= 2:
        return spec, tensors
    if len(tensors) < 2:
        raise ValueError(f"RecoverSSM shared state requires at least 2 persistent tensors, got {len(tensors)}")
    trimmed = replace(spec, shapes=spec.shapes[:2], dtypes=spec.dtypes[:2])
    if not vllm_version_is("0.34.0") and not getattr(trimmed, "component_specs", ()):
        from vllm.model_executor.layers.mamba.mamba_utils import (
            create_conv_temporal_state_spec,
            is_conv_state_dim_first,
        )
        from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

        if trimmed.mamba_type == MambaAttentionBackendEnum.GDN_ATTN:
            conv, temporal = trimmed.shapes
            conv_dim = conv[0 if is_conv_state_dim_first() else 1]
            value = temporal[0] * temporal[1]
            rem = conv_dim - value
            if rem > 0 and rem % 2 == 0:
                trimmed = create_conv_temporal_state_spec(trimmed, {"q": rem // 2, "k": rem // 2, "v": value})
    return trimmed, tensors[:2]


def _head_ownership(specs, config, *, draft=False, draft_names=()):
    """Supply per-layer GQA ownership when upstream only describes local HND heads."""
    resolved = {}
    for name, spec in specs.items():
        if type(spec) is FullAttentionSpec and spec.max_tp_shards is None:
            model = config.model_config
            if (
                draft or getattr(spec, "is_draft", False) or name in draft_names
            ) and config.speculative_config is not None:
                model = config.speculative_config.draft_model_config or model
            arch = getattr(model, "model_arch_config", None)
            if arch is not None:
                if arch.per_layer_overrides is not None:
                    from vllm.model_executor.models.utils import extract_layer_index

                    arch = arch[extract_layer_index(name)]
                total = arch.total_num_kv_heads
                tp = config.parallel_config.tensor_parallel_size
                if total < 1 or max(tp, total) % min(tp, total) or max(1, total // tp) != spec.num_kv_heads:
                    raise ValueError(f"{name}: model KV head ownership disagrees with the local HND spec")
                # The field is inherited from vLLM's AttentionSpec, whose
                # dataclass fields mypy cannot see with --follow-imports=skip.
                spec = replace(spec, max_tp_shards=total)  # type: ignore[call-arg]
            elif spec.num_kv_heads == 1 and config.parallel_config.tensor_parallel_size > 1:
                raise ValueError(f"{name}: a single local HND head needs its global head count or max_tp_shards")
        resolved[name] = spec
    return resolved


def validate_shared_pool(config, cache_config, *, worker=True):
    """Reject unsupported contracts before constructing native clients."""
    extra = config.kv_transfer_config.kv_connector_extra_config
    store_tp = extra["store_tp_size"]
    tp = config.parallel_config.tensor_parallel_size
    if type(store_tp) is not int or store_tp < tp or store_tp % tp:
        raise ValueError("store_tp_size must be a positive multiple of local TP")
    if (
        getattr(config.kv_transfer_config, "kv_connector", None) == "LayerwisePoolConnector"
        and config.kv_transfer_config.kv_role == "kv_producer"
        and store_tp != tp
    ):
        raise ValueError("Pool PD producers require store_tp_size equal to producer TP")
    if not isinstance(extra.get("cache_prefix"), str) or not extra["cache_prefix"]:
        raise ValueError("Shared pool requires an explicit cache_prefix for model weights/epoch")
    if cache_config is None or not cache_config.kv_cache_groups:
        raise ValueError("Shared pool requires the actual cache configuration")
    p = config.parallel_config
    if any(
        size != 1
        for size in (p.pipeline_parallel_size, p.prefill_context_parallel_size, p.decode_context_parallel_size)
    ):
        raise ValueError("Shared pool currently requires PP=PCP=DCP=1")
    connector = getattr(config.kv_transfer_config, "kv_connector", None)
    backend = extra.get("backend", "mooncake").lower()
    if connector == "LayerwisePoolConnector" or backend == "memcache":
        if backend != "memcache" or extra.get("load_async", False):
            raise ValueError("Shared pool currently requires MemCache with synchronous reads")
    elif backend == "mooncake":
        if extra.get("use_layerwise", False):
            raise ValueError("Mooncake shared pool does not support use_layerwise=True")
        if extra.get("load_async", False) is not True:
            raise ValueError("Mooncake shared pool requires load_async=True")
        max_jobs = extra.get("max_in_flight_save_jobs", DEFAULT_MAX_IN_FLIGHT_SAVE_JOBS)
        if isinstance(max_jobs, bool) or not isinstance(max_jobs, int) or max_jobs < 1:
            raise ValueError("max_in_flight_save_jobs must be a positive integer")
        cache_cfg = getattr(config, "cache_config", None)
        if getattr(cache_cfg, "use_replayssm", False) and not getattr(cache_cfg, "use_kda_recoverssm", False):
            raise ValueError("Mooncake shared pool does not support ReplaySSM ring trackers")
        # Ascend's attention backend still allocates HND shapes strictly from
        # envs.VLLM_KV_CACHE_LAYOUT, so fail fast before model load if unset.
        if not config.model_config.use_mla and envs.VLLM_KV_CACHE_LAYOUT not in ("HND", "LBHNC"):
            raise ValueError(
                "Shared pool for non-MLA models requires Ascend HND KV cache layout (export VLLM_KV_CACHE_LAYOUT=HND)"
            )
        speculative_cfg = getattr(config, "speculative_config", None)
        if _uses_target_hidden_states(speculative_cfg) and getattr(config, "num_hash_lookahead_tokens", 0) <= 0:
            raise ValueError("Mooncake shared pool with MTP/EAGLE requires num_hash_lookahead_tokens > 0")
        kv_role = config.kv_transfer_config.kv_role
        enable_lookup = extra.get("enable_lookup", kv_role != "kv_consumer")
        if (
            vllm_version_is("0.34.0")
            and kv_role == "kv_producer"
            and enable_lookup
            and getattr(config, "max_concurrent_batches", 1) > 1
        ):
            raise ValueError(
                "Mooncake shared pool kv_producer with lookup on vLLM 0.34.0 requires max_concurrent_batches == 1"
            )
    else:
        raise ValueError(f"Unsupported shared pool backend: {backend!r}")
    if extra.get("discard_partial_chunks", True) is not True:
        raise ValueError("Shared pool currently publishes complete cache blocks only")
    if config.kv_events_config and config.kv_events_config.enable_kv_cache_events:
        raise ValueError("Shared pool KV events are not implemented")
    if extra.get("layerwise_num_shared_buffers", 0) or extra.get("layerwise_prefetch_layers", 0):
        raise ValueError("Shared pool buffer reuse requires separate lifetime validation")
    if not worker:
        # Per-owner validation belongs to the worker, before registration.
        # The scheduler must subsequently obtain its registered group manifest.
        return
    modules = getattr(getattr(config, "compilation_config", None), "static_forward_context", {})
    draft_names = shared_draft_names(cache_config, modules)
    speculative = getattr(config, "speculative_config", None)
    if _uses_target_hidden_states(speculative):
        if (
            not draft_names
            or not any(target_group_specs(group, draft_names) for group in cache_config.kv_cache_groups)
            or any(
                not hasattr(spec, "is_draft")
                and not hasattr(modules.get(name), "is_draft_layer")
                and name not in draft_names
                for group in cache_config.kv_cache_groups
                for name, spec in get_group_layer_layouts(group).items()
            )
        ):
            raise ValueError("Shared pool MTP requires explicit target and draft cache ownership from the runner")
    include_draft_specs = transfers_mtp_cache(config) or _uses_native_lookahead_hashes(config)
    for group in cache_config.kv_cache_groups:
        if getattr(group, "host_resident", False):
            raise ValueError("Shared pool does not yet support host-resident cache groups")
        specs = get_group_layer_layouts(group) if include_draft_specs else target_group_specs(group, draft_names)
        for item in specs.values():
            if is_circular_kv_cache_spec(item):
                # Only PD restores these request-lifetime pages. Ordinary
                # pooling leaves them to the model's aligned-prefix replay.
                continue
            if isinstance(item, MambaSpec):
                if item.mamba_cache_mode != "align":
                    raise ValueError(
                        "Shared state requires aligned committed conv/recurrent checkpoints; "
                        "start vLLM with --enable-prefix-caching (mamba_cache_mode='align')"
                    )
                use_kda_recoverssm = getattr(getattr(config, "cache_config", None), "use_kda_recoverssm", False) is True
                if len(item.shapes) != 2 and not (
                    backend == "mooncake"
                    and use_kda_recoverssm
                    and len(item.shapes) > 2
                    and getattr(item, "num_speculative_blocks", 0) == 0
                ):
                    raise ValueError(
                        "Shared state requires aligned committed conv/recurrent checkpoints; "
                        "start vLLM with --enable-prefix-caching (mamba_cache_mode='align')"
                    )
                continue
            if isinstance(item, MLAAttentionSpec):
                ratio = item.tokens_per_state
                if item.num_kv_heads != 1 or ratio < 1 or int(ratio) != ratio or item.block_size % ratio:
                    raise ValueError("Shared MLA requires one replicated KV head with integral aligned compression")
                continue
            # Both MHA and GQA use FullAttentionSpec. GDN byte layouts are
            # supported by SharedPoolLayout, but need checkpoint handoff first.
            if type(item) is not FullAttentionSpec:
                raise ValueError("Shared pool has no component adapter for this cache spec")
            if item.non_causal or item.sliding_window is not None or item.attention_chunk_size is not None:
                raise ValueError("Shared pool currently requires causal full-context attention")
            if item.tokens_per_state != 1 or item.num_heads != item.num_kv_heads:
                raise ValueError("Compressed/special head-slot content needs an explicit adapter")
            expected = (item.head_size + item.head_size_v) * torch.empty((), dtype=item.dtype).element_size()
            if item.kv_quant_mode != KVQuantMode.NONE or item.state_content_size_bytes != expected:
                raise ValueError("Quantized/split-scale shared content needs an explicit adapter")


@dataclass(frozen=True)
class _SharedSlot:
    index: int
    base: int
    stride: int
    blocks: int
    group: int

    def contains(self, block, address, size):
        start = self.base + block * self.stride
        return 0 < block < self.blocks and start <= address < address + size <= start + self.stride


def _certified_shared_slots(config, caches):
    # The padded shared-slot allocator gives different cache groups views of
    # the same numbered physical pages. The scheduler allocates those IDs from
    # one BlockPool. Verify the runtime views still use that exact geometry.
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import KV_CACHE_BUFFER_ALIGNMENT, as_kv_cache_tensors

    owner_groups = {name: gid for gid, group in enumerate(config.kv_cache_groups) for name in group.layer_names}
    slots: dict[str, _SharedSlot] = {}
    for index, descriptor in enumerate(getattr(config, "kv_cache_tensors", ())):
        names = descriptor.layers
        groups = {owner_groups.get(name) for name in names}
        stride, blocks = descriptor.block_stride, config.num_blocks
        if (
            len(names) < 2
            or len(groups) != len(names)
            or None in groups
            or not all(name in caches for name in names)
            or descriptor.layer_stride != 0
            or descriptor.offset != 0
            or stride <= 0
            or blocks <= 0
            or descriptor.size != stride * blocks
        ):
            continue
        parts = [tuple(tensor for tensor in as_kv_cache_tensors(caches[name]) if tensor.numel()) for name in names]
        if not all(parts):
            continue
        tensors = [tensor for owner in parts for tensor in owner]
        storages = {(tensor.untyped_storage().data_ptr(), tensor.untyped_storage().nbytes()) for tensor in tensors}
        if len(storages) != 1:
            continue
        ((storage, storage_bytes),) = storages
        base = (storage + KV_CACHE_BUFFER_ALIGNMENT - 1) // KV_CACHE_BUFFER_ALIGNMENT * KV_CACHE_BUFFER_ALIGNMENT
        if base + descriptor.size > storage + storage_bytes:
            continue
        if all(_uses_slot_pages(tensor, base, stride, blocks) for tensor in tensors):
            slots.update((name, _SharedSlot(index, base, stride, blocks, owner_groups[name])) for name in names)
    return slots


def _uses_slot_pages(tensor, base, page_stride, blocks):
    if tensor.ndim < 1 or tensor.shape[0] % blocks or any(stride < 0 for stride in tensor.stride()):
        return False
    rows_per_page = tensor.shape[0] // blocks
    itemsize = tensor.element_size()
    span = 1 + sum(
        (length - 1) * stride
        for length, stride in zip((rows_per_page, *tensor.shape[1:]), tensor.stride(), strict=True)
    )
    start = tensor.data_ptr() - base
    return (
        tensor.stride(0) * rows_per_page * itemsize == page_stride
        and 0 <= start < start + span * itemsize <= page_stride
    )


def _exclusive_group_blocks(requests):
    owners: dict[int, int] = {}
    for request in requests:
        for gid, blocks in enumerate(request.block_ids_by_group):
            for block in blocks:
                if block > 0 and owners.setdefault(block, gid) != gid:
                    return False
    return True


def _disjoint_buffer_owners(caches, shared_slots=None):
    # Include stride gaps in the byte span. A conservative fallback keeps
    # shared or reused cache buffers on their existing per-layer copy path.
    intervals = []
    shared_slots = shared_slots or {}
    for owner, value in caches.items():
        tensors = (value,) if isinstance(value, torch.Tensor) else value
        for tensor in tensors:
            if not tensor.numel():
                continue
            start = tensor.data_ptr()
            strides = tensor.stride()
            if not start or any(stride < 0 for stride in strides):
                return set()
            width = 1 + sum((count - 1) * stride for count, stride in zip(tensor.shape, strides, strict=True))
            intervals.append((start, start + width * tensor.element_size(), owner))
    intervals.sort()
    overlapping: set[str] = set()
    for i, (_, stop, owner) in enumerate(intervals):
        for j in range(i + 1, len(intervals)):
            start, _, other = intervals[j]
            if start >= stop:
                break
            owner_slot, other_slot = shared_slots.get(owner), shared_slots.get(other)
            proven = owner_slot is not None and other_slot is not None and owner_slot.index == other_slot.index
            if owner != other and not proven:
                overlapping.update((owner, other))
    return {owner for _, _, owner in intervals} - overlapping


@dataclass(frozen=True)
class _MooncakeSaveJob:
    event: Any | None
    req_id: str
    event_id: int | None
    plans: tuple[PoolObject, ...]


@dataclass(frozen=True)
class _MooncakeLoadJob:
    attempt_id: int
    event: Any | None
    req_id: str
    plans: tuple[PoolObject, ...]


class _MooncakeSharedTransferThread(_WholeBlockKVTransferThread):
    """Base async thread for Mooncake SharedPoolTransfer with bounded drain."""

    def __init__(self, m_store, io: MooncakeStoreLayoutIO, tp_rank: int, name: str):
        super().__init__(
            m_store=m_store,
            token_database=None,  # type: ignore[arg-type]
            block_size=0,
            tp_rank=tp_rank,
            dcp_size=1,
            ready_event=threading.Event(),
            name=name,
        )
        self.io = io

    def raise_if_failed(self) -> None:
        if self._fatal_error is not None:
            if isinstance(self._fatal_error, TransferCompletionUnknown):
                raise self._fatal_error
            raise RuntimeError(f"{self.name} failed during asynchronous transfer") from self._fatal_error

    def drain_with_timeout(self, timeout: float = DRAIN_QUEUED_SAVES_TIMEOUT_S) -> None:
        self.raise_if_failed()
        deadline = time.monotonic() + timeout
        pending = self.request_queue
        poll_s = min(0.1, DRAIN_QUEUED_SAVES_POLL_INTERVAL_S)
        with pending.all_tasks_done:
            while pending.unfinished_tasks and self._fatal_error is None:
                if not self.is_alive():
                    self.m_store._completion_unknown = True
                    raise TransferCompletionUnknown(
                        f"{self.name} stopped with {pending.unfinished_tasks} pending tasks"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.m_store._completion_unknown = True
                    raise TransferCompletionUnknown(
                        f"{self.name} timed out after {timeout:.1f}s with {pending.unfinished_tasks} pending tasks"
                    )
                pending.all_tasks_done.wait(timeout=min(poll_s, remaining))
        self.raise_if_failed()


class _SharedMooncakeSendThread(_MooncakeSharedTransferThread):
    def __init__(self, m_store, io: MooncakeStoreLayoutIO, tp_rank: int):
        super().__init__(m_store, io, tp_rank, name="SharedMooncakeSendThread")
        self._completed_lock = threading.Lock()
        self._completed_events: dict[int, int] = {}

    def _handle_request(self, job: _MooncakeSaveJob) -> None:
        try:
            if job.event is not None:
                job.event.synchronize()
            succeeded, total = self.io.put_objects(job.plans)
            if job.event_id is not None:
                with self._completed_lock:
                    self._completed_events[job.event_id] = 1
            logger.debug("Ascend shared Mooncake PUT req=%s objects=%d/%d", job.req_id, succeeded, total)
        finally:
            self.request_queue.task_done()

    def pop_completed_events(self) -> dict[int, int]:
        with self._completed_lock:
            done = dict(self._completed_events)
            self._completed_events.clear()
        return done


class _SharedMooncakeRecvThread(_MooncakeSharedTransferThread):
    def __init__(self, m_store, io: MooncakeStoreLayoutIO, tp_rank: int, *, record_operation=None):
        super().__init__(m_store, io, tp_rank, name="SharedMooncakeRecvThread")
        self._record_operation = record_operation
        self._done_lock = threading.Lock()
        self._next_attempt_id = 0
        self._active_attempts: dict[str, int] = {}
        self._done_attempts: dict[str, tuple[int, bool]] = {}

    def register_attempt(self, req_id: str) -> int:
        with self._done_lock:
            self._next_attempt_id += 1
            attempt_id = self._next_attempt_id
            self._active_attempts[req_id] = attempt_id
            self._done_attempts.pop(req_id, None)
            return attempt_id

    def cancel_attempt(self, req_id: str) -> None:
        with self._done_lock:
            self._active_attempts.pop(req_id, None)
            self._done_attempts.pop(req_id, None)

    def _handle_request(self, job: _MooncakeLoadJob) -> None:
        try:
            if job.event is not None:
                job.event.synchronize()
            t0 = time.perf_counter()
            failed_keys, bytes_read = self.io.get_objects(job.plans)
            duration_s = time.perf_counter() - t0
            if self._record_operation is not None:
                self._record_operation("load_get", duration_s, len(job.plans))
            failed = bool(failed_keys)
            with self._done_lock:
                if self._active_attempts.get(job.req_id) == job.attempt_id:
                    self._done_attempts[job.req_id] = (job.attempt_id, failed)
            logger.debug(
                "Ascend shared Mooncake GET req=%s attempt=%d objects=%d bytes=%d failed=%d",
                job.req_id,
                job.attempt_id,
                len(job.plans),
                bytes_read,
                len(failed_keys),
            )
        finally:
            self.request_queue.task_done()

    def get_and_clear_receive_results(self) -> tuple[set[str], set[str]]:
        done_recving: set[str] = set()
        failed_recving: set[str] = set()
        with self._done_lock:
            for req_id, (attempt_id, failed) in list(self._done_attempts.items()):
                if self._active_attempts.get(req_id) == attempt_id:
                    done_recving.add(req_id)
                    if failed:
                        failed_recving.add(req_id)
                    self._active_attempts.pop(req_id, None)
                self._done_attempts.pop(req_id, None)
        return done_recving, failed_recving


class SharedPoolTransfer:
    def __init__(self, worker):
        self.worker = worker
        extra = worker.vllm_config.kv_transfer_config.kv_connector_extra_config
        self._is_mooncake = is_mooncake_shared_pool(worker.vllm_config)
        self._closing = False
        self._partial_hits = False
        self._pending_mooncake_saves: list[tuple[Any, tuple[PoolObject, ...]]] = []
        self._send_thread: _SharedMooncakeSendThread | None = None
        self._recv_thread: _SharedMooncakeRecvThread | None = None
        self._completed_events_lock = threading.Lock()
        self.layerwise = shared_pool_uses_layerwise(worker.vllm_config)
        if self._is_mooncake:
            self.io: Any = MooncakeStoreLayoutIO(worker.m_store, tp_rank=worker.tp_rank)
        else:
            self.io = MemcacheStoreLayoutIO(worker.m_store, int(extra.get("store_lease_ttl_ms", 600000)))
        self._coalesce_prefix_reads = (
            extra.get("coalesce_prefix_reads", False)
            and self.layerwise
            and worker.vllm_config.kv_transfer_config.kv_role == "kv_producer"
        )
        self.layouts = {}
        self.draft_layouts = {}
        self.request_states = {}
        self.draft_request_states = {}
        self.regions = {}
        self.saves = []
        self.loads = []
        self.step = None
        self.completed_events = {}
        self.layer_bundles = {}
        self._executing_owner = None
        self._registered = False
        self._sender = None
        self._prefetch_enabled = (
            extra.get("shared_pool_prefetch", False)
            and self.layerwise
            and worker.vllm_config.kv_transfer_config.kv_role == "kv_producer"
        )
        self._prefetch_groups: tuple[frozenset[str], ...] = ()
        self._prefetch_depth = 2
        self._prefetch_order: tuple[frozenset[str], ...] = ()
        self._prefetch_position = {}
        self._prefetch_work: tuple[tuple[frozenset[str], frozenset[str]], ...] = ()
        self._prefetch_next = 0
        self._prefetch_tasks: tuple[StoreLayerLoadTask, ...] = ()
        self._prefetch_sync = set()
        self._prefetch_pending = set()
        self._prefetch_shared_slots: dict[str, _SharedSlot] = {}
        self._receiver: KVCacheStoreLayerRecvingThread | None = None
        self._prefetch_events = {}
        self._prefetch_copy_lock = threading.Lock()
        self._lookup_executor = None
        if (
            extra.get("parallel_prefix_group_lookup", False)
            and worker.vllm_config.kv_transfer_config.kv_role == "kv_producer"
        ):
            self._lookup_executor = ThreadPoolExecutor(
                max_workers=2, initializer=worker.m_store.set_device, thread_name_prefix="pool-lookup"
            )

    @property
    def uses_async_load(self) -> bool:
        return self._is_mooncake

    def register(self, caches):
        worker = self.worker
        config = worker.kv_cache_config
        modules = getattr(getattr(worker.vllm_config, "compilation_config", None), "static_forward_context", {})
        draft_names = shared_draft_names(config, modules)
        if self._is_mooncake:
            native_lookahead = _uses_native_lookahead_hashes(worker.vllm_config)
            cacheable_block_sizes = [
                get_group_layout(group).block_size
                for group in config.kv_cache_groups
                if not getattr(group, "host_resident", False)
                and not all(is_circular_kv_cache_spec(spec) for spec in get_group_layer_layouts(group).values())
            ]
            lcm_block_size = math.lcm(*cacheable_block_sizes) if cacheable_block_sizes else worker.hash_block_size
            align_tokens = getattr(config, "cache_hit_alignment_tokens", worker.hash_block_size)
            self._partial_hits = align_tokens is not None and align_tokens < lcm_block_size
            all_tensors: list[torch.Tensor] = []
            for gid, group in enumerate(config.kv_cache_groups):
                group_specs = (
                    get_group_layer_layouts(group) if native_lookahead else target_group_specs(group, draft_names)
                )
                if not group_specs:
                    continue
                group_block_size = get_group_layout(group).block_size
                is_state = all(isinstance(spec, MambaSpec) for spec in group_specs.values())
                is_circular = all(is_circular_kv_cache_spec(spec) for spec in group_specs.values())
                chunk_aligned_states = all(
                    (ratio := getattr(spec, "tokens_per_state", 1)) >= 1
                    and int(ratio) == ratio
                    and worker.hash_block_size % int(ratio) == 0
                    for spec in group_specs.values()
                )
                chunk_size = (
                    worker.hash_block_size
                    if (
                        self._partial_hits
                        and not is_state
                        and not is_circular
                        and chunk_aligned_states
                        and group_block_size % worker.hash_block_size == 0
                    )
                    else group_block_size
                )
                self._register_group(
                    gid,
                    chunk_size,
                    group_specs,
                    caches,
                    self.layouts,
                    self.request_states,
                    draft_names=draft_names if native_lookahead else (),
                    collect_tensors=all_tensors,
                )
            alignment = DEVICE_BUFFER_ALIGNMENT if all_tensors and all_tensors[0].device.type == "npu" else None
            merged = collect_storage_merged_register_regions({"caches": all_tensors}, alignment=alignment)
            if not merged.ptrs:
                raise ValueError("Mooncake shared pool found no cache tensors to register")
            worker.m_store.register_buffer_checked(merged.ptrs, merged.lengths)
            self.regions = dict(zip(merged.ptrs, merged.lengths))
            self._start_mooncake_threads()
            self._registered = True
            return

        mtp_cache = transfers_mtp_cache(worker.vllm_config)
        for gid, group in enumerate(config.kv_cache_groups):
            target = target_group_specs(group, draft_names)
            self._register_group(
                gid, get_group_layout(group).block_size, target, caches, self.layouts, self.request_states
            )
            if mtp_cache:
                draft = {name: spec for name, spec in get_group_layer_layouts(group).items() if name in draft_names}
                self._register_group(
                    gid,
                    get_group_layout(group).block_size,
                    draft,
                    caches,
                    self.draft_layouts,
                    self.draft_request_states,
                    draft=True,
                )
        worker.m_store.register_buffer(
            [BufferDescriptor(address=address, size_bytes=size) for address, size in self.regions.items()]
        )
        if self._coalesce_prefix_reads:
            self.io.set_coalesced_read_regions(self.regions)
        layouts = [layout for _, layout, _ in self.prefix_layouts()] + [
            layout for _, layout in self.request_state_layouts()
        ]
        if any(layout.replicated for layout in layouts):
            from vllm_ascend.core.kv_cache_placement import build_layer_cache_bundles

            specs = {name: spec for layout in layouts for name, spec in layout.specs.items()}
            self.layer_bundles = build_layer_cache_bundles(specs)
        if self._prefetch_enabled:
            from vllm_ascend.core.kv_cache_placement import build_layer_cache_bundles

            specs = {name: spec for layout in layouts for name, spec in layout.specs.items()}
            bundles = build_layer_cache_bundles(specs, draft_names & specs.keys())
            if requires_padded_page_layout(
                spec for group in config.kv_cache_groups for spec in get_group_layer_layouts(group).values()
            ):
                self._prefetch_shared_slots = _certified_shared_slots(config, caches)
            disjoint = _disjoint_buffer_owners(caches, self._prefetch_shared_slots)
            self._prefetch_order = tuple(frozenset(owners) for owners in bundles.values())
            self._prefetch_groups = tuple(bundle for bundle in self._prefetch_order if disjoint.issuperset(bundle))
            if self._prefetch_groups:
                logger.info(
                    "Shared pool P prefix prefetch enabled for %d/%d layer groups (validated shared-slot owners=%d)"
                    " with %d layers of lookahead",
                    len(self._prefetch_groups),
                    len(bundles),
                    len(self._prefetch_shared_slots),
                    self._prefetch_depth,
                )
            else:
                logger.info("Shared pool P prefix prefetch disabled for overlapping cache buffers")
        self._registered = True

    def _start_mooncake_threads(self) -> None:
        worker = self.worker
        threads: list[_MooncakeSharedTransferThread] = []
        if worker.can_put and self._send_thread is None:
            self._send_thread = _SharedMooncakeSendThread(worker.m_store, self.io, worker.tp_rank)
            threads.append(self._send_thread)
        kv_transfer = worker.vllm_config.kv_transfer_config
        extra = kv_transfer.kv_connector_extra_config or {}
        kv_role = getattr(worker, "kv_role", kv_transfer.kv_role)
        enable_lookup = extra.get("enable_lookup", kv_role != "kv_consumer")
        if enable_lookup and self._recv_thread is None:
            record_op = getattr(worker, "_record_kv_connector_operation", None)
            if record_op is None:
                kv_stats = getattr(worker, "_kv_stats", None)
                record_op = getattr(kv_stats, "record_operation", None)
            self._recv_thread = _SharedMooncakeRecvThread(
                worker.m_store, self.io, worker.tp_rank, record_operation=record_op
            )
            threads.append(self._recv_thread)
        started: list[_MooncakeSharedTransferThread] = []
        try:
            for thread in threads:
                thread.start()
                started.append(thread)
            deadline = time.monotonic() + DRAIN_QUEUED_SAVES_TIMEOUT_S
            for thread in started:
                while not thread.ready_event.wait(timeout=0.1):
                    if not thread.is_alive():
                        thread.raise_if_failed()
                        raise RuntimeError(f"{thread.name} exited before signaling ready")
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"{thread.name} timed out waiting for ready_event")
                thread.raise_if_failed()
        except Exception:
            for thread in started:
                try:
                    thread.stop()
                    thread.join(timeout=2.0)
                except Exception:
                    pass
            if self._send_thread in started:
                self._send_thread = None
            if self._recv_thread in started:
                self._recv_thread = None
            raise

    def _register_group(
        self,
        gid,
        chunk_size,
        specs,
        caches,
        layouts,
        request_states,
        *,
        draft=False,
        draft_names=(),
        collect_tensors: list[torch.Tensor] | None = None,
    ):
        if not specs:
            return
        worker = self.worker
        config = worker.kv_cache_config
        extra = worker.vllm_config.kv_transfer_config.kv_connector_extra_config
        tensors = {}
        bound_specs = {}
        use_kda_recoverssm = (
            self._is_mooncake
            and getattr(getattr(worker.vllm_config, "cache_config", None), "use_kda_recoverssm", False) is True
        )
        for name, spec in specs.items():
            value = caches[name]
            # Some runners return stacked (K,V), others expose two views.
            entries = (
                tuple(value.unbind(0))
                if isinstance(value, torch.Tensor) and value.ndim == 5 and value.shape[0] == 2
                else worker._as_cache_tuple(value)
            )
            if use_kda_recoverssm and isinstance(spec, MambaSpec) and len(spec.shapes) > 2:
                spec, entries = _committed_mamba_spec_and_caches(spec, entries)
            tensors[name] = entries
            bound_specs[name] = spec
        identity = KeyMetadata(worker.model_name, worker.tp_rank, 0, 0, gid)
        if all(is_circular_kv_cache_spec(item) for item in bound_specs.values()):
            request_states[gid] = RequestStateLayout(
                identity, bound_specs, tensors, config.num_blocks, extra["cache_prefix"], worker.tp_rank
            )
        else:
            layout = SharedPoolLayout(
                identity,
                _head_ownership(bound_specs, worker.vllm_config, draft=draft, draft_names=draft_names),
                local_tp=worker.tp_size,
                store_tp=extra["store_tp_size"],
                rank=worker.tp_rank,
                chunk_size=chunk_size,
                hash_block_size=worker.hash_block_size,
                cache_prefix=extra["cache_prefix"],
            )
            layout.register(tensors, config.num_blocks)
            layouts[gid] = layout
        for entries in tensors.values():
            for tensor in entries:
                if collect_tensors is not None:
                    collect_tensors.append(tensor)
                else:
                    storage = tensor.untyped_storage()
                    self.regions[storage.data_ptr()] = storage.nbytes()

    def prefix_layouts(self):
        for gid, layout in self.layouts.items():
            yield gid, layout, False
        for gid, layout in self.draft_layouts.items():
            yield gid, layout, True

    def request_state_layouts(self):
        yield from self.request_states.items()
        yield from self.draft_request_states.items()

    def describe_groups(self):
        if not self._registered:
            raise RuntimeError("Shared pool caches have not been registered")
        prefix_groups = set(self.layouts) | set(self.draft_layouts)
        state_groups = set(self.request_states) | set(self.draft_request_states)
        families = [(draft, gid, layout.family) for gid, layout, draft in self.prefix_layouts()]
        for draft, states in ((False, self.request_states), (True, self.draft_request_states)):
            families.extend((draft, gid, layout.metadata.cache_family) for gid, layout in states.items())
        return {
            "version": 1,
            "handoff_schema": hashlib.sha256(repr(sorted(families)).encode()).hexdigest(),
            "group_count": len(self.worker.kv_cache_config.kv_cache_groups),
            "target_groups": sorted(prefix_groups | state_groups),
            "prefix_groups": sorted(prefix_groups),
            "stateful": bool(state_groups)
            or any(
                isinstance(spec, MambaSpec) or getattr(spec, "tokens_per_state", 1) != 1
                for _, layout, _ in self.prefix_layouts()
                for spec in layout.specs.values()
            ),
        }

    @staticmethod
    def _resolve_mooncake_chunk(request, layout, block: int, end: int, *, allow_null: bool = False) -> str | None:
        if block == NULL_BLOCK_ID or block < 0:
            if allow_null:
                return None
            kind = "state" if layout.state else "full-attention"
            raise ValueError(f"Shared {kind} object cannot reference a null block")
        hash_index = end // layout.hash_block_size - 1
        if hash_index < 0 or hash_index >= len(request.block_hashes):
            raise ValueError("Shared object has no committed prefix hash")
        return block_hash_to_str(request.block_hashes[hash_index])

    def _chunks(self, request, *, writing):
        load = request.load_spec
        if self._is_mooncake:
            for gid, layout, _ in self.prefix_layouts():
                if writing and layout.replicated and layout.writer_rank != 0:
                    continue
                block_size = layout.block_size
                if writing:
                    if layout.state:
                        checkpoints = {
                            put.num_tokens: put.block_id
                            for put in request.boundary_puts or ()
                            if put.group_id == gid
                            and put.num_tokens > 0
                            and put.num_tokens % layout.hash_block_size == 0
                        }
                        for end in sorted(checkpoints):
                            block = checkpoints[end]
                            digest = self._resolve_mooncake_chunk(request, layout, block, end, allow_null=True)
                            if digest is None:
                                continue
                            start = (end - 1) // layout.chunk_size * layout.chunk_size
                            yield layout, start, block, digest
                        continue

                    emitted: dict[int, int] = {}
                    if request.token_len_chunk > 0 and request.save_end_token > request.save_start_token:
                        first = cdiv(request.save_start_token, layout.chunk_size)
                        if request.published_prompt_end:
                            first = max(first, request.published_prompt_end // layout.chunk_size)
                        last = request.save_end_token // layout.chunk_size
                        blocks = request.block_ids_by_group[gid]
                        for index in range(first, last):
                            start = index * layout.chunk_size
                            block_idx = start // block_size
                            if block_idx >= len(blocks):
                                raise ValueError("Shared object has no allocated block")
                            emitted[start] = blocks[block_idx]
                    for put in request.boundary_puts or ():
                        if put.group_id != gid or put.num_tokens <= 0:
                            continue
                        end_aligned = put.num_tokens // layout.chunk_size * layout.chunk_size
                        if end_aligned <= 0:
                            continue
                        put_block_idx = (put.num_tokens - 1) // block_size
                        put_start = put_block_idx * block_size
                        for start in range(put_start, end_aligned, layout.chunk_size):
                            emitted.setdefault(start, put.block_id)
                    for start in sorted(emitted):
                        block = emitted[start]
                        digest = self._resolve_mooncake_chunk(request, layout, block, start + layout.chunk_size)
                        assert digest is not None
                        yield layout, start, block, digest
                    continue

                # writing=False (Mooncake GET)
                assert load is not None
                blocks = request.block_ids_by_group[gid]
                if layout.state:
                    end = load.kvpool_cached_tokens
                    if end <= 0 or end % layout.hash_block_size != 0:
                        raise ValueError("Shared state GET requires a positive hash-aligned endpoint")
                    block_idx = (end - 1) // block_size
                    if block_idx >= len(blocks):
                        raise ValueError("Shared object has no allocated block")
                    block = blocks[block_idx]
                    digest = self._resolve_mooncake_chunk(request, layout, block, end)
                    assert digest is not None
                    yield layout, block_idx * layout.chunk_size, block, digest
                    continue

                if load.kvpool_cached_tokens % layout.chunk_size != 0:
                    raise ValueError(
                        f"Mooncake shared GET endpoint {load.kvpool_cached_tokens} "
                        f"is not aligned to chunk_size={layout.chunk_size}"
                    )
                first = load.vllm_cached_tokens // layout.chunk_size
                last = load.kvpool_cached_tokens // layout.chunk_size
                for index in range(first, last):
                    start = index * layout.chunk_size
                    block_idx = start // block_size
                    if block_idx >= len(blocks):
                        raise ValueError("Shared object has no allocated block")
                    block = blocks[block_idx]
                    digest = self._resolve_mooncake_chunk(request, layout, block, start + layout.chunk_size)
                    assert digest is not None
                    yield layout, start, block, digest
            return

        for gid, layout, draft in self.prefix_layouts():
            if writing and layout.replicated and layout.writer_rank != 0:
                continue
            length = request.save_end_token if writing else load.kvpool_cached_tokens
            start = request.save_start_token if writing else load.vllm_cached_tokens
            # A last-token recompute still requires restoring its complete
            # immutable source block. Local APC blocks preceding it are skipped.
            first = math.ceil(start / layout.chunk_size) if writing else start // layout.chunk_size
            if writing and request.published_prompt_end:
                # D may publish newly completed pages. A private terminal
                # draft page already received from P has no verified suffix.
                first = max(first, request.published_prompt_end // layout.chunk_size)
            last = length // layout.chunk_size if writing else math.ceil(length / layout.chunk_size)
            # Core can move an aligned checkpoint off the request's live page
            # during CoW and report it in a later, boundary-only save.
            checkpoints = (
                {
                    put.num_tokens // layout.chunk_size - 1: put.block_id
                    for put in request.boundary_puts or ()
                    if put.group_id == gid and put.num_tokens > 0 and put.num_tokens % layout.chunk_size == 0
                }
                if writing and layout.state
                else {}
            )
            if first >= last and not checkpoints:
                continue
            if layout.state and not writing:
                # A recurrent checkpoint replaces all earlier states. Loading
                # historical checkpoints is unnecessary and their allocator
                # slots may already be null in align mode.
                first = max(first, last - 1)
            indices = range(first, last)
            for index in sorted(set(indices).union(checkpoints)) if checkpoints else indices:
                end = (index + 1) * layout.chunk_size
                hash_index = end // layout.hash_block_size - 1
                block = checkpoints.get(index)
                if block is None:
                    blocks = request.block_ids_by_group[gid]
                    if index >= len(blocks):
                        raise ValueError("Shared object has no allocated block")
                    block = blocks[index]
                if hash_index >= len(request.block_hashes):
                    raise ValueError("Shared object has no committed prefix hash")
                if block <= 0:
                    if layout.state and writing and block == 0:
                        # Align mode retains only materialized checkpoints.
                        # A null historical slot must never be published using
                        # the bytes of the current live state.
                        continue
                    raise ValueError("Shared full-attention object cannot reference a null block")
                if draft:
                    digest = draft_block_digest(request.block_hashes, hash_index, request.draft_key_suffixes)
                    if digest is None:
                        if writing:
                            continue  # The terminal block can only be published by PD.
                        raise ValueError("Shared MTP prefix is missing its prefill lookahead")
                else:
                    digest = block_hash_to_str(request.block_hashes[hash_index])
                yield layout, index * layout.chunk_size, block, digest

    def _plans(self, request, *, writing):
        return tuple(
            plan
            for layout, start, block, digest in self._chunks(request, writing=writing)
            for plan in layout.objects(start, block, digest)
        )

    def _write_plans(self, request, seen):
        if request.published_prompt_end or request.shared_pool_prefix_end <= request.save_start_token:
            plans = tuple(plan for plan in self._plans(request, writing=True) if plan.key not in seen)
            seen.update(plan.key for plan in plans)
            return plans

        # A warm restore often makes the same prefix eligible for saving.
        # Resolve its Store keys before building local address ranges.
        chunks, keys = [], []
        for layout, start, block, digest in self._chunks(request, writing=True):
            if block >= layout.num_blocks:
                raise ValueError("Invalid local block or Store chunk boundary")
            chunk_keys = [key for shard in layout.local_shards if (key := layout.key(shard, digest)) not in seen]
            if chunk_keys:
                chunks.append((layout, start, block, digest, chunk_keys))
                keys.extend(chunk_keys)
        if len(set(keys)) != len(keys):
            raise ValueError("One session must contain unique object keys")
        if not keys:
            return ()
        seen.update(keys)
        readable = self.io.batch_is_exist(keys)
        missing = {key for key, hit in zip(keys, readable, strict=True) if not hit}
        return tuple(
            plan
            for layout, start, block, digest, chunk_keys in chunks
            if any(key in missing for key in chunk_keys)
            for plan in layout.objects(start, block, digest)
            if plan.key in missing
        )

    def raise_if_failed(self) -> None:
        if self._is_mooncake:
            self.io.check_health()
            if self._send_thread is not None:
                self._send_thread.raise_if_failed()
            if self._recv_thread is not None:
                self._recv_thread.raise_if_failed()

    def _ack_completed_event(self, event_id: int) -> None:
        with self._completed_events_lock:
            self.completed_events[event_id] = 1

    def pop_completed_events(self) -> dict[int, int]:
        with self._completed_events_lock:
            done = dict(self.completed_events)
            self.completed_events.clear()
        if self._send_thread is not None:
            done.update(self._send_thread.pop_completed_events())
        return done

    def get_and_clear_receive_results(self) -> tuple[set[str], set[str]]:
        if not self._is_mooncake:
            return set(), set()
        self.raise_if_failed()
        if self._recv_thread is None:
            return set(), set()
        return self._recv_thread.get_and_clear_receive_results()

    def drain_queued_saves(self, timeout: float = DRAIN_QUEUED_SAVES_TIMEOUT_S) -> None:
        if not self._is_mooncake:
            self.drain_saves()
            return
        deadline = time.monotonic() + timeout
        for thread in (self._send_thread, self._recv_thread):
            if thread is None:
                continue
            remaining = max(0.0, deadline - time.monotonic())
            thread.drain_with_timeout(remaining)
        self.raise_if_failed()

    def prepare_step(self, metadata, *, skip_unallocated=False):
        if self._is_mooncake:
            if self._closing:
                raise RuntimeError("Mooncake shared pool is closing")
            if self.step is metadata:
                return
            self.raise_if_failed()
            self.step = metadata
            seen: set[str] = set()
            pending: list[tuple[Any, tuple[PoolObject, ...]]] = []
            for request in metadata.requests:
                if request.can_save and self.worker.can_put:
                    plans = tuple(plan for plan in self._plans(request, writing=True) if plan.key not in seen)
                    seen.update(plan.key for plan in plans)
                    pending.append((request, plans))
            self._pending_mooncake_saves = pending
            return

        if self.step is metadata:
            return
        if self.loads or self.saves:
            raise RuntimeError("Previous shared pool step is not drained")
        self.step = metadata
        seen = set()
        try:
            for request in metadata.requests:
                if request.can_save and self.worker.can_put:
                    plans = self._write_plans(request, seen)
                    if request.published_prompt_end and not plans:
                        if request.event_id is not None:
                            self.completed_events[request.event_id] = 1
                        continue
                    # Recheck the remaining keys immediately before allocation.
                    try:
                        session = self.io.begin(plans, writing=True)
                    except MemCacheAllocationError:
                        if not skip_unallocated:
                            raise
                        # No DMA was submitted. Release the scheduler's save
                        # pin and let a sibling retry the same immutable key.
                        # PD checks all full objects again at final handoff.
                        seen.difference_update(plan.key for plan in plans)
                        if request.event_id is not None:
                            self.completed_events[request.event_id] = 1
                        logger.warning("Pool PD skipped an unallocated prefix save req=%s", request.req_id)
                        continue
                    self.saves.append((request, session))
        except Exception:
            self._abort_all()
            raise

    @staticmethod
    def _record_compute_event():
        npu = getattr(torch, "npu", None)
        event_cls = getattr(npu, "Event", None)
        if event_cls is None:
            return None
        event = event_cls()
        event.record()
        return event

    def start_load(self, metadata):
        if self._is_mooncake:
            if self._closing:
                raise RuntimeError("Mooncake shared pool is closing")
            self.raise_if_failed()
            if self._recv_thread is None:
                return
            for cancelled_req_id in getattr(metadata, "cancelled_load_req_ids", ()) or ():
                self._recv_thread.cancel_attempt(cancelled_req_id)
            load_requests = [
                request for request in metadata.requests if request.load_spec is not None and request.load_spec.can_load
            ]
            if not load_requests:
                return
            event = self._record_compute_event()
            for request in load_requests:
                plans = self._plans(request, writing=False)
                if not plans:
                    raise ValueError(f"Mooncake shared GET produced empty transfer plans for req={request.req_id}")
                attempt_id = self._recv_thread.register_attempt(request.req_id)
                self._recv_thread.add_request(_MooncakeLoadJob(attempt_id, event, request.req_id, plans))
            return

        try:
            for request in metadata.requests:
                if request.load_spec is not None and request.load_spec.can_load:
                    session = self.io.begin(self._plans(request, writing=False), writing=False)
                    self.loads.append((request, session))
                    if not self.layerwise:
                        self.io.copy(session)
                        self.io.finish(session)
            if self._prefetch_groups and self.loads:
                self._start_prefetch(metadata.requests)
        except Exception:
            self._abort_all()
            raise

    def _start_prefetch(self, requests):
        sessions = tuple(session for _, session in self.loads)
        pending: set[str] = set()
        unsafe: set[str] = set()
        slots = self._prefetch_shared_slots
        if slots and not _exclusive_group_blocks(requests):
            unsafe.update(slots)
        for request, session in self.loads:
            blocks = tuple(set(group) for group in request.block_ids_by_group) if slots else ()
            for plan in session.plans:
                # Registered segments with the same owner and block stride can
                # be checked against the physical slot as one interval.
                bounds = getattr(plan, "owner_bounds", ()) or (
                    (part.owner, part.address, part.size) for part in plan.ranges
                )
                for owner, address, size in bounds:
                    pending.add(owner)
                    slot = slots.get(owner)
                    if slot is not None and (
                        slot.group >= len(blocks)
                        or plan.block_id not in blocks[slot.group]
                        or not slot.contains(plan.block_id, address, size)
                    ):
                        unsafe.add(owner)
        order = self._prefetch_order or self._prefetch_groups
        groups = tuple((bundle, bundle & pending) for bundle in order)
        prefetchable = {bundle for bundle in self._prefetch_groups if bundle.isdisjoint(unsafe)}
        first_async = next((i for i, (bundle, owners) in enumerate(groups) if owners and bundle in prefetchable), None)
        if first_async is None:
            return
        # Prepare each physical layer's ranges before it enters the receive queue.
        for session in sessions:
            self.io.prepare_layer_reads(session, order)
        if self._receiver is None:
            worker = self.worker
            self._receiver = KVCacheStoreLayerRecvingThread(
                worker.m_store,
                worker.token_database,
                worker.block_size,
                worker.tp_rank,
                worker.dcp_size,
                page_size_bytes=0,
                ready_event=threading.Event(),
                layer_load_finished_events=[threading.Event() for _ in groups],
                layer_save_finished_events=[],
                sync_save_events=[],
                num_layers=len(groups),
                group_builders=[],
            )
            self._receiver.start()
            while not self._receiver.ready_event.wait(timeout=0.1):
                if not self._receiver.is_alive():
                    raise RuntimeError("Layerwise receive thread exited before binding its NPU")
        self._receiver.raise_if_failed()
        events = self._receiver.layer_load_finished_events
        for event in events:
            event.clear()

        # The first receive waits for prior writes on the model stream.
        ready = torch.npu.Event()
        ready.record()

        self._prefetch_work = groups
        self._prefetch_pending = pending
        self._prefetch_sync = {
            index for index, (bundle, owners) in enumerate(groups) if owners and bundle not in prefetchable
        }
        self._prefetch_position = {owner: index for index, (bundle, _) in enumerate(groups) for owner in bundle}
        self._prefetch_next = 0
        self._prefetch_tasks = tuple(
            StoreLayerLoadTask(
                index, ready if index == first_async else None, self.io, sessions, bundle, self._prefetch_copy_lock
            )
            for index, (bundle, _) in enumerate(groups)
        )
        # Start the first layer and its successors. A subsequent window opens
        # only when an execution hook reaches that physical layer.
        self._submit_prefetch_window(0)

    def _submit_prefetch_window(self, current):
        def submit(index):
            # A synchronous demand load must not queue behind future layers.
            if index in self._prefetch_sync:
                return False
            bundle, owners = self._prefetch_work[index]
            if not self._prefetch_pending.isdisjoint(owners):
                receiver = self._receiver
                assert receiver is not None
                receiver.raise_if_failed()
                receiver.add_request(self._prefetch_tasks[index])
                self._prefetch_events.update(dict.fromkeys(bundle, receiver.layer_load_finished_events[index]))
            return True

        self._prefetch_next = submit_layer_load_window(
            current, self._prefetch_depth, len(self._prefetch_work), self._prefetch_next, submit
        )

    def _drain_prefetch(self):
        # All submitted copies must stop before releasing leases or pages.
        # Unsubmitted work remains the model's responsibility.
        active = bool(self._prefetch_work)
        self._prefetch_tasks = ()
        self._prefetch_work = ()
        self._prefetch_position.clear()
        self._prefetch_sync.clear()
        self._prefetch_pending.clear()
        self._prefetch_events.clear()
        if active:
            assert self._receiver is not None
            self._receiver.drain()

    def load_layer(self, owner, *, execution=True):
        # Some recurrent layers report readiness with an unnamed save hook.
        # Bind it to the preceding execution wait, never to a layer counter.
        # KVPP's advisory waits must not change the current execution owner.
        current = self._prefetch_position.get(owner)
        if execution:
            self._executing_owner = owner
            if current is not None:
                self._submit_prefetch_window(current)
        event = self._prefetch_events.get(owner)
        if event is not None:
            assert self._receiver is not None
            while not event.wait(timeout=0.1):
                self._receiver.raise_if_failed()
                if not self._receiver.is_alive():
                    raise RuntimeError("Layerwise receive thread exited before completing the current layer")
            self._receiver.raise_if_failed()
            return
        owners = self._prefetch_work[current][0] if current is not None else self.layer_bundles.get(owner, (owner,))
        if self._prefetch_work and self._prefetch_pending.isdisjoint(owners):
            return
        # Demand loads and the background worker share the read session.
        copy_lock: AbstractContextManager[object] = self._prefetch_copy_lock
        with copy_lock if self._prefetch_work else nullcontext():
            for _, session in self.loads:
                self.io.copy(session, frozenset(owners))
        if current in self._prefetch_sync:
            self._prefetch_pending.difference_update(owners)
            self._prefetch_sync.remove(current)
            if execution:
                self._submit_prefetch_window(current)

    def resolve_save_owner(self, owner):
        if not owner:
            owner = self._executing_owner
            if not owner:
                raise RuntimeError("Unnamed cache save requires a preceding layer execution wait")
        self._executing_owner = None
        return owner

    def save_layer(self, owner, extra_sessions=()):
        owner = self.resolve_save_owner(owner)
        sessions = tuple(session for _, session in self.saves) + tuple(extra_sessions)
        if not sessions:
            return owner
        if self._sender is None:
            worker = self.worker
            self._sender = KVCacheStoreLayerSendingThread(
                worker.m_store,
                worker.token_database,
                worker.block_size,
                worker.tp_rank,
                worker.dcp_size,
                0,
                threading.Event(),
                0,
                [],
                [],
                group_builders=[],
            )
            self._sender.start()
        self._sender.raise_if_failed()
        event = torch.npu.Event()
        event.record()
        self._sender.add_request(
            StoreLayerTask(event, self.io, sessions, frozenset(self.layer_bundles.get(owner, (owner,))))
        )
        self._sender.raise_if_failed()
        return owner

    def drain_saves(self):
        # KDA and circular pages are live views, not private snapshots. Drain
        # before the next step, publication, cancellation or allocator release.
        if self._sender is not None:
            self._sender.drain()

    def finish_step(self):
        if self._is_mooncake:
            pending = self._pending_mooncake_saves
            self._pending_mooncake_saves = []
            self.step = None
            if not pending:
                return
            has_work = any(plans for _, plans in pending) and self._send_thread is not None
            event = self._record_compute_event() if has_work else None
            for request, plans in pending:
                if plans and self._send_thread is not None:
                    self._send_thread.raise_if_failed()
                    self._send_thread.add_request(_MooncakeSaveJob(event, request.req_id, request.event_id, plans))
                elif request.event_id is not None:
                    self._ack_completed_event(request.event_id)
            return

        try:
            self._drain_prefetch()
            self.drain_saves()
            for request, session in self.loads:
                self.io.finish(session)
                if session.logical_read_segments:
                    logger.info(
                        "Ascend shared GET req=%s objects=%d logical_segments=%d submitted_segments=%d",
                        request.req_id,
                        len(session.plans),
                        session.logical_read_segments,
                        session.submitted_read_segments,
                    )
                else:
                    logger.info("Ascend shared GET req=%s objects=%d", request.req_id, len(session.plans))
            if self.saves and not self.layerwise:
                event = torch.npu.Event()
                event.record()
                event.synchronize()
            for request, session in self.saves:
                if not self.layerwise:
                    self.io.copy(session)
                self.io.finish(session)
                if request.event_id is not None:
                    self.completed_events[request.event_id] = 1
                logger.info("Ascend shared PUT req=%s objects=%d", request.req_id, len(session.plans))
        finally:
            self._abort_all()

    def lookup(self, token_len, hashes, draft_suffixes=(), *, hbm_hit_tokens: int = 0):
        if not self.layouts:
            return 0
        if self._is_mooncake:
            return self._lookup_mooncake(token_len, hashes, hbm_hit_tokens=hbm_hit_tokens)
        layouts = [(layout, draft) for _, layout, draft in self.prefix_layouts()]
        alignment = math.lcm(self.worker.cache_transfer_granularity, *(layout.chunk_size for layout, _ in layouts))
        upper = token_len // alignment * alignment

        def block_keys(layout, draft, end):
            hash_index = end // layout.hash_block_size - 1
            if hash_index >= len(hashes):
                return []
            digest = (
                draft_block_digest(hashes, hash_index, draft_suffixes)
                if draft
                else block_hash_to_str(hashes[hash_index])
            )
            if digest is None:
                return []
            return [layout.key(shard, digest) for shard in range(layout.store_tp)]

        def readable(layout, draft, end):
            keys = block_keys(layout, draft, end)
            return bool(keys) and all(self.io.batch_is_exist(keys))

        config = self.worker.vllm_config.kv_transfer_config

        def attention_bound(layout, draft, limit):
            ends = range(layout.chunk_size, limit + 1, layout.chunk_size)
            if config.kv_role != "kv_producer":
                for end in ends:
                    if not readable(layout, draft, end):
                        return (end - 1) // alignment * alignment
                return limit

            keys_by_block = []
            for end in ends:
                keys = block_keys(layout, draft, end)
                if not keys:  # No hash or known draft lookahead beyond this point.
                    break
                keys_by_block.append(keys)
            max_blocks = int(config.kv_connector_extra_config.get("layerwise_max_transfer_blocks", 0))
            hits = query_block_hits(self.worker.m_store, keys_by_block, max_blocks)
            first_miss = hits.index(False) if False in hits else len(hits)
            return first_miss * layout.chunk_size // alignment * alignment

        attention = [(layout, draft) for layout, draft in layouts if not layout.state]
        if self._lookup_executor is None or len(attention) < 2:
            for layout, draft in attention:
                upper = attention_bound(layout, draft, upper)
        else:
            futures = [
                self._lookup_executor.submit(attention_bound, layout, draft, upper) for layout, draft in attention
            ]
            wait(futures)
            upper = min(future.result() for future in futures)

        # Recurrent checkpoints are sparse and only the chosen boundary will
        # be loaded. Probe candidates newest first without scanning history.
        checkpoints = [(layout, draft) for layout, draft in layouts if layout.state]
        for end in range(upper, 0, -alignment):
            if all(readable(layout, draft, end) for layout, draft in checkpoints):
                return end
        return 0

    def _lookup_mooncake(self, token_len: int, hashes, *, hbm_hit_tokens: int = 0) -> int:
        self.io.check_health()
        layouts = [layout for _, layout, _ in self.prefix_layouts()]
        if not layouts:
            return 0
        non_state = [layout for layout in layouts if not layout.state]
        state_layouts = [layout for layout in layouts if layout.state]
        lookahead = getattr(self.worker, "num_hash_lookahead_tokens", 0)
        # Always reserve at least the final token before rounding down so the
        # returned endpoint is strictly < num_prompt_tokens and remains exact
        # through pool_scheduler's final-token recomputation check.
        usable = max(0, token_len - max(lookahead, 1))
        non_state_chunk_lcm = (
            math.lcm(self.worker.hash_block_size, *(layout.chunk_size for layout in non_state))
            if non_state
            else self.worker.hash_block_size
        )
        alignment = (
            non_state_chunk_lcm
            if self._partial_hits
            else math.lcm(self.worker.cache_transfer_granularity, *(layout.chunk_size for layout in layouts))
        )
        max_hashed_tokens = len(hashes) * self.worker.hash_block_size
        upper = min(usable, max_hashed_tokens) // alignment * alignment
        if upper <= hbm_hit_tokens:
            return 0

        def keys_for_end(layout, end: int) -> list[str]:
            hash_index = end // layout.hash_block_size - 1
            if hash_index < 0 or hash_index >= len(hashes):
                return []
            digest = block_hash_to_str(hashes[hash_index])
            return [layout.key(shard, digest) for shard in range(layout.store_tp)]

        batch_keys: list[str] = []
        attn_slices: list[tuple[Any, list[tuple[int, int, int]]]] = []
        for layout in non_state:
            first_end = (hbm_hit_tokens // layout.chunk_size + 1) * layout.chunk_size
            layout_entries: list[tuple[int, int, int]] = []
            for end in range(first_end, upper + 1, layout.chunk_size):
                keys = keys_for_end(layout, end)
                if not keys:
                    break
                start_idx = len(batch_keys)
                batch_keys.extend(keys)
                layout_entries.append((end, start_idx, len(batch_keys)))
            attn_slices.append((layout, layout_entries))

        def append_state_probes(ends: list[int], key_buf: list[str]) -> dict[int, list[tuple[int, int]]]:
            slices: dict[int, list[tuple[int, int]]] = {}
            for end in ends:
                spans: list[tuple[int, int]] = []
                valid = True
                for layout in state_layouts:
                    keys = keys_for_end(layout, end)
                    if not keys:
                        valid = False
                        break
                    start_idx = len(key_buf)
                    key_buf.extend(keys)
                    spans.append((start_idx, len(key_buf)))
                if valid:
                    slices[end] = spans
            return slices

        probed_state_ends: list[int] = []
        state_slices: dict[int, list[tuple[int, int]]] = {}
        if state_layouts:
            probe_floor = max(hbm_hit_tokens, upper - _MOONCAKE_LOOKUP_STATE_PROBE_LIMIT * alignment)
            probed_state_ends = list(range(upper, probe_floor, -alignment))
            state_slices = append_state_probes(probed_state_ends, batch_keys)

        if not batch_keys:
            return 0
        exists = self.io.batch_is_exist(batch_keys)

        attn_upper = upper
        for layout, entries in attn_slices:
            first_end = (hbm_hit_tokens // layout.chunk_size + 1) * layout.chunk_size
            expected_count = (upper - first_end) // layout.chunk_size + 1 if first_end <= upper else 0
            if len(entries) < expected_count:
                bound = (entries[-1][0] if entries else (first_end - layout.chunk_size)) // alignment * alignment
                attn_upper = min(attn_upper, bound)
            for end, start_idx, stop_idx in entries:
                if not all(exists[start_idx:stop_idx]):
                    attn_upper = min(attn_upper, (end - layout.chunk_size) // alignment * alignment)
                    break

        if attn_upper <= hbm_hit_tokens:
            return 0
        if not state_layouts:
            return attn_upper

        for end in probed_state_ends:
            if end > attn_upper:
                continue
            spans = state_slices.get(end)
            if spans and all(all(exists[s:e]) for s, e in spans):
                return end

        probed_set = set(probed_state_ends)
        untested = [end for end in range(attn_upper, hbm_hit_tokens, -alignment) if end not in probed_set]
        if not untested:
            return 0

        fallback_keys: list[str] = []
        fallback_slices = append_state_probes(untested, fallback_keys)
        if not fallback_keys:
            return 0
        fallback_exists = self.io.batch_is_exist(fallback_keys)
        for end in untested:
            spans = fallback_slices.get(end)
            if spans and all(all(fallback_exists[s:e]) for s, e in spans):
                return end
        return 0

    def _abort_all(self):
        if self._is_mooncake:
            pending = self._pending_mooncake_saves
            self._pending_mooncake_saves = []
            self.step = None
            for request, _ in pending:
                if request.event_id is not None:
                    self._ack_completed_event(request.event_id)
            return

        errors = []
        try:
            self._drain_prefetch()
        except Exception as error:
            errors.append(error)
        try:
            self.drain_saves()
        except Exception as error:
            errors.append(error)
        for _, session in self.loads + self.saves:
            try:
                self.io.abort(session)
            except Exception as error:
                errors.append(error)
        self.loads.clear()
        self.saves.clear()
        self.step = None
        self._executing_owner = None
        if errors:
            raise RuntimeError("Shared pool lease cleanup failed") from errors[0]

    def abort_step(self):
        self._abort_all()

    def close(self):
        if self._is_mooncake:
            self._closing = True
            if self._lookup_executor is not None:
                self._lookup_executor.shutdown()
            errors: list[Exception] = []
            try:
                self._abort_all()
            except Exception as error:
                errors.append(error)
            deadline = time.monotonic() + DRAIN_QUEUED_SAVES_TIMEOUT_S
            for thread in (self._send_thread, self._recv_thread):
                if thread is None:
                    continue
                try:
                    thread.drain_with_timeout(max(0.0, deadline - time.monotonic()))
                except Exception as error:
                    errors.append(error)
                try:
                    thread.stop()
                    thread.join(timeout=max(0.1, deadline - time.monotonic()))
                    if thread.is_alive():
                        self.worker.m_store._completion_unknown = True
                        errors.append(TransferCompletionUnknown(f"{thread.name} did not exit during close()"))
                except Exception as error:
                    errors.append(error)
            if getattr(self.worker.m_store, "_completion_unknown", False):
                for err in errors:
                    if isinstance(err, TransferCompletionUnknown):
                        raise err
                raise TransferCompletionUnknown(
                    "Mooncake shared pool close vetoed buffer unregistration due to unknown transfer completion"
                )
            try:
                if self.regions:
                    self.worker.m_store.unregister_buffer_checked(list(self.regions))
                    self.regions.clear()
            except Exception as error:
                errors.append(error)
            if errors:
                raise RuntimeError("Shared pool shutdown failed") from errors[0]
            return

        if self._lookup_executor is not None:
            self._lookup_executor.shutdown()
        errors = []
        try:
            self._abort_all()
        except Exception as error:
            errors.append(error)
        finally:
            if self._sender is not None:
                self._sender.stop()
                self._sender.join()
            if self._receiver is not None:
                self._receiver.stop()
                self._receiver.join()
        try:
            self.io.retry_cleanup()
            if self.regions:
                self.worker.m_store.unregister_buffer(list(self.regions), list(self.regions.values()))
                self.regions.clear()
        except Exception as error:
            errors.append(error)
        if errors:
            raise RuntimeError("Shared pool shutdown failed") from errors[0]
