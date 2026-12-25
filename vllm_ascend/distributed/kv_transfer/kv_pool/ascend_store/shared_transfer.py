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
import zlib
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace

import torch
from vllm.logger import logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import is_mamba_prefix_caching_group
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_interface import requires_padded_page_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    BatchResultShapeError,
    query_block_hits,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor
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
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import (
    RequestStateLayout,
    SharedPoolLayout,
    is_plain_attention_spec,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_block_digest, transfers_mtp_cache
from vllm_ascend.utils import speculator_uses_target_hidden_states


def target_group_specs(group, draft_names=()):
    """Use runner-provided ownership to keep the target object schema stable."""
    return {
        name: item
        for name, item in group.kv_cache_specs.items()
        if not getattr(item, "is_draft", False) and name not in draft_names
    }


def shared_draft_names(cache_config, modules=None):
    """Resolve auxiliary indexer ownership from its declared main cache.

    Ascend MRV2 builds indexer specs before tagging ordinary attention specs
    as draft. Use the same main/indexer name relation as that runner instead
    of assuming the indexer flag is populated, or guessing from layer numbers.
    """
    from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec, AscendSFAIndexerCacheSpec

    all_specs = {name: spec for group in cache_config.kv_cache_groups for name, spec in group.kv_cache_specs.items()}
    draft = {name for name, spec in all_specs.items() if getattr(spec, "is_draft", False)}
    if modules:
        # Current Core keeps ownership on the layer config, which grouping drops.
        draft.update(name for name in all_specs if getattr(modules.get(name), "is_draft_layer", False))
    for name, spec in all_specs.items():
        if isinstance(spec, AscendSFAIndexerCacheSpec):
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


def _head_ownership(specs, config, *, draft=False):
    """Supply per-layer GQA ownership when upstream only describes local HND heads."""
    resolved = {}
    for name, spec in specs.items():
        if is_plain_attention_spec(spec) and spec.max_tp_shards is None:
            model = config.model_config
            if (draft or getattr(spec, "is_draft", False)) and config.speculative_config is not None:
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
    if extra.get("backend", "mooncake").lower() != "memcache" or extra.get("load_async", False):
        raise ValueError("Shared pool currently requires MemCache with synchronous reads")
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
    if speculative is not None and speculator_uses_target_hidden_states(speculative):
        if (
            not draft_names
            or not any(target_group_specs(group, draft_names) for group in cache_config.kv_cache_groups)
            or any(
                not hasattr(spec, "is_draft")
                and not hasattr(modules.get(name), "is_draft_layer")
                and name not in draft_names
                for group in cache_config.kv_cache_groups
                for name, spec in group.kv_cache_specs.items()
            )
        ):
            raise ValueError("Shared pool MTP requires explicit target and draft cache ownership from the runner")
    attention_config = getattr(config, "attention_config", None)
    use_non_causal = bool(attention_config is not None and attention_config.use_non_causal)
    for group in cache_config.kv_cache_groups:
        if getattr(group, "host_resident", False):
            raise ValueError("Shared pool does not yet support host-resident cache groups")
        specs = group.kv_cache_specs if transfers_mtp_cache(config) else target_group_specs(group, draft_names)
        if not specs:
            continue
        if issubclass(group.manager_cls, CircularBufferManager):
            # Only PD restores these request-lifetime pages. Ordinary
            # pooling leaves them to the model's aligned-prefix replay.
            continue
        if issubclass(group.manager_cls, MambaManager):
            if not is_mamba_prefix_caching_group(group) or any(
                not isinstance(item, MambaSpec) or len(item.shapes) != 2 for item in specs.values()
            ):
                raise ValueError("Shared state requires aligned committed conv/recurrent checkpoints")
            continue
        if group.manager_cls is not FullAttentionManager:
            raise ValueError("Shared pool currently requires causal full-context attention")
        for item in specs.values():
            if isinstance(item, MLAAttentionSpec):
                ratio = item.tokens_per_state
                if item.num_kv_heads != 1 or ratio < 1 or int(ratio) != ratio or item.block_size % ratio:
                    raise ValueError("Shared MLA requires one replicated KV head with integral aligned compression")
                continue
            # Both MHA and GQA use AttentionSpec. GDN byte layouts are
            # supported by SharedPoolLayout, but need checkpoint handoff first.
            if not is_plain_attention_spec(item):
                raise ValueError("Shared pool has no component adapter for this cache spec")
            if use_non_causal or getattr(item, "non_causal", False):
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
    blocks = config.num_blocks
    if blocks <= 0:
        return {}

    # Group layer placements sharing one physical slot window across both
    # positive-layer_stride overlay descriptors and legacy layer_stride == 0.
    candidates: dict[tuple[int, int, int, int, int], list[tuple[str, tuple[torch.Tensor, ...]]]] = {}
    for descriptor in getattr(config, "kv_cache_tensors", ()):
        stride = descriptor.block_stride
        layer_stride = descriptor.layer_stride
        slot_bytes = stride * blocks
        if stride <= 0 or layer_stride < 0 or descriptor.offset < 0:
            continue
        for layer_idx, name in enumerate(descriptor.layers):
            slot_offset = descriptor.offset + layer_idx * layer_stride
            if slot_offset + slot_bytes > descriptor.size or name not in caches:
                continue
            parts = tuple(tensor for tensor in as_kv_cache_tensors(caches[name]) if tensor.numel())
            storages = {(tensor.untyped_storage().data_ptr(), tensor.untyped_storage().nbytes()) for tensor in parts}
            if not parts or len(storages) != 1:
                continue
            ((storage, storage_bytes),) = storages
            key = (storage, storage_bytes, descriptor.size, slot_offset, stride)
            candidates.setdefault(key, []).append((name, parts))

    slots: dict[str, _SharedSlot] = {}
    for index, ((storage, storage_bytes, backing_size, slot_offset, stride), entries) in enumerate(candidates.items()):
        names = [name for name, _ in entries]
        groups = {owner_groups.get(name) for name in names}
        base = (storage + KV_CACHE_BUFFER_ALIGNMENT - 1) // KV_CACHE_BUFFER_ALIGNMENT * KV_CACHE_BUFFER_ALIGNMENT
        slot_base = base + slot_offset
        if (
            len(names) < 2
            or len(groups) != len(names)
            or None in groups
            or base + backing_size > storage + storage_bytes
            or slot_base + stride * blocks > storage + storage_bytes
        ):
            continue
        tensors = [tensor for _, parts in entries for tensor in parts]
        if all(_uses_slot_pages(tensor, slot_base, stride, blocks) for tensor in tensors):
            slots.update((name, _SharedSlot(index, slot_base, stride, blocks, owner_groups[name])) for name in names)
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
                if block != NULL_BLOCK_ID and owners.setdefault(block, gid) != gid:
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
class _ObservedStoreLayerTask(StoreLayerTask):
    consumed: threading.Event


class SharedPoolTransfer:
    def __init__(self, worker):
        self.worker = worker
        extra = worker.vllm_config.kv_transfer_config.kv_connector_extra_config
        self.layerwise = shared_pool_uses_layerwise(worker.vllm_config)
        self.io = MemcacheStoreLayoutIO(worker.m_store, int(extra.get("store_lease_ttl_ms", 600000)))
        producer = self.layerwise and getattr(worker.vllm_config.kv_transfer_config, "kv_role", None) == "kv_producer"
        self._balance_mla_writes = producer and extra.get("balance_replica_writes") is True
        self._coalesce_layer_writes = producer and extra.get("coalesce_layer_writes") is True
        self._mla_candidates = self._mla_selected = 0
        if self._coalesce_layer_writes or self._balance_mla_writes:
            logger.info(
                "Shared PD write options tp=%d balance=%s coalesce=%s",
                worker.tp_rank,
                self._balance_mla_writes,
                self._coalesce_layer_writes,
            )
        self._coalesce_prefix_reads = producer and extra.get("coalesce_prefix_reads", False)
        self.layouts = {}
        self.draft_layouts = {}
        self.request_states = {}
        self.draft_request_states = {}
        self._topology_layouts = {}
        self._topology_lock = threading.Lock()
        self._caches = None
        self.regions = {}
        self.saves = []
        self.loads = []
        self.step = None
        self.completed_events = {}
        self.layer_bundles = {}
        self._pending_owners: set[str] = set()
        self._pending_count = 0
        self._pending_sessions = ()
        self._group_size = 1
        self._bulk_precopy = False
        self._hold_for_prefix: list[StoreLayerTask] | None = None
        self._read_done: dict[str, threading.Event] | None = None
        self._guarded_reads = None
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

    def register(self, caches):
        self._caches = caches
        worker = self.worker
        config = worker.kv_cache_config
        modules = getattr(getattr(worker.vllm_config, "compilation_config", None), "static_forward_context", {})
        draft_names = shared_draft_names(config, modules)
        mtp_cache = transfers_mtp_cache(worker.vllm_config)
        for gid, group in enumerate(config.kv_cache_groups):
            is_circular = issubclass(group.manager_cls, CircularBufferManager)
            target = target_group_specs(group, draft_names)
            self._register_group(
                gid,
                group.block_size,
                target,
                caches,
                self.layouts,
                self.request_states,
                is_circular=is_circular,
            )
            if mtp_cache:
                draft = {name: spec for name, spec in group.kv_cache_specs.items() if name in draft_names}
                self._register_group(
                    gid,
                    group.block_size,
                    draft,
                    caches,
                    self.draft_layouts,
                    self.draft_request_states,
                    draft=True,
                    is_circular=is_circular,
                )
        worker.m_store.register_buffer(
            [BufferDescriptor(address=address, size_bytes=size) for address, size in self.regions.items()]
        )
        if self._coalesce_prefix_reads:
            self.io.set_coalesced_read_regions(self.regions)
        if self._coalesce_layer_writes:
            self.io.set_coalesced_write_regions(self.regions, worker.tp_rank)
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
                spec for group in config.kv_cache_groups for spec in group.kv_cache_specs.values()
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
        store_tp=None,
        is_circular=False,
    ):
        if not specs:
            return
        worker = self.worker
        config = worker.kv_cache_config
        extra = worker.vllm_config.kv_transfer_config.kv_connector_extra_config
        tensors = {}
        for name in specs:
            value = caches[name]
            # Some runners return stacked (K,V), others expose two views.
            tensors[name] = (
                tuple(value.unbind(0))
                if isinstance(value, torch.Tensor) and value.ndim == 5 and value.shape[0] == 2
                else worker._as_cache_tuple(value)
            )
        identity = KeyMetadata(worker.model_name, worker.tp_rank, 0, 0, gid)
        if is_circular:
            request_states[gid] = RequestStateLayout(
                identity, specs, tensors, config.num_blocks, extra["cache_prefix"], worker.tp_rank
            )
        else:
            layout = SharedPoolLayout(
                identity,
                _head_ownership(specs, worker.vllm_config, draft=draft),
                local_tp=worker.tp_size,
                store_tp=extra["store_tp_size"] if store_tp is None else store_tp,
                rank=worker.tp_rank,
                chunk_size=chunk_size,
                hash_block_size=worker.hash_block_size,
                cache_prefix=extra["cache_prefix"],
            )
            layout.register(tensors, config.num_blocks)
            layouts[gid] = layout
        if store_tp is None:
            for entries in tensors.values():
                for tensor in entries:
                    storage = tensor.untyped_storage()
                    self.regions[storage.data_ptr()] = storage.nbytes()

    def prefix_layouts(self, store_tp=None):
        if store_tp is not None:
            if type(store_tp) is not int or store_tp < self.worker.tp_size or store_tp % self.worker.tp_size:
                raise ValueError("Store TP must be a positive multiple of local TP")
            default_tp = self.worker.vllm_config.kv_transfer_config.kv_connector_extra_config["store_tp_size"]
            if store_tp != default_tp:
                # Native buffers stay registered once. Only address plans and
                # object keys vary; never replace a live receive's layouts.
                with self._topology_lock:
                    if store_tp not in self._topology_layouts:
                        layouts = []
                        for gid, layout, draft in self.prefix_layouts():
                            registered: dict[int, SharedPoolLayout] = {}
                            self._register_group(
                                gid,
                                layout.chunk_size,
                                layout.specs,
                                self._caches,
                                registered,
                                {},
                                draft=draft,
                                store_tp=store_tp,
                            )
                            layouts.append((gid, registered[gid], draft))
                        self._topology_layouts[store_tp] = tuple(layouts)
                    selected = self._topology_layouts[store_tp]
                yield from selected
                return
        for gid, layout in self.layouts.items():
            yield gid, layout, False
        for gid, layout in self.draft_layouts.items():
            yield gid, layout, True

    def request_state_layouts(self):
        yield from self.request_states.items()
        yield from self.draft_request_states.items()

    def describe_groups(self, store_tp=None):
        if not self._registered:
            raise RuntimeError("Shared pool caches have not been registered")
        prefix_groups = set(self.layouts) | set(self.draft_layouts)
        state_groups = set(self.request_states) | set(self.draft_request_states)
        families = [(draft, gid, layout.family) for gid, layout, draft in self.prefix_layouts(store_tp)]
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

    def _rotate_mla(self, layout):
        # Only MLA has exactly one logical shard replicated across the entire TP group.
        return (
            getattr(self, "_balance_mla_writes", False)
            and getattr(layout, "mla", False)
            and layout.local_tp == layout.store_tp == 1
            and self.worker.tp_size > 1
        )

    def owns_mla_digest(self, layout, digest):
        # Use the wire key so prefix, tail and soft-pin planning elect the same owner.
        # No cross-rank GVA sharing: one rank writes every layer of the object.
        writer = zlib.crc32(layout.key(0, digest).encode("utf-8")) % self.worker.tp_size
        selected = layout.writer_rank == writer
        self._mla_candidates += 1
        self._mla_selected += int(selected)
        if self._mla_candidates % 64 == 0:
            logger.info(
                "Shared MLA selection tp=%d owned=%d candidates=%d",
                self.worker.tp_rank,
                self._mla_selected,
                self._mla_candidates,
            )
        return selected

    def _chunks(self, request, *, writing):
        load = request.load_spec
        # Ordinary loads (including preemption recovery) must read the same
        # keys lookup() checked. PD restores use PoolPDWorker._plans directly.
        for gid, layout, draft in self.prefix_layouts(request.store_tp if writing else None):
            rotate = writing and self._rotate_mla(layout)
            if writing and layout.replicated and layout.writer_rank != 0 and not rotate:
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
                if block == NULL_BLOCK_ID:
                    if layout.state and writing:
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
                if rotate and not self.owns_mla_digest(layout, digest):
                    continue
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

    def prepare_step(self, metadata, *, skip_unallocated=False):
        if self.step is metadata:
            return
        if self.loads or self.saves:
            raise RuntimeError("Previous shared pool step is not drained")
        self.step = metadata
        seen: set[str] = set()
        try:
            for request in metadata.requests:
                if request.can_save and self.worker.can_put:
                    try:
                        plans = self._write_plans(request, seen)
                        if request.published_prompt_end and not plans:
                            if request.event_id is not None:
                                self.completed_events[request.event_id] = 1
                            continue
                        # Recheck the remaining keys immediately before allocation.
                        session = self.io.begin(plans, writing=True)
                    except BatchResultShapeError as exc:
                        # Both readability probes precede allocation and DMA.
                        if request.event_id is not None:
                            self.completed_events[request.event_id] = 1
                        logger.error("Shared pool save probe failed for request %s: %s", request.req_id, exc)
                        continue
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

    def start_load(self, metadata):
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

    def _precopy_ready(self, owners) -> bool:
        if self._guarded_reads is None:
            return True
        previous, done = self._guarded_reads
        if previous.done():
            previous.result()
            return True
        # No waits here. Fall back to guarded per-layer copies on any
        # unknown owner, unfinished group, or incomplete layer bundle.
        for layer in owners:
            for name in self.layer_bundles.get(layer, (layer,)):
                event = done.get(name)
                if event is None or not event.is_set():
                    return False
        return True

    def _wait_for_previous_reads(self, owner):
        if self._guarded_reads is None:
            return
        previous, done = self._guarded_reads
        owners = self.layer_bundles.get(owner, (owner,))
        for name in owners:
            consumed = done.get(name)
            if consumed is None or previous.done():
                # An unknown layer or an earlier error takes the conservative path.
                previous.result()
                self._guarded_reads = None
                return
            # Each signal covers the final use of this owner's source ranges
            # on the FIFO sender. The device is always free to make progress.
            while not consumed.wait(timeout=0.05):
                if previous.done():
                    previous.result()
                    self._guarded_reads = None
                    return
                self._sender.raise_if_failed()
                if not self._sender.is_alive():
                    raise RuntimeError("Layer sender stopped before releasing source pages")
            self._sender.raise_if_failed()

    def load_layer(self, owner, *, execution=True):
        if execution:
            self._wait_for_previous_reads(owner)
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
        if self._pending_sessions and tuple(map(id, sessions)) != tuple(map(id, self._pending_sessions)):
            self._flush_save_group()
        self._pending_owners.update(self.layer_bundles.get(owner, (owner,)))
        self._pending_count += 1
        self._pending_sessions = sessions
        if self._pending_count >= self._group_size:
            self._flush_save_group()
        return owner

    def _flush_save_group(self):
        if not self._pending_count:
            return
        sessions = self._pending_sessions
        owners = frozenset(self._pending_owners)
        self._pending_sessions = ()
        self._pending_owners.clear()
        self._pending_count = 0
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
        if self._read_done is not None:
            consumed = threading.Event()
            for name in owners:
                self._read_done[name] = consumed
            task = _ObservedStoreLayerTask(event, self.io, sessions, owners, consumed)
        else:
            task = StoreLayerTask(event, self.io, sessions, owners)
        if self._hold_for_prefix is None:
            self._sender.add_request(task)
        else:
            # Do not let the preceding queue drain wait on the next step.
            self._hold_for_prefix.append(task)
        self._sender.raise_if_failed()

    def drain_saves(self):
        # KDA and circular pages are live views, not private snapshots. Drain
        # before the next step, publication, cancellation or allocator release.
        if self._sender is not None:
            self._sender.drain()

    def finish_step(self):
        try:
            self._flush_save_group()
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

    def lookup(self, token_len, hashes, draft_suffixes=()):
        if not self.layouts:
            return 0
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

    def _abort_all(self):
        self._pending_count = 0
        self._pending_sessions = ()
        self._pending_owners.clear()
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
