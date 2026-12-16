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
from vllm.v1.kv_cache_interface import (
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, get_group_layer_layouts, get_group_layout
from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    is_circular_kv_cache_spec,
    requires_padded_page_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import get_spec_dcp_size
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import query_block_hits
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
    PCPStateReadLayout,
    RequestStateLayout,
    SharedPoolLayout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_block_digest, transfers_mtp_cache
from vllm_ascend.utils import speculator_uses_target_hidden_states


def describe_shared_component(spec, ordinary_dcp_size):
    """Describe logical ownership without claiming a physical transfer adapter.

    Dispatch each actual owner spec independently: a uniform allocation group
    can contain components with different effective DCP sizes. This inventory
    is additive metadata and does not change object keys or enable CP I/O.
    """
    if is_circular_kv_cache_spec(spec):
        return {"kind": "circular", "sequence_shards": 1, "mapping": "snapshot"}
    if isinstance(spec, MambaSpec):
        return {
            "kind": "recurrent",
            "sequence_shards": 1,
            "mapping": "state",
            "tp_replicated": bool(getattr(spec, "tp_replicated", False)),
        }
    if not (isinstance(spec, MLAAttentionSpec) or type(spec) is FullAttentionSpec):
        raise ValueError(f"Unknown shared pool component spec: {type(spec).__name__}")
    shards = get_spec_dcp_size(spec, ordinary_dcp_size)
    ratio = spec.tokens_per_state
    if type(shards) is not int or shards < 1 or ratio < 1 or int(ratio) != ratio:
        raise ValueError("Shared component needs positive sequence shards and integral tokens_per_state")
    indexer = isinstance(spec, AscendSFAIndexerCacheSpec)
    replication = spec.sfa_dcp_replicated_indexer_size if indexer else 1
    indexer_cp = spec.indexer_cp_size if indexer else 1
    simple = ratio == 1 and replication == 1 and indexer_cp == 1
    # Like the existing Push path, generic GQA DCP needs a separate adapter.
    simple = simple and (isinstance(spec, MLAAttentionSpec) or shards == 1)
    return {
        "kind": "indexer" if indexer else ("mla" if isinstance(spec, MLAAttentionSpec) else "attention"),
        "sequence_shards": shards,
        "tokens_per_state": int(ratio),
        "indexer_replication": replication,
        "indexer_cp_size": indexer_cp,
        "mapping": "token_interleave" if simple else "component_adapter",
    }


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


def shared_pcp_replica_spec(spec):
    """Initial PCP format: plain target attention with a complete sequence replica."""
    if type(spec) not in (FullAttentionSpec, MLAAttentionSpec, AscendMLAAttentionSpec):
        return False
    if (
        getattr(spec, "is_draft", False)
        or spec.tokens_per_state != 1
        or spec.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or spec.kv_quant_mode != KVQuantMode.NONE
        or getattr(spec, "store_on_host", False)
        or getattr(spec, "non_causal", False)
        or getattr(spec, "non_causal_multi_token_decode", False)
        or getattr(spec, "sliding_window", None) is not None
        or getattr(spec, "attention_chunk_size", None) is not None
    ):
        return False
    if type(spec) is FullAttentionSpec:
        expected = (spec.head_size + spec.head_size_v) * torch.empty((), dtype=spec.dtype).element_size()
        return spec.num_heads == spec.num_kv_heads and spec.state_content_size_bytes == expected
    return (
        spec.num_kv_heads == 1
        and getattr(spec, "scale_dim", 0) == 0
        and getattr(spec, "model_version", None) is None
        and not getattr(spec, "indexes_kv_by_block_stride", False)
        and not any(
            getattr(spec, name, False)
            for name in ("cache_sparse_sfa_c8", "cache_sparse_sfa_turboquant", "cache_sparse_sfa_hif8")
        )
    )


def shared_pcp_component_kind(spec):
    """PCP ownership for the explicit ordinary-attention/GLM cache contract."""
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    if getattr(spec, "store_on_host", False) or getattr(spec, "non_causal_multi_token_decode", False):
        return None
    if isinstance(spec, MambaSpec):
        if (
            spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN
            and spec.mamba_cache_mode == "align"
            and len(spec.shapes) == 2
            and len(spec.shapes[0]) == 2
            and len(spec.shapes[1]) == 3
            and not getattr(spec, "tp_replicated", False)
        ):
            return "head_state"
        return None
    if type(spec) is AscendIndexerKPoolTailSpec:
        return "snapshot_replica"
    if type(spec) is AscendMLAAttentionSpec and spec.model_version == "glm5_next":
        # Main MLA and the independent compressed K-pool cache are both
        # replicated over TP/PCP at DCP=1. Registered views carry data/scales
        # separately; the request ring carries incomplete compression groups.
        if (
            spec.num_kv_heads == 1
            and spec.tokens_per_state >= 1
            and int(spec.tokens_per_state) == spec.tokens_per_state
            and spec.block_size % spec.tokens_per_state == 0
            and spec.dtype
            in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.float8_e4m3fn,
                torch.int8,
                torch.uint8,
            )
        ):
            return "replica"
        return None
    # Draft ownership is checked separately; ordinary MTP KV uses the same
    # physical adapter and stays in its existing separate key namespace.
    ordinary = replace(spec, is_draft=False) if getattr(spec, "is_draft", False) else spec
    return "replica" if shared_pcp_replica_spec(ordinary) else None


def _validate_shared_parallel(config):
    p = config.parallel_config
    if p.pipeline_parallel_size != 1 or p.decode_context_parallel_size != 1:
        raise ValueError("Shared pool PCP currently requires PP=DCP=1")
    if p.prefill_context_parallel_size == 1:
        return False
    transfer = config.kv_transfer_config
    if getattr(transfer, "kv_connector", None) != "LayerwisePoolConnector" or getattr(
        transfer, "kv_role", None
    ) not in ("kv_producer", "kv_consumer"):
        raise ValueError("Shared pool PCP requires the Pool PD connector")
    # Keep upstream's decode request sharding policy. Pool PD receives use
    # connector metadata on every worker, independently of its local batch.
    if (
        not config.model_config.enforce_eager
        or (config.speculative_config is not None and getattr(config.speculative_config, "method", None) != "mtp")
        or p.distributed_executor_backend != "mp"
        or getattr(p, "enable_fault_tolerance", False)
    ):
        raise ValueError("Pool PD PCP requires eager execution, no non-MTP speculation, and non-FT mp workers")
    return True


def _head_ownership(specs, config, *, draft=False):
    """Supply per-layer GQA ownership when upstream only describes local HND heads."""
    resolved = {}
    for name, spec in specs.items():
        if type(spec) is FullAttentionSpec and spec.max_tp_shards is None:
            model = config.model_config
            if (draft or spec.is_draft) and config.speculative_config is not None:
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
    pcp_enabled = _validate_shared_parallel(config)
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
    if pcp_enabled and (
        (draft_names and not transfers_mtp_cache(config))
        or any(
            shared_pcp_component_kind(spec) is None
            for group in cache_config.kv_cache_groups
            for spec in get_group_layer_layouts(group).values()
        )
    ):
        raise ValueError("Pool PD PCP requires ordinary attention or supported GLM cache components")
    if speculative is not None and speculator_uses_target_hidden_states(speculative):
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
    for group in cache_config.kv_cache_groups:
        if getattr(group, "host_resident", False):
            raise ValueError("Shared pool does not yet support host-resident cache groups")
        specs = (
            get_group_layer_layouts(group) if transfers_mtp_cache(config) else target_group_specs(group, draft_names)
        )
        for item in specs.values():
            if is_circular_kv_cache_spec(item):
                # Only PD restores these request-lifetime pages. Ordinary
                # pooling leaves them to the model's aligned-prefix replay.
                continue
            if isinstance(item, MambaSpec):
                if item.mamba_cache_mode != "align" or len(item.shapes) != 2:
                    raise ValueError("Shared state requires aligned committed conv/recurrent checkpoints")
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


class SharedPoolTransfer:
    def __init__(self, worker):
        self.worker = worker
        extra = worker.vllm_config.kv_transfer_config.kv_connector_extra_config
        self.layerwise = shared_pool_uses_layerwise(worker.vllm_config)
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
        self._topology_layouts = {}
        self._topology_lock = threading.Lock()
        self._caches = None
        self.regions = {}
        self.saves = []
        self.loads = []
        self.step = None
        self.completed_events = {}
        self.layer_bundles = {}
        self._executing_owner = None
        self._registered = False
        self._source_state_layouts = {}
        self._source_state_lock = threading.Lock()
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

    def _register_group(self, gid, chunk_size, specs, caches, layouts, request_states, *, draft=False, store_tp=None):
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
        if all(is_circular_kv_cache_spec(item) for item in specs.values()):
            request_states[gid] = RequestStateLayout(
                identity, specs, tensors, config.num_blocks, extra["cache_prefix"], worker.tp_rank
            )
        else:
            state = all(isinstance(item, MambaSpec) for item in specs.values())
            sharded = state and all(shared_pcp_component_kind(item) == "head_state" for item in specs.values())
            pcp = getattr(worker, "pcp_size", 1) if sharded else 1
            layout = SharedPoolLayout(
                identity,
                _head_ownership(specs, worker.vllm_config, draft=draft),
                local_tp=worker.tp_size * pcp,
                store_tp=(extra["store_tp_size"] if store_tp is None else store_tp) * pcp,
                rank=worker.tp_rank * pcp + (worker.pcp_rank if pcp > 1 else 0),
                chunk_size=chunk_size,
                hash_block_size=worker.hash_block_size,
                cache_prefix=extra["cache_prefix"],
            )
            layout.register(tensors, config.num_blocks)
            layout.pcp_head_sharded = sharded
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

    def state_layout_for_source(self, layout, source):
        """Bind D's existing state views to this request's producer objects."""
        if not getattr(layout, "pcp_head_sharded", False) or source is None:
            return layout
        store_tp = self.worker.vllm_config.kv_transfer_config.kv_connector_extra_config["store_tp_size"]
        store_tp *= source.pcp_size
        if any(spec.shapes[1][0] * layout.local_tp % store_tp for spec in layout.specs.values()):
            raise ValueError("Producer TP x PCP must divide every global state head count")
        if layout.store_tp == store_tp:
            return layout
        identity = (id(layout), store_tp)
        with self._source_state_lock:
            if identity not in self._source_state_layouts:
                if store_tp < layout.local_tp or store_tp % layout.local_tp:
                    bound = PCPStateReadLayout(layout, store_tp)
                    self._source_state_layouts[identity] = bound
                    return bound
                bound = SharedPoolLayout(
                    layout.metadata,
                    layout.specs,
                    local_tp=layout.local_tp,
                    store_tp=store_tp,
                    rank=layout.rank,
                    chunk_size=layout.chunk_size,
                    hash_block_size=layout.hash_block_size,
                    cache_prefix=layout.cache_prefix,
                )
                bound.register(layout.registered_caches, layout.num_blocks)
                bound.pcp_head_sharded = True
                self._source_state_layouts[identity] = bound
            return self._source_state_layouts[identity]

    def owns_write(self, layout, key):
        """Elect one PCP/TP replica for an immutable attention object.

        Replicas use AscendStore's key-stable save mask. Head-sharded KDA
        objects already have distinct canonical shard IDs; every owner writes.
        DCP sequence shards still require a separate adapter.
        """
        pcp_size = getattr(self.worker, "pcp_size", 1)
        if getattr(layout, "pcp_head_sharded", False):
            return True  # Every TP-major/PCP-minor head partition is distinct.
        if pcp_size == 1:
            return not layout.replicated or layout.writer_rank == 0
        if (getattr(layout, "state", False) and not isinstance(layout, RequestStateLayout)) or any(
            get_spec_dcp_size(spec, self.worker.dcp_size) != 1 for spec in layout.specs.values()
        ):
            raise ValueError("Shared PCP replica election requires attention components with effective DCP=1")
        replicas = self.worker.tp_size // getattr(layout, "local_tp", 1)
        writer_count = pcp_size * replicas
        writer_rank = self.worker.pcp_rank * replicas + layout.writer_rank
        return zlib.crc32(key.encode("utf-8")) % writer_count == writer_rank

    def write_objects(self, layout, objects):
        # Preserve the existing no-PCP path, whose callers already skip TP
        # replicas before constructing physical ranges.
        if getattr(self.worker, "pcp_size", 1) == 1:
            return objects
        return tuple(plan for plan in objects if self.owns_write(layout, plan.key))

    def describe_groups(self, store_tp=None):
        if not self._registered:
            raise RuntimeError("Shared pool caches have not been registered")
        prefix_groups = set(self.layouts) | set(self.draft_layouts)
        state_groups = set(self.request_states) | set(self.draft_request_states)
        dcp_size = self.worker.vllm_config.parallel_config.decode_context_parallel_size
        components = []
        all_layouts = [(gid, layout, draft, layout.family) for gid, layout, draft in self.prefix_layouts(store_tp)]
        for draft, states in ((False, self.request_states), (True, self.draft_request_states)):
            all_layouts.extend((gid, layout, draft, layout.metadata.cache_family) for gid, layout in states.items())
        families = []
        head_layouts = {}
        pcp_encoding = []
        for gid, layout, draft, family in all_layouts:
            families.append((draft, gid, family))
            head_sharded = getattr(layout, "pcp_head_sharded", False)
            if head_sharded:
                head_layouts[draft, gid] = layout
            for owner, spec in layout.specs.items():
                component = dict(group_id=gid, owner=owner, is_draft=draft, **describe_shared_component(spec, dcp_size))
                if dcp_size == 1:
                    component["pcp_ownership"] = shared_pcp_component_kind(spec)
                    if isinstance(spec, MLAAttentionSpec):
                        pcp_encoding.append(
                            (gid, draft, owner, str(spec.kv_quant_mode), getattr(spec, "cache_sparse_sfa_hif8", False))
                        )
                    if head_sharded:
                        component["head_shards"] = layout.local_tp
                        component["global_state_heads"] = spec.shapes[1][0] * layout.local_tp
                components.append(component)
        replica_specs = [spec for _, layout, _, _ in all_layouts for spec in layout.specs.values()]
        pcp_replica_compatible = (
            dcp_size == 1
            and bool(replica_specs)
            and not state_groups
            and not any(draft for _, _, draft, _ in all_layouts)
            and all(shared_pcp_replica_spec(spec) for spec in replica_specs)
        )
        pcp_compatible = bool(components) and all(item.get("pcp_ownership") is not None for item in components)
        pcp_schema = None
        if pcp_compatible:
            # Only head-sharded states need a topology-independent family.
            logical = []
            for draft, gid, family in families:
                state = head_layouts.get((draft, gid))
                logical.append((draft, gid, state.global_state_schema() if state is not None else family))
            pcp_schema = hashlib.sha256(repr((sorted(logical), sorted(pcp_encoding))).encode()).hexdigest()
        return {
            "version": 1,
            "handoff_schema": hashlib.sha256(repr(sorted(families)).encode()).hexdigest(),
            "group_count": len(self.worker.kv_cache_config.kv_cache_groups),
            "target_groups": sorted(prefix_groups | state_groups),
            "prefix_groups": sorted(prefix_groups),
            "pcp_replica_compatible": pcp_replica_compatible,
            "pcp_compatible": pcp_compatible,
            "pcp_handoff_schema": pcp_schema,
            "components": sorted(components, key=lambda item: (item["group_id"], item["is_draft"], item["owner"])),
            "stateful": bool(state_groups)
            or any(
                isinstance(spec, MambaSpec) or getattr(spec, "tokens_per_state", 1) != 1
                for _, layout, _ in self.prefix_layouts()
                for spec in layout.specs.values()
            ),
        }

    def _chunks(self, request, *, writing):
        load = request.load_spec
        # Ordinary loads (including preemption recovery) must read the same
        # keys lookup() checked. PD restores use PoolPDWorker._plans directly.
        for gid, layout, draft in self.prefix_layouts(request.store_tp if writing else None):
            if writing and getattr(self.worker, "pcp_size", 1) == 1 and layout.replicated and layout.writer_rank != 0:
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
            for plan in (
                self.write_objects(layout, layout.objects(start, block, digest))
                if writing
                else layout.objects(start, block, digest)
            )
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
            chunk_keys = [
                key
                for shard in layout.local_shards
                if (key := layout.key(shard, digest)) not in seen and self.owns_write(layout, key)
            ]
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
