# SPDX-License-Identifier: Apache-2.0
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheTensor,
)

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.attention.kv_cache_compat import FullAttentionSpec
from vllm_ascend.attention.kv_cache_interface import (
    AscendGQASpec,
    AscendSFAIndexerCacheSpec,
)
from vllm_ascend.utils import (
    speculator_uses_target_hidden_states,
)

if TYPE_CHECKING:
    pass

# One buffer for the current layer and one for the next layer's prefetch.
KVPP_SCRATCH_BUFFER_COUNT = 2


def expand_layerwise_aliases(config: KVCacheConfig) -> list[KVCacheTensor]:
    """Represent a shared slot with one positive-stride descriptor per alias."""
    tensors = []
    for tensor in config.kv_cache_tensors:
        if tensor.layer_stride:
            tensors.append(tensor)
        else:
            tensors.extend(
                replace(tensor, layers=[name], layer_stride=tensor.block_stride * config.num_blocks)
                for name in tensor.layers
            )
    return tensors


def get_layer_kv_cache_specs(
    kv_cache_config: KVCacheConfig,
    shared_layers: Collection[str] = (),
) -> dict[str, KVCacheSpec]:
    return {
        name: spec
        for group in kv_cache_config.kv_cache_groups
        for name, spec in group.kv_cache_specs.items()
        if name not in shared_layers
    }


def bundle_bytes(bundle: tuple[str, ...], specs: Mapping[str, KVCacheSpec], num_blocks: int = 1) -> int:
    """Return total byte span of one KVPP layer bundle across ``num_blocks``."""
    return num_blocks * sum(specs[name].page_size_bytes for name in bundle)


@dataclass(frozen=True)
class KVPPPhysicalCachePlan:
    """Complete logical topology and worker-local physical memory cost."""

    logical_cache_spec: dict[str, KVCacheSpec]
    layer_owner_ranks: dict[str, int]
    layer_bundles: dict[str, tuple[str, ...]]
    kvpp_rank: int

    def get_num_blocks(self, available_bytes: int) -> int:
        persistent_bytes = 0
        scratch_bytes = 0
        for name, bundle in self.layer_bundles.items():
            size = bundle_bytes(bundle, self.logical_cache_spec)
            owner = self.layer_owner_ranks.get(name)
            if owner is None or owner == self.kvpp_rank:
                persistent_bytes += size
            if owner is not None:
                scratch_bytes = max(scratch_bytes, size)
        bytes_per_block = persistent_bytes + KVPP_SCRATCH_BUFFER_COUNT * scratch_bytes
        return available_bytes // bytes_per_block if bytes_per_block else 0


def build_layer_cache_bundles(
    cache_spec: dict[str, KVCacheSpec], draft_layers: set[str] | None = None
) -> dict[str, tuple[str, ...]]:
    draft_layers = draft_layers or set()
    by_index: dict[int, list[str]] = defaultdict(list)
    for name in sorted(
        (name for name in cache_spec if name not in draft_layers),
        key=lambda name: (extract_layer_index(name), isinstance(cache_spec[name], AscendSFAIndexerCacheSpec), name),
    ):
        by_index[extract_layer_index(name)].append(name)
    bundles = {names[0]: tuple(names) for names in by_index.values()}
    # Draft names may reuse target indices or have no numeric index at all.
    bundles.update({name: (name,) for name in sorted(draft_layers)})
    return bundles


def register_kvpp_draft_layers(
    vllm_config: VllmConfig, model_runner: Any, cache_names: Iterable[str], *, is_last_pp_rank: bool
) -> None:
    """Record loader-discovered ownership on this worker's cache modules."""
    spec = vllm_config.speculative_config
    if spec is None or not speculator_uses_target_hidden_states(spec):
        return
    if not is_last_pp_rank:
        draft_names = set()
    else:
        proposer = getattr(model_runner, "speculator", None)
        names = getattr(proposer, "draft_attn_layer_names", None)
        if names is None:
            raise ValueError("KVPP requires draft cache layer names from the loaded proposer.")
        draft_names = set(names)
    context = vllm_config.compilation_config.static_forward_context
    shared = getattr(model_runner, "shared_kv_cache_layers", {})
    for name in draft_names:
        source = shared.get(name) or getattr(context.get(name), "kv_sharing_target_layer_name", None)
        if source is not None and source not in draft_names:
            raise ValueError("KVPP does not support draft layers sharing target KV caches.")
    for name in cache_names:
        context[name]._kvpp_is_draft = name in draft_names


def find_draft_layers(vllm_config: VllmConfig, local_layer_names: Iterable[str]) -> set[str]:
    """Read exact worker-local ownership, never infer it from layer indices."""
    spec = vllm_config.speculative_config
    if spec is None or not speculator_uses_target_hidden_states(spec):
        return set()
    context = vllm_config.compilation_config.static_forward_context
    result = set()
    for name in local_layer_names:
        layer = context.get(name)
        if layer is None or not hasattr(layer, "_kvpp_is_draft"):
            raise ValueError(f"KVPP draft ownership has not been initialized for {name}.")
        if layer._kvpp_is_draft:
            result.add(name)
    return result


def map_kvpp_layers_to_owners(vllm_config: VllmConfig, local_layer_names: Iterable[str]) -> dict[str, int]:
    """Partition PP-local Target KV layers across KVPP ranks.

    ``local_layer_names`` must already be PP-local (typically the keys of the
    current worker's cache spec). Draft layers retain their original TP-local
    allocation and are therefore absent from the returned owner mapping.
    """
    kvpp_size = KVPPConfig.from_vllm_config(vllm_config).size
    # Workers are separate Python processes and may receive layer names from
    # sets or differently ordered dictionaries. Keep both owner insertion
    # order and per-layer cache-bundle order identical on every rank.
    local_layer_names = tuple(local_layer_names)
    draft_layers = find_draft_layers(
        vllm_config,
        local_layer_names,
    )
    layers_by_index: dict[int, list[str]] = defaultdict(list)
    for layer_name in sorted(local_layer_names):
        if layer_name not in draft_layers:
            layers_by_index[extract_layer_index(layer_name)].append(layer_name)

    layer_indices = sorted(layers_by_index)
    base, remainder = divmod(len(layer_indices), kvpp_size)
    layer_owner_ranks: dict[str, int] = {}
    offset = 0
    for owner_rank in range(kvpp_size):
        partition_size = base + int(owner_rank < remainder)
        for layer_index in layer_indices[offset : offset + partition_size]:
            for layer_name in layers_by_index[layer_index]:
                layer_owner_ranks[layer_name] = owner_rank
        offset += partition_size
    return layer_owner_ranks


def create_kvpp_cache_allocation_plan(
    vllm_config: VllmConfig,
    worker_configs: Mapping[str, KVCacheLayerConfig],
    kvpp_rank: int,
) -> KVPPPhysicalCachePlan:
    """Keep upstream's logical group while budgeting actual allocations."""
    logical_spec = {name: config.spec for name, config in worker_configs.items()}

    def is_full_layout(config: KVCacheLayerConfig) -> bool:
        return config.manager_cls is FullAttentionManager and isinstance(config.spec, AttentionSpec)

    if (
        any(not is_full_layout(config) for config in worker_configs.values())
        or len({spec.block_size for spec in logical_spec.values()}) > 1
    ):
        raise ValueError("KVPP requires one full-attention cache group with a common block size.")
    return KVPPPhysicalCachePlan(
        logical_cache_spec=logical_spec,
        layer_owner_ranks=map_kvpp_layers_to_owners(vllm_config, logical_spec),
        layer_bundles=build_layer_cache_bundles(logical_spec, find_draft_layers(vllm_config, logical_spec)),
        kvpp_rank=kvpp_rank,
    )


_KVPP_ALLOCATION_PLAN_ATTR = "_kvpp_allocation_plan"


def get_kvpp_allocation_plan(config: KVCacheConfig | None) -> KVPPPhysicalCachePlan | None:
    """Return the KVPP allocation plan attached to a worker KVCacheConfig, if any."""
    if config is None:
        return None
    return getattr(config, _KVPP_ALLOCATION_PLAN_ATTR, None)


def build_kvpp_kv_cache_tensors(plan: KVPPPhysicalCachePlan, num_blocks: int) -> tuple[KVCacheTensor, ...]:
    """Place KVPP persistent, draft, and trailing scratch bundles in one backing.

    Persistent owned and draft bundles start at offset 0 so the first registered
    persistent region inherits the backing buffer's 2 MiB base alignment.
    """
    if num_blocks <= 0 or not plan.layer_bundles:
        return ()

    bundle_sizes = {
        name: bundle_bytes(bundle, plan.logical_cache_spec, num_blocks) for name, bundle in plan.layer_bundles.items()
    }
    scratch_size = max((size for name, size in bundle_sizes.items() if name in plan.layer_owner_ranks), default=0)
    cursor = 0
    bundle_offsets: dict[str, int] = {}
    for name, size in bundle_sizes.items():
        owner = plan.layer_owner_ranks.get(name)
        if owner is None or owner == plan.kvpp_rank:
            bundle_offsets[name] = cursor
            cursor += size

    scratch_base = cursor
    target_index = 0
    for name in bundle_sizes:
        owner = plan.layer_owner_ranks.get(name)
        if owner is not None:
            if owner != plan.kvpp_rank:
                bundle_offsets[name] = scratch_base + (target_index % KVPP_SCRATCH_BUFFER_COUNT) * scratch_size
            target_index += 1

    backing_size = scratch_base + KVPP_SCRATCH_BUFFER_COUNT * scratch_size
    tensors: list[KVCacheTensor] = []
    for name, bundle in plan.layer_bundles.items():
        entry_offset = bundle_offsets[name]
        for cache_name in bundle:
            spec = plan.logical_cache_spec[cache_name]
            entry_bytes = num_blocks * spec.page_size_bytes
            tensors.append(
                KVCacheTensor(
                    size=backing_size,
                    layers=[cache_name],
                    offset=entry_offset,
                    layer_stride=entry_bytes,
                    block_stride=spec.page_size_bytes,
                )
            )
            entry_offset += entry_bytes
    return tuple(tensors)


def apply_kvpp_kv_cache_plan(config: KVCacheConfig, plan: KVPPPhysicalCachePlan) -> KVCacheConfig:
    """Return a copy of config whose KVCacheTensor descriptors materialize plan."""
    worker_config = copy(config)
    worker_config.kv_cache_tensors = list(build_kvpp_kv_cache_tensors(plan, config.num_blocks))
    setattr(worker_config, _KVPP_ALLOCATION_PLAN_ATTR, plan)
    return worker_config


@contextmanager
def ascend_kv_cache_init(vllm_model_runner: Any, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, device: Any):
    """Inject transfer buffer alignment and bind split component views before connector registration."""
    from vllm_ascend.attention.kv_cache_interface import bind_ascend_kv_caches
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import KV_CACHE_BUFFER_ALIGNMENT
    from vllm_ascend.distributed.kv_transfer.utils.utils import allocate_transfer_buffer
    from vllm_ascend.utils import is_hisparse_ascendstore_enabled

    needs_aligned_transfer = vllm_config.kv_transfer_config is not None and not is_hisparse_ascendstore_enabled(
        vllm_config, kv_cache_config
    )
    original_init = vllm_model_runner.init_kv_cache
    original_get_connector = getattr(vllm_model_runner, "get_kv_connector", None)
    bound_kv_caches: dict[str, Any] | None = None

    def _init_and_bind(forward_context, cfg, dev, kernel_block_sizes, vcfg, *args, allocate=None, **kwargs):
        nonlocal bound_kv_caches
        if needs_aligned_transfer and allocate is None:
            allocate = lambda size: allocate_transfer_buffer(size, KV_CACHE_BUFFER_ALIGNMENT, device)
        kv_caches_dict = original_init(
            forward_context,
            cfg,
            dev,
            kernel_block_sizes,
            vcfg,
            *args,
            allocate=allocate,
            **kwargs,
        )
        # Split 4D pages into backend component views once here so layers,
        # kv_block_zeroer, and get_kv_connector all see the same tuples, while
        # returning the original tensor mapping to upstream initialize_kv_cache
        # so its ``cache.device == self.device`` filter never hits tuples.
        bound_kv_caches = bind_ascend_kv_caches(kv_caches_dict, forward_context, cfg, vllm_config=vcfg)
        return kv_caches_dict

    def _get_connector(vcfg, cfg, caches, *args, **kwargs):
        assert original_get_connector is not None
        return original_get_connector(
            vcfg, cfg, bound_kv_caches if bound_kv_caches is not None else caches, *args, **kwargs
        )

    vllm_model_runner.init_kv_cache = _init_and_bind
    if original_get_connector is not None:
        vllm_model_runner.get_kv_connector = _get_connector
    try:
        yield
    finally:
        vllm_model_runner.init_kv_cache = original_init
        if original_get_connector is not None:
            vllm_model_runner.get_kv_connector = original_get_connector


def sync_contiguous_plane_copy_views(runner: Any) -> None:
    """Replace flat pages in runner.kv_caches with device-resident contiguous component views."""
    if not (hasattr(runner, "kv_caches") and hasattr(runner, "kv_caches_by_layer")):
        return
    context = runner.compilation_config.static_forward_context
    num_blocks = getattr(getattr(runner, "kv_cache_config", None), "num_blocks", 0)
    by_id: dict[int, tuple[torch.Tensor, ...]] = {}
    for name, page in runner.kv_caches_by_layer.items():
        bound = getattr(context.get(name), "kv_cache", None)
        if not (isinstance(bound, tuple) and len(bound) > 1 and isinstance(page, torch.Tensor)):
            continue
        # Keep only device-resident, block-indexed KV views; never pull CPU
        # host mirrors, topk scratch buffers, or None entries from offload
        # tuples into runner.kv_caches.
        device_views = tuple(
            t
            for t in bound
            if isinstance(t, torch.Tensor)
            and t.device == page.device
            and t.is_contiguous()
            and t.ndim >= 1
            and num_blocks > 0
            and t.shape[0] % num_blocks == 0
        )
        if (
            len(device_views) > 1
            and device_views[0].stride(0) * device_views[0].element_size() < page.stride(0) * page.element_size()
        ):
            by_id[id(page)] = device_views
    if by_id:
        runner.kv_caches = [t for page in runner.kv_caches for t in by_id.get(id(page), (page,))]
