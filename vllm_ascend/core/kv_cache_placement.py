# SPDX-License-Identifier: Apache-2.0
from collections import defaultdict
from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass
from typing import Any

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionLayer
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheSpec, KVCacheTensor

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.quantization.utils import enable_fa_quant
from vllm_ascend.utils import calc_split_factor, enable_sfa, kv_cache_spec_uses_packed_sfa_main_cache

# One buffer for the current layer and one for the next layer's prefetch.
KVPP_SCRATCH_BUFFER_COUNT = 2


@dataclass(frozen=True)
class KVPPPhysicalCachePlan:
    """Complete logical topology and worker-local physical memory cost."""

    logical_cache_spec: dict[str, KVCacheSpec]
    layer_owner_ranks: dict[str, int]
    layer_bundles: dict[str, tuple[str, ...]]
    tensor_sizes: dict[str, tuple[int, ...]]
    kvpp_rank: int

    def get_num_blocks(self, available_bytes: int) -> int:
        persistent_bytes = 0
        scratch_bytes = 0
        for name, bundle in self.layer_bundles.items():
            _, size = build_kvpp_layer_layout(bundle, self.tensor_sizes, num_blocks=1)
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


def get_kvpp_attention_kv_dims(vllm_config: VllmConfig, layer_name: str, spec: KVCacheSpec) -> tuple[int, int]:
    if isinstance(spec, AscendMLAAttentionSpec):
        layer = get_layers_from_vllm_config(vllm_config, AttentionLayerBase, [layer_name])[layer_name]
        if isinstance(layer, MLAAttention):
            return layer.kv_lora_rank, layer.qk_rope_head_dim
        if isinstance(layer, CacheOnlyAttentionLayer):
            return spec.head_size, spec.head_size
        raise TypeError(f"Unsupported KVPP attention layer: {layer_name} ({type(layer).__name__}).")
    return spec.head_size, spec.head_size_v


def build_kvpp_buffer_sizes(
    vllm_config: VllmConfig, logical_spec: dict[str, KVCacheSpec]
) -> dict[str, tuple[int, ...]]:
    result = {}
    for name, spec in logical_spec.items():
        sizes = []
        if isinstance(spec, AscendSFAIndexerCacheSpec):
            elements = spec.sfa_dcp_replicated_indexer_size * spec.block_size * spec.num_kv_heads
            sizes.append(elements * spec.head_size * get_dtype_size(spec.dtype))
            if spec.scale_dim:
                sizes.append(elements * spec.scale_dim * get_dtype_size(spec.scale_dtype))
        elif isinstance(spec, AscendMLAAttentionSpec) and kv_cache_spec_uses_packed_sfa_main_cache(spec):
            sizes.append(spec.page_size_bytes)
        else:
            dims = list(get_kvpp_attention_kv_dims(vllm_config, name, spec))
            if not enable_sfa(vllm_config) and enable_fa_quant(vllm_config):
                factors = vllm_config.quant_config.get_kv_quant_split_factor(name, dims)
            else:
                factors = calc_split_factor(dims)
            sizes.extend(int(spec.page_size_bytes // factor) for factor in factors)
        result[name] = tuple(sizes)
    return result


def build_kvpp_layer_layout(
    cache_names: tuple[str, ...], tensor_sizes: dict[str, tuple[int, ...]], num_blocks: int
) -> tuple[dict[str, tuple[tuple[int, int], ...]], int]:
    cursor = 0
    layout = {}
    for name in cache_names:
        parts = []
        for size_per_block in tensor_sizes[name]:
            size = num_blocks * size_per_block
            parts.append((cursor, size))
            cursor += size
        layout[name] = tuple(parts)
    return layout, cursor


def register_kvpp_draft_layers(
    vllm_config: VllmConfig, model_runner: Any, cache_names: Iterable[str], *, is_last_pp_rank: bool
) -> None:
    """Record loader-discovered ownership on this worker's cache modules."""
    spec = vllm_config.speculative_config
    if spec is None or not spec.use_eagle():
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
    if spec is None or not spec.use_eagle():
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
    worker_spec: dict[str, KVCacheSpec],
    kvpp_rank: int,
) -> KVPPPhysicalCachePlan:
    """Keep upstream's logical group while budgeting actual allocations."""
    logical_spec = dict(worker_spec)
    if (
        any(not isinstance(spec, FullAttentionSpec) for spec in logical_spec.values())
        or len({spec.block_size for spec in logical_spec.values()}) > 1
    ):
        raise ValueError("KVPP requires one full-attention cache group with a common block size.")
    return KVPPPhysicalCachePlan(
        logical_cache_spec=logical_spec,
        layer_owner_ranks=map_kvpp_layers_to_owners(vllm_config, logical_spec),
        layer_bundles=build_layer_cache_bundles(logical_spec, find_draft_layers(vllm_config, logical_spec)),
        tensor_sizes=build_kvpp_buffer_sizes(vllm_config, logical_spec),
        kvpp_rank=kvpp_rank,
    )


_KVPP_ALLOCATION_PLAN_ATTR = "_kvpp_allocation_plan"


def get_kvpp_allocation_plan(config: KVCacheConfig | None) -> KVPPPhysicalCachePlan | None:
    """Return the KVPP allocation plan attached to a worker KVCacheConfig, if any."""
    if config is None:
        return None
    return getattr(config, _KVPP_ALLOCATION_PLAN_ATTR, None)


def build_kvpp_kv_cache_tensors(plan: KVPPPhysicalCachePlan, num_blocks: int) -> tuple[KVCacheTensor, ...]:
    """Place KVPP persistent, scratch, and draft bundles inside one device backing."""
    if num_blocks <= 0 or not plan.layer_bundles:
        return ()

    layouts = {
        name: build_kvpp_layer_layout(bundle, plan.tensor_sizes, num_blocks)
        for name, bundle in plan.layer_bundles.items()
    }
    scratch_size = max((size for name, (_, size) in layouts.items() if name in plan.layer_owner_ranks), default=0)
    cursor = KVPP_SCRATCH_BUFFER_COUNT * scratch_size if scratch_size else 0
    bundle_offsets: dict[str, int] = {}
    target_index = 0
    for name, (_, size) in layouts.items():
        owner = plan.layer_owner_ranks.get(name)
        if owner is None or owner == plan.kvpp_rank:
            bundle_offsets[name] = cursor
            cursor += size
        else:
            bundle_offsets[name] = (target_index % KVPP_SCRATCH_BUFFER_COUNT) * scratch_size
        if owner is not None:
            target_index += 1

    backing_size = cursor
    tensors: list[KVCacheTensor] = []
    for name, (layout, _) in layouts.items():
        base = bundle_offsets[name]
        for cache_name, parts in layout.items():
            spec = plan.logical_cache_spec[cache_name]
            entry_offset = parts[0][0]
            entry_bytes = sum(length for _, length in parts)
            expected_bytes = num_blocks * spec.page_size_bytes
            if entry_bytes != expected_bytes:
                raise ValueError(
                    f"KVPP layout size mismatch for {cache_name}: got {entry_bytes} bytes, expected {expected_bytes}."
                )
            tensors.append(
                KVCacheTensor(
                    size=backing_size,
                    layers=[cache_name],
                    offset=base + entry_offset,
                    layer_stride=0,
                    block_stride=spec.page_size_bytes,
                )
            )
    return tuple(tensors)


def apply_kvpp_kv_cache_plan(config: KVCacheConfig, plan: KVPPPhysicalCachePlan) -> KVCacheConfig:
    """Return a copy of config whose KVCacheTensor descriptors materialize plan."""
    worker_config = copy(config)
    worker_config.kv_cache_tensors = list(build_kvpp_kv_cache_tensors(plan, config.num_blocks))
    setattr(worker_config, _KVPP_ALLOCATION_PLAN_ATTR, plan)
    return worker_config
