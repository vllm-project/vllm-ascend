from collections.abc import Iterable, Mapping
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheSpec
from vllm.v1.worker.utils import AttentionGroup, map_kv_caches_to_kernel_blocks, select_common_block_size

from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import (
    AscendSFAIndexerCacheSpec,
    create_kv_cache_runtime_view,
    has_contiguous_cache_in_cross_group_slot,
    uses_contiguous_cache_components,
)
from vllm_ascend.core.kv_cache_placement import get_kvpp_allocation_plan
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_layout,
)
from vllm_ascend.models.hy_v4_flash.attention import AscendHYV4FlashAttention
from vllm_ascend.worker.v2.attn_utils import _get_layer_kv_cache_specs

_UNPACKING_LAYERS: tuple[type[Any], ...] = (
    DeepseekV41CacheLayer,
    AscendHYV4FlashAttention,
)


def _bind_materialized_layer(layer: Any, kv_cache: Any) -> None:
    if isinstance(layer, _UNPACKING_LAYERS) or getattr(layer, "binds_materialized_kv_cache", False) is True:
        layer.bind_kv_cache(kv_cache)
    elif (adapter := getattr(layer, "kv_cache_adapter", None)) is not None:
        adapter(layer, kv_cache)
    else:
        layer.kv_cache = kv_cache


def bind_kv_cache_to_layers(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
) -> None:
    """Bind pre-materialized KV cache views onto layers (310P & HiSparse)."""
    for layer_name, kv_cache in kv_caches.items():
        layer = forward_context[layer_name]
        if isinstance(layer, MambaBase) and isinstance(kv_cache, torch.Tensor):
            layer.bind_kv_cache(kv_cache)
        else:
            _bind_materialized_layer(layer, kv_cache)


def _can_upstream_map_kernel_blocks(
    group: AttentionGroup,
    kv_caches: Mapping[str, Any],
) -> bool:
    """Whether upstream map_kv_caches_to_kernel_blocks can map this AttentionGroup."""
    if group.kernel_block_size is None:
        return False
    spec = group.kv_cache_spec
    kernel_rows = spec.get_num_kernel_states(group.kernel_block_size)
    for name in group.layer_names:
        cache = kv_caches.get(name)
        if not isinstance(cache, torch.Tensor) or cache.ndim < 2 or cache.shape[-2] == kernel_rows:
            continue
        if (spec.tokens_per_state <= 1 and spec.uses_slot_mapping) or cache.shape[1] != 1:
            return False
    return True


def bind_kv_caches(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    attn_groups: Iterable[AttentionGroup] = (),
) -> dict[str, Any]:
    """Map kernel blocks via vLLM, build Ascend runtime views, and bind layers.

    - Backends without ``get_runtime_shapes_and_dtypes`` (e.g. Mamba/GDN/KDA,
      CircularBuffer, HiddenState) run upstream ``map_kv_caches_to_kernel_blocks``
      and ``layer.bind_kv_cache(mapped_cache)`` directly.
    - Backends with ``get_runtime_shapes_and_dtypes`` reuse upstream
      ``map_kv_caches_to_kernel_blocks`` when eligible (including packed
      block-outermost caches with ``kernel_block_stride``) and materialize
      component views via ``create_kv_cache_runtime_view``.
    - ``kv_caches`` retains upstream's standardized ``KVCacheViews`` contract.
    """
    groups = list(attn_groups)
    shared_layers = {
        layer_name: target
        for layer_name, layer in forward_context.items()
        if (target := getattr(layer, "kv_sharing_target_layer_name", None))
    }
    for layer_name, target in shared_layers.items():
        if target in kv_caches:
            kv_caches[layer_name] = kv_caches[target]

    if getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None:
        hisparse_groups = [g for g in groups if not isinstance(g.kv_cache_spec, AscendSFAIndexerCacheSpec)]
        single_caches = {
            name: cache
            for name, cache in kv_caches.items()
            if name in forward_context and isinstance(cache, torch.Tensor)
        }
        mapped = map_kv_caches_to_kernel_blocks(single_caches, hisparse_groups)
        bindable = {name: mapped.get(name, cache) for name, cache in kv_caches.items() if name in forward_context}
        bind_kv_cache_to_layers(bindable, forward_context)
        return kv_caches

    if not kv_cache_config.kv_cache_tensors:
        return kv_caches

    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    if not layout.is_block_compact:
        raise ValueError(
            "Unified KV cache requires a block-compact layout (LBNHC, LBHNC, BLNHC, or BLHNC), "
            f"got {layout.name}."
        )
    if layout.is_block_outermost and any(t.layer_stride == 0 for t in kv_cache_config.kv_cache_tensors):
        raise ValueError("Block-outermost KV cache descriptors require a positive layer_stride.")
    if layout.is_block_outermost and get_kvpp_allocation_plan(kv_cache_config) is not None:
        raise ValueError("KVPP does not support block-outermost KV cache layouts.")
    sizes = {descriptor.size for descriptor in kv_cache_config.kv_cache_tensors}
    if len(sizes) != 1:
        raise ValueError("Unified KV cache descriptors must share one backing allocation.")
    if kv_cache_config.num_blocks <= 0 or sizes.pop() <= 0:
        raise ValueError("Unified KV cache requires positive block count and backing size.")
    if get_layerwise_reuse_layout(kv_cache_config) is not None and (
        not layout.is_layer_compact
        or any(
            not getattr(spec, "supports_layerwise_reuse", True)
            for spec in _get_layer_kv_cache_specs(kv_cache_config).values()
        )
    ):
        raise ValueError("The requested cache layout does not support layerwise cache reuse.")

    num_blocks_by_layer = {
        name: kv_cache_config.num_blocks_of(descriptor)
        for descriptor in kv_cache_config.kv_cache_tensors
        for name in descriptor.layers
    }
    group_kbs = getattr(kv_caches, "kernel_block_sizes", None)
    attn_group_by_layer = {name: group for group in groups for name in group.layer_names}

    layer_specs: dict[str, KVCacheSpec] = {}
    layer_backends: dict[str, Any] = {}
    layer_kernel_block_sizes: dict[str, int | None] = {}
    for group_id, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
        for name, layer_spec in get_group_layer_layouts(kv_cache_group, excluded_layers=shared_layers).items():
            if name not in forward_context or name not in kv_caches:
                continue
            backend = forward_context[name].get_attn_backend()
            layer_specs[name] = layer_spec
            layer_backends[name] = backend
            attn_group = attn_group_by_layer.get(name)
            if attn_group is not None and attn_group.kernel_block_size is not None:
                kbs: int | None = attn_group.kernel_block_size
            else:
                sample = kv_caches[name]
                num_blocks = num_blocks_by_layer[name]
                if group_kbs is not None and group_id < len(group_kbs):
                    base_kbs = group_kbs[group_id]
                else:
                    ratio = sample.shape[0] // num_blocks if sample.ndim >= 1 and num_blocks > 0 else 1
                    base_kbs = layer_spec.block_size // max(ratio, 1)
                if (
                    attn_group is None
                    and isinstance(layer_spec, AttentionSpec)
                    and layer_spec.has_layer_views
                    and sample.stride(0) * sample.element_size() <= layer_spec.page_size_bytes
                ):
                    try:
                        kbs = select_common_block_size(base_kbs, [backend], [layer_spec], layer_names=[[name]])
                    except ValueError:
                        kbs = base_kbs
                else:
                    kbs = base_kbs
            layer_kernel_block_sizes[name] = kbs

    if layout.is_block_outermost and any(
        uses_contiguous_cache_components(
            layer_backends[name], layer_specs[name], layer=forward_context[name], vllm_config=vllm_config
        )
        for name in layer_specs
    ):
        raise ValueError("Contiguous cache components are incompatible with block-outermost layouts.")

    if has_contiguous_cache_in_cross_group_slot(
        kv_cache_config,
        layout,
        layer_specs=layer_specs,
        layer_backends=layer_backends,
        layer_kernel_block_sizes=layer_kernel_block_sizes,
        forward_context=forward_context,
        vllm_config=vllm_config,
    ):
        raise ValueError("Contiguous KV cache components cannot share a cross-group slot with incompatible layouts.")

    bindable_raw = {name: kv_caches[name] for name in kv_caches if name in forward_context}
    mappable_groups = [
        group
        for group in groups
        if getattr(group.backend, "get_runtime_shapes_and_dtypes", None) is None
        or _can_upstream_map_kernel_blocks(group, bindable_raw)
    ]
    mapped_caches = map_kv_caches_to_kernel_blocks(bindable_raw, mappable_groups)

    materialized: dict[str, tuple[torch.Tensor, ...]] = {}
    for name, layer_spec in layer_specs.items():
        layer = forward_context[name]
        backend = layer_backends[name]
        get_shapes_and_dtypes = getattr(backend, "get_runtime_shapes_and_dtypes", None)
        if get_shapes_and_dtypes is None:
            layer.bind_kv_cache(mapped_caches[name])
            continue

        num_blocks = num_blocks_by_layer[name]
        kernel_block_size = layer_kernel_block_sizes[name]
        cache_shapes, dtypes = get_shapes_and_dtypes(
            layer_spec,
            num_blocks,
            layout=layout,
            kernel_block_size=kernel_block_size,
        )
        attn_group = attn_group_by_layer.get(name)
        components = create_kv_cache_runtime_view(
            mapped_caches[name],
            layer_spec,
            cache_shapes,
            dtypes,
            num_blocks=num_blocks,
            contiguous=uses_contiguous_cache_components(backend, layer_spec, layer=layer, vllm_config=vllm_config),
            kernel_block_stride=attn_group.kernel_block_stride if attn_group is not None else 0,
            layer_name=name,
            kernel_block_size=kernel_block_size,
        )
        materialized[name] = components
        _bind_materialized_layer(layer, components)

    for layer_name, target in shared_layers.items():
        if layer_name not in forward_context:
            continue
        if target in materialized:
            _bind_materialized_layer(forward_context[layer_name], materialized[target])
        elif layer_name in mapped_caches:
            forward_context[layer_name].bind_kv_cache(mapped_caches[layer_name])

    return kv_caches
