from collections.abc import Iterable
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.worker.utils import AttentionGroup, map_kv_caches_to_kernel_blocks

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import (
    create_kv_cache_runtime_view,
    has_contiguous_cache_in_cross_group_slot,
    uses_contiguous_cache_components,
)


def bind_kv_cache_to_layers(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
) -> None:
    """Bind KV cache views onto layers.

    Single-tensor upstream views (e.g. MambaBase, CircularBuffer, HiddenState)
    and layers declaring ``binds_materialized_kv_cache = True`` run
    ``layer.bind_kv_cache``. Pre-materialized tuple views route through
    ``kv_cache_adapter`` when registered, or assign ``layer.kv_cache`` directly.
    """
    for layer_name, kv_cache in kv_caches.items():
        layer = forward_context[layer_name]
        if getattr(layer, "binds_materialized_kv_cache", False) is True or (
            isinstance(kv_cache, torch.Tensor) and hasattr(layer, "bind_kv_cache")
        ):
            layer.bind_kv_cache(kv_cache)
        elif (adapter := getattr(layer, "kv_cache_adapter", None)) is not None:
            adapter(layer, kv_cache)
        else:
            layer.kv_cache = kv_cache


def bind_kv_caches(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    attn_groups: Iterable[AttentionGroup] = (),
) -> dict[str, Any]:
    """Map kernel blocks via vLLM, build Ascend runtime views, and bind layers.

    - Backends without ``get_runtime_shapes_and_dtypes`` (e.g. Mamba/GDN/KDA,
      CircularBuffer, HiddenState) pass directly through upstream
      ``map_kv_caches_to_kernel_blocks`` and ``layer.bind_kv_cache``.
    - Backends with ``get_runtime_shapes_and_dtypes`` reuse upstream
      ``map_kv_caches_to_kernel_blocks`` for block-outermost layouts and
      materialize component views via ``create_kv_cache_runtime_view``.
    - ``kv_caches`` retains upstream's standardized ``KVCacheViews`` (or dict) contract.
    """
    groups = list(attn_groups)
    shared_layers = {
        name: target
        for name, layer in forward_context.items()
        if (target := getattr(layer, "kv_sharing_target_layer_name", None))
    }
    for name, target in shared_layers.items():
        if target in kv_caches:
            kv_caches[name] = kv_caches[target]

    if getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None:
        single_caches = {
            name: cache
            for name, cache in kv_caches.items()
            if name in forward_context and isinstance(cache, torch.Tensor)
        }
        mapped = map_kv_caches_to_kernel_blocks(single_caches, groups)
        bind_kv_cache_to_layers(
            {name: mapped.get(name, cache) for name, cache in kv_caches.items() if name in forward_context},
            forward_context,
        )
        return kv_caches

    if not kv_cache_config.kv_cache_tensors:
        return kv_caches

    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    bindable_raw = {name: kv_caches[name] for name in kv_caches if name in forward_context}
    # Mamba/upstream layers and block-outermost packed groups map via upstream;
    # layer-compact Ascend backends split manager blocks in create_kv_cache_runtime_view.
    mappable_groups = [
        group
        for group in groups
        if layout.is_block_outermost or getattr(group.backend, "get_runtime_shapes_and_dtypes", None) is None
    ]
    bindable: dict[str, Any] = map_kv_caches_to_kernel_blocks(bindable_raw, mappable_groups)

    num_blocks_by_layer = {
        name: kv_cache_config.num_blocks_of(tensor)
        for tensor in kv_cache_config.kv_cache_tensors
        for name in tensor.layers
    }
    attn_group_by_layer = {name: group for group in groups for name in group.layer_names}

    layer_specs: dict[str, KVCacheSpec] = {}
    layer_backends: dict[str, Any] = {}
    layer_kbs: dict[str, int | None] = {}
    for kv_cache_group in kv_cache_config.kv_cache_groups:
        for name, spec in get_group_layer_layouts(kv_cache_group, excluded_layers=shared_layers).items():
            if name not in bindable:
                continue
            backend = forward_context[name].get_attn_backend()
            if getattr(backend, "get_runtime_shapes_and_dtypes", None) is None:
                continue
            layer_specs[name] = spec
            layer_backends[name] = backend
            attn_group = attn_group_by_layer.get(name)
            if attn_group is not None and attn_group.kernel_block_size is not None:
                layer_kbs[name] = attn_group.kernel_block_size
            else:
                ratio = kv_caches[name].shape[0] // num_blocks_by_layer[name]
                layer_kbs[name] = spec.block_size // ratio

    if has_contiguous_cache_in_cross_group_slot(
        kv_cache_config,
        layout,
        layer_specs=layer_specs,
        layer_backends=layer_backends,
        layer_kernel_block_sizes=layer_kbs,
        forward_context=forward_context,
        vllm_config=vllm_config,
    ):
        raise ValueError("Contiguous KV cache components cannot share a cross-group slot with incompatible layouts.")

    for name, spec in layer_specs.items():
        backend = layer_backends[name]
        num_blocks = num_blocks_by_layer[name]
        kbs = layer_kbs[name]
        shapes, dtypes = backend.get_runtime_shapes_and_dtypes(spec, num_blocks, layout=layout, kernel_block_size=kbs)
        attn_group = attn_group_by_layer.get(name)
        bindable[name] = create_kv_cache_runtime_view(
            bindable[name],
            spec,
            shapes,
            dtypes,
            num_blocks=num_blocks,
            contiguous=uses_contiguous_cache_components(
                backend, spec, layer=forward_context[name], vllm_config=vllm_config
            ),
            kernel_block_stride=attn_group.kernel_block_stride if attn_group is not None else 0,
            layer_name=name,
            kernel_block_size=kbs,
        )

    for name, target in shared_layers.items():
        if target in bindable:
            bindable[name] = bindable[target]

    bind_kv_cache_to_layers(bindable, forward_context)
    return kv_caches
