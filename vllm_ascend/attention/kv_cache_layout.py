# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Layout contracts across the lifetime of an Ascend KV cache.

* Planning: KVCacheSpec describes storage requirements and KVCacheGroup
  describes manager policy. A request for contiguous components can still
  be constrained by shared backing.
* Allocation: KVCacheTensor assigns byte ranges and layer offsets.
  KVCacheLayout describes axis order, not whether components form planes.
* Execution: attention uses the views bound to the layer. Block copies use
  bound_component_planes for verified planes and Core pages otherwise.
* Transfer: resolve_connector_kv_caches validates transfer views against
  the current allocation. Kernel views can have a different axis order.
"""

from dataclasses import replace

import torch
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import KVCacheLayerConfig, KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.core.kv_cache_protocols import BackendLayout, ComponentPreference


def plan_component_layouts(
    vllm_config: VllmConfig, configs: dict[str, KVCacheLayerConfig]
) -> dict[str, KVCacheLayerConfig]:
    """Ask each backend for its storage requirements before Core grouping.

    Model grouping can constrain packing further. Binding may reject unsafe
    shared or strided storage, but never re-evaluates backend policy.
    """
    layers = getattr(getattr(vllm_config, "compilation_config", None), "static_forward_context", {})
    planned = configs.copy()
    for name, config in configs.items():
        layer = layers.get(name)
        get_backend = getattr(layer, "get_attn_backend", None)
        if get_backend is None:
            continue
        resolve: BackendLayout | None = getattr(get_backend(), "resolve_kv_cache_spec", None)
        if resolve is None:
            continue
        spec = resolve(layer, vllm_config, config.spec)
        if spec is not config.spec:
            planned[name] = replace(config, spec=spec)
    return planned


def uses_contiguous_cache_components(backend, spec: KVCacheSpec) -> bool:
    hook: bool | ComponentPreference = getattr(backend, "uses_contiguous_cache_components", False)
    return bool(hook(spec) if callable(hook) else hook)


def resolve_page_layout(page: torch.Tensor, config=None) -> KVCacheLayout:
    """Resolve the page's KVCacheLayout from config, falling back to strides."""
    layout = getattr(config, "kv_cache_layout", None) if config is not None else None
    if isinstance(layout, KVCacheLayout):
        return layout
    if isinstance(layout, str):
        for candidate in KVCacheLayout:
            if candidate.name == layout:
                return candidate
    # Match MultiComponentSpec.split: equal strides on degenerate axes keep LBHNC.
    return KVCacheLayout.LBHNC if page.stride(1) >= page.stride(2) else KVCacheLayout.LBNHC


def manager_cache_pages(spec: KVCacheSpec, page: torch.Tensor, config=None) -> tuple[torch.Tensor, int]:
    """Recover manager byte pages and kernel block size from Core's [B, H, N, C] view."""
    ratio, rem = divmod(spec.num_states, page.shape[2])
    if rem or not ratio:
        raise ValueError("Cache rows do not form whole manager pages.")
    blocks = getattr(config, "num_blocks", None)
    if blocks is None:
        blocks, rem = divmod(page.shape[0], ratio)
        if rem:
            raise ValueError("Cache rows do not form whole manager pages.")
    if not blocks or page.shape[0] % blocks:
        raise ValueError("Core views must contain whole manager pages.")
    pitch = page.stride(0) * page.element_size() * (page.shape[0] // blocks)
    pages = page.view(torch.int8).as_strided((blocks, spec.page_size_bytes), (pitch, 1))
    # An indexer's logical block can span several CP ranks.
    size = page.shape[2] if isinstance(spec, AscendSFAIndexerCacheSpec) else spec.block_size // ratio
    return pages, size
