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

from dataclasses import dataclass, replace
from typing import Literal, TypeAlias

import torch
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.kv_cache_interface import AscendSFAIndexerCacheSpec, DSACacheSpec
from vllm_ascend.attention.kv_cache_views import create_dense_kv_views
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
    if page.stride(1) != page.stride(2):
        return KVCacheLayout.LBHNC if page.stride(1) > page.stride(2) else KVCacheLayout.LBNHC
    # Core's [B, H, N, C] views only tie strides when H=1 (token-major) or N=1 (head-major).
    return KVCacheLayout.LBHNC if page.shape[1] > 1 and page.shape[2] == 1 else KVCacheLayout.LBNHC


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
    # Core divides sharded indexer slots by indexer_cp_size; restore rank-local kernel rows.
    size = (
        min(spec.num_states, spec.block_size // ratio)
        if isinstance(spec, AscendSFAIndexerCacheSpec)
        else spec.block_size // ratio
    )
    return pages, size


ViewStrategy: TypeAlias = Literal["dense", "gqa", "components", "kernel_slots"]


@dataclass(frozen=True, slots=True)
class PhysicalCacheLayout:
    """Ascend view selection over Core axes, without duplicating storage metadata."""

    axes: KVCacheLayout
    strategy: ViewStrategy
    request_planes: bool

    def create_views(self, spec, page, config, *, allow_planes: bool):
        if self.strategy == "kernel_slots":
            return DSACacheSpec(spec).split(page)
        if self.strategy == "gqa" and not self.request_planes:
            return spec.split_kv(page, self.axes)
        pages, size = manager_cache_pages(spec, page, config)
        planes = self.request_planes and allow_planes and tightly_packed_pages(pages)
        if self.strategy == "components":
            return spec.split(pages, size, contiguous=planes)
        if self.strategy == "gqa" and not planes:
            return spec.split_kv(page, self.axes)
        return create_dense_kv_views(spec, pages, size, self.axes, contiguous=planes)


def tightly_packed_pages(pages: torch.Tensor) -> bool:
    return pages.stride(0) == pages.shape[1] and pages.is_contiguous()


def describe_cache_layout(backend, spec, page, config) -> PhysicalCacheLayout | None:
    """Resolve backend preferences. Page-local GQA and sharded slots override generic component defaults."""
    strategy: ViewStrategy | None = (
        "dense" if type(spec) is AttentionSpec else getattr(spec, "cache_view_strategy", None)
    )
    if strategy is None:
        return None
    if strategy not in ("gqa", "components", "kernel_slots", "dense"):
        raise ValueError(f"Unsupported KV cache view strategy: {strategy!r}")
    axes = resolve_page_layout(page, config)
    if strategy == "kernel_slots" and (
        page.shape[2] >= spec.num_states
        or page.shape[0] <= 1
        or page.stride(0) * page.element_size() == page.nbytes // page.shape[0]
    ):
        # Contiguous sharded slots within each manager block regroup into rank-local kernel pages.
        strategy = "components"
    if strategy == "kernel_slots":
        return PhysicalCacheLayout(axes, strategy, False)
    dense = getattr(backend, "get_dense_kv_cache_layout", None)
    planes = dense is not None and dense(spec, axes) == "planes" and config is not None
    if strategy != "gqa":
        planes = planes or uses_contiguous_cache_components(backend, spec)
    return PhysicalCacheLayout(axes, strategy, planes)
