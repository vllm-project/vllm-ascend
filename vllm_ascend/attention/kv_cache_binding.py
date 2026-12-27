# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind Core pages to Ascend attention layers and resolve their transfer views."""

from contextvars import ContextVar
from dataclasses import replace
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.kv_cache_interface import (
    AscendCacheComponents,
    AscendGQASpec,
    AscendSFAIndexerCacheSpec,
    DSACacheSpec,
    KVCacheComponentPlanes,
)


def uses_contiguous_cache_components(backend, spec: KVCacheSpec) -> bool:
    hook = getattr(backend, "uses_contiguous_cache_components", False)
    return bool(hook(spec) if callable(hook) else hook)


def _resolve_page_layout(page: torch.Tensor, config=None) -> KVCacheLayout:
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


_ACTIVE_SLOT_OVERLAPS: ContextVar[tuple[Any, frozenset[str], frozenset[str], bool] | None] = ContextVar(
    "_ACTIVE_SLOT_OVERLAPS", default=None
)


def _compute_cross_group_slot_overlaps(config) -> tuple[frozenset[str], frozenset[str], bool]:
    """Compute layers whose physical slot is overlaid by another cache group in O(N)."""
    groups = getattr(config, "kv_cache_groups", ())
    if len(groups) <= 1:
        return frozenset(), frozenset(), False
    group_by_layer = {name: gid for gid, group in enumerate(groups) for name in group.layer_names}
    slots: dict[int, set[int]] = {}
    layer_slots: dict[str, list[int]] = {}
    for tensor in getattr(config, "kv_cache_tensors", ()):
        for idx, name in enumerate(tensor.layers):
            gid = group_by_layer.get(name)
            if gid is None:
                continue
            slot = tensor.offset + idx * tensor.layer_stride
            slots.setdefault(slot, set()).add(gid)
            layer_slots.setdefault(name, []).append(slot)
    overlapping_slots = {slot for slot, gids in slots.items() if len(gids) > 1}
    if not overlapping_slots:
        return frozenset(group_by_layer), frozenset(), False
    overlapping_layers = frozenset(
        name for name, owned_slots in layer_slots.items() if any(slot in overlapping_slots for slot in owned_slots)
    )
    return frozenset(group_by_layer), overlapping_layers, True


def _has_cross_group_slot_overlap(config, layer_name: str | None) -> bool:
    """Return True when a layer's physical slot is overlaid by another cache group."""
    if len(getattr(config, "kv_cache_groups", ())) <= 1:
        return False
    cached = _ACTIVE_SLOT_OVERLAPS.get()
    if cached is not None and cached[0] is config:
        known_layers, overlapping_layers, has_any = cached[1], cached[2], cached[3]
    else:
        known_layers, overlapping_layers, has_any = _compute_cross_group_slot_overlaps(config)
    if not has_any:
        return False
    if layer_name is None or layer_name not in known_layers:
        return True
    return layer_name in overlapping_layers


def _first_block_end(view: torch.Tensor) -> int:
    """Exclusive byte bound of the first block, including gaps between rows."""
    elements = 1 + sum((n - 1) * stride for n, stride in zip(view.shape[1:], view.stride()[1:]))
    return view.data_ptr() + elements * view.element_size()


def _planes_match_page(bound: KVCacheComponentPlanes, page: torch.Tensor) -> bool:
    if len(bound) < 2:
        return False
    # Core exposes BHNC even for physical BNHC. Validate the pitch and range
    # to reject stale bindings without inferring the layout from the strides.
    if page.ndim != 4 or page.stride(0) * page.shape[0] != page.numel():
        return False
    start = offset = page.data_ptr()
    for part in bound:
        if (
            not isinstance(part, torch.Tensor)
            or part.device != page.device
            or not part.is_contiguous()
            or part.data_ptr() != offset
        ):
            return False
        offset += part.nbytes
    return offset == start + page.nbytes


def _matches_block_mapping(view: torch.Tensor, page: torch.Tensor) -> bool:
    """Page-local components must visit the same physical blocks as Core."""
    if not view.ndim or not view.numel():
        return False
    blocks = page.shape[0]
    pitch = page.stride(0) * page.element_size()
    width = page.nbytes // blocks
    view_blocks = view.shape[0]
    view_pitch = view.stride(0) * view.element_size()
    if blocks == view_blocks:
        if blocks > 1 and view_pitch != pitch:
            return False
        return _first_block_end(view) <= _first_block_end(page)
    # A kernel may split a manager page or bind several slots as one
    # ring. Only adjacent slots can be regrouped without crossing gaps.
    if pitch != width or max(blocks, view_blocks) % min(blocks, view_blocks):
        return False
    slot_bytes, remainder = divmod(page.nbytes, view_blocks)
    if remainder or (view_blocks > 1 and view_pitch != slot_bytes):
        return False
    return _first_block_end(view) <= page.data_ptr() + slot_bytes


def _views_match_page(views: tuple, page: torch.Tensor) -> bool:
    """Allow transposed and padded views, but reject another allocation or layer slot."""
    if not views or not page.numel():
        return False
    # Packed SFA may carry the plane marker on its single page-local tensor.
    if isinstance(views, KVCacheComponentPlanes) and len(views) > 1:
        return _planes_match_page(views, page)
    storage = page.untyped_storage().data_ptr()
    start = page.data_ptr()
    anchored = False
    for view in views:
        if not isinstance(view, torch.Tensor) or view.device != page.device:
            return False
        if view.untyped_storage().data_ptr() != storage:
            return False
        # MLA without RoPE keeps a zero-width second component. Its data_ptr()
        # is null, so validate its geometry against the anchored NoPE view.
        if len(views) == 2 and anchored and view.shape == (*views[0].shape[:-1], 0):
            continue
        if view.data_ptr() < start or not _matches_block_mapping(view, page):
            return False
        anchored |= view.data_ptr() == start
    return anchored


def resolve_connector_kv_caches(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any] | None,
) -> dict[str, Any]:
    """Map raw 4D manager pages to bound device component views for connectors.

    Leaves the caller's ``kv_caches`` mapping unmodified and skips host-mirror
    or offload bundles containing non-device / non-tensor entries.
    """
    if not forward_context:
        return kv_caches
    resolved = {}
    shared_targets = {
        name: target
        for name, layer in forward_context.items()
        if (target := getattr(layer, "kv_sharing_target_layer_name", None))
    }
    for name, page in kv_caches.items():
        if name in shared_targets or not (isinstance(page, torch.Tensor) and page.ndim == 4):
            continue
        layer = forward_context.get(name)
        bound = getattr(layer, "_ascend_transfer_kv_cache", None)
        if bound is None:
            bound = getattr(layer, "kv_cache", None)
        if bound is page or not isinstance(bound, (tuple, torch.Tensor)):
            continue
        # Single indexer/ring tensors and tuples share the same ownership checks.
        views = bound if isinstance(bound, tuple) else (bound,)
        if _views_match_page(views, page):
            resolved[name] = bound
    if not resolved:
        return kv_caches
    # Only propagate a split owner view to an alias of its original page.
    # Keep divergent bindings visible to the connector's sharing validation.
    for reader, owner in shared_targets.items():
        alias = kv_caches.get(reader)
        if (
            owner in resolved
            and isinstance(alias, torch.Tensor)
            and alias.dtype == kv_caches[owner].dtype
            and alias.is_set_to(kv_caches[owner])
        ):
            resolved[reader] = resolved[owner]
    return {**kv_caches, **resolved}


def bound_component_planes(layer: Any, page: torch.Tensor, spec: KVCacheSpec) -> KVCacheComponentPlanes | None:
    """Validate the declared physical planes against the current Core allocation."""
    if getattr(spec, "store_on_host", False):
        return None
    # MiniMax binds transposed kernel views while retaining the physical planes.
    bound = getattr(layer, "_ascend_transfer_kv_cache", None)
    if bound is None:
        bound = getattr(layer, "kv_cache", None)
    if isinstance(bound, KVCacheComponentPlanes) and _planes_match_page(bound, page):
        return bound
    return None


def _incompatible_plane_overlaps(config, overlapping_layers, bindings) -> frozenset[str]:
    """Gemma full and sliding layers can share the same K/V halves.

    Kernel block counts and head shapes may differ. Every owner must put the
    same manager block at the same byte range in each plane.
    """
    slots: dict[int, list[str]] = {}
    for tensor in config.kv_cache_tensors:
        for idx, name in enumerate(tensor.layers):
            if name in overlapping_layers:
                slots.setdefault(tensor.offset + idx * tensor.layer_stride, []).append(name)

    def signature(name):
        if name not in bindings:
            return None
        layer, page, backend, spec = bindings[name]
        dense = getattr(backend, "get_dense_kv_cache_layout", None)
        if (
            not isinstance(spec, AscendGQASpec)
            or spec.head_size != spec.head_size_v
            or dense is None
            or dense(spec, _resolve_page_layout(page, config)) != "planes"
            or getattr(spec, "store_on_host", False)
        ):
            return None
        pages, _ = manager_cache_pages(spec, page, config)
        if pages.stride(0) != spec.page_size_bytes or not pages.is_contiguous():
            return None
        return pages.device, pages.data_ptr(), pages.shape

    blocked = set()
    for owners in slots.values():
        signatures = {signature(name) for name in owners}
        if None in signatures or len(signatures) != 1:
            blocked.update(owners)
    return frozenset(blocked)


def bind_ascend_kv_caches(
    forward_context: dict[str, Any],
    kv_cache_config,
    vllm_config: VllmConfig | None = None,
    *,
    record_copy_views: dict[str, tuple[torch.Tensor, ...]] | None = None,
) -> None:
    """Bind views on layers and record component planes for block copies.

    Core retains the raw pages. Connectors resolve transfer views from the
    current layer bindings at registration time.
    """
    known_layers, overlapping_layers, has_any = _compute_cross_group_slot_overlaps(kv_cache_config)
    bindings = {}
    for group in kv_cache_config.kv_cache_groups:
        for name, spec in group.kv_cache_specs.items():
            layer = forward_context.get(name)
            page = getattr(layer, "kv_cache", None)
            if not (isinstance(page, torch.Tensor) and page.ndim == 4):
                continue
            backend = layer.get_attn_backend()
            if getattr(backend, "bind_kv_cache", None) is None:
                continue
            if vllm_config is not None and isinstance(spec, AscendGQASpec) and not spec.contiguous_cache_components:
                from vllm_ascend.attention.utils import requires_contiguous_pa_kv_cache

                if requires_contiguous_pa_kv_cache(layer, vllm_config, spec):
                    spec = replace(spec, contiguous_cache_components=True)
            bindings[name] = (layer, page, backend, spec)

    if has_any:
        overlapping_layers = _incompatible_plane_overlaps(kv_cache_config, overlapping_layers, bindings)
    token = _ACTIVE_SLOT_OVERLAPS.set((kv_cache_config, known_layers, overlapping_layers, has_any))
    try:
        for name, (layer, page, backend, spec) in bindings.items():
            backend.bind_kv_cache(layer, page, spec, kv_cache_config)
            if record_copy_views is not None:
                planes = bound_component_planes(layer, page, spec)
                if planes is not None:
                    record_copy_views[name] = planes
                else:
                    record_copy_views.pop(name, None)
    finally:
        _ACTIVE_SLOT_OVERLAPS.reset(token)


def can_use_component_planes(pages: torch.Tensor, config, layer) -> bool:
    """Whole-layer planes require compatible, tightly packed manager pages."""
    if pages.stride(0) != pages.shape[1] or not pages.is_contiguous():
        return False
    name = getattr(layer, "layer_name", None) or getattr(layer, "prefix", None)
    return not _has_cross_group_slot_overlap(config, name)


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


class KVCacheViewMixin:
    """Bind the physical layout described by the layer spec to Core's allocation."""

    @classmethod
    def bind_kv_cache(cls, layer, page, spec, config=None):
        if type(spec) is not kvi.AttentionSpec and not isinstance(spec, (AscendGQASpec, AscendCacheComponents)):
            return
        layout = _resolve_page_layout(page, config)
        dense = getattr(cls, "get_dense_kv_cache_layout", None)
        planes = dense is not None and dense(spec, layout) == "planes" and config is not None
        if isinstance(spec, AscendGQASpec) and not planes:
            views = spec.split_kv(page, layout)
        elif (
            isinstance(spec, AscendSFAIndexerCacheSpec)
            and spec.indexer_cp_size > 1
            and not spec.scale_dim
            and spec.sfa_dcp_replicated_indexer_size == 1
            and spec.num_kv_heads == 1
        ):
            # Core has already sharded the indexer. Consecutive kernel slots
            # can have gaps, so do not regroup them into dense manager pages.
            views = DSACacheSpec(spec).split(page)
        else:
            pages, size = manager_cache_pages(spec, page, config)
            contiguous = (planes or uses_contiguous_cache_components(cls, spec)) and can_use_component_planes(
                pages, config, layer
            )
            if isinstance(spec, AscendCacheComponents):
                views = spec.split(pages, size, contiguous=contiguous)
            elif isinstance(spec, AscendGQASpec) and not contiguous:
                views = spec.split_kv(page, layout)
            else:
                views = AscendGQASpec.split_dense(spec, pages, size, layout, contiguous=contiguous)
        cls._bind_component_views(layer, views, spec)

    @staticmethod
    def _bind_component_views(layer, views, spec):
        """Allow a backend to adapt physical components before binding the layer."""
        layer.bind_kv_cache(views)


class SFACacheBackendMixin(KVCacheViewMixin):
    """SFA and its indexer describe physical components in the cache spec."""

    @staticmethod
    def uses_contiguous_cache_components(spec):
        return getattr(spec, "contiguous_cache_components", True)
