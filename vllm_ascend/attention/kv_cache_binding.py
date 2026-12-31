# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind Core pages to Ascend attention layers and resolve their transfer views."""

import math
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from typing import Any, TypeAlias

import torch
from vllm.v1.kv_cache_interface import KVCacheSpec, KVCacheTensor

from vllm_ascend.attention.kv_cache_layout import describe_cache_layout, manager_cache_pages, tightly_packed_pages
from vllm_ascend.attention.kv_cache_views import KVCacheComponentPlanes
from vllm_ascend.core.kv_cache_protocols import BackendBinding
from vllm_ascend.core.kv_cache_region import CacheRegion, byte_span

_ACTIVE_SLOT_OVERLAPS: ContextVar[tuple[Any, frozenset[str], frozenset[str], bool] | None] = ContextVar(
    "_ACTIVE_SLOT_OVERLAPS", default=None
)


def _slot_key(tensor: KVCacheTensor, index: int) -> tuple[bool, int]:
    """Offsets are relative to the host or device pool that owns the tensor."""
    return tensor.host_resident, tensor.offset + index * tensor.layer_stride


def _compute_cross_group_slot_overlaps(config) -> tuple[frozenset[str], frozenset[str], bool]:
    """Compute layers whose physical slot is overlaid by another cache group in O(N)."""
    groups = getattr(config, "kv_cache_groups", ())
    if len(groups) <= 1:
        return frozenset(), frozenset(), False
    group_by_layer = {name: gid for gid, group in enumerate(groups) for name in group.layer_names}
    slots: dict[tuple[bool, int], set[int]] = {}
    layer_slots: dict[str, list[tuple[bool, int]]] = {}
    for tensor in getattr(config, "kv_cache_tensors", ()):
        for idx, name in enumerate(tensor.layers):
            gid = group_by_layer.get(name)
            if gid is None:
                continue
            slot = _slot_key(tensor, idx)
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
    return view.data_ptr() + byte_span(view, first_block=True)


def planes_match_page(bound: tuple[torch.Tensor, ...], page: torch.Tensor) -> bool:
    if len(bound) < 2 or page.ndim != 4 or not page.numel():
        return False
    # Core exposes BHNC even for physical BNHC, and padded pages advance by a
    # larger block stride while keeping each block's payload contiguous.
    block_elems = math.prod(page.shape[1:])
    if page.stride(0) < block_elems or byte_span(page, first_block=True) != block_elems * page.element_size():
        return False
    offset = page.data_ptr()
    for part in bound:
        if (
            not isinstance(part, torch.Tensor)
            or part.device != page.device
            or not part.is_contiguous()
            or part.data_ptr() != offset
        ):
            return False
        offset += part.nbytes
    return offset - page.data_ptr() == page.nbytes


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
        return planes_match_page(views, page)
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


CacheViews: TypeAlias = torch.Tensor | tuple[torch.Tensor, ...]


@dataclass(frozen=True, slots=True, eq=False)
class BoundKVCache:
    """A short-lived snapshot of one binding, never cached across allocations.

    Core owns the page. A backend may transpose the kernel views while keeping
    distinct physical transfer views. Validate against the caller's current
    page, which may be a different kernel-block view of the same allocation.
    """

    page: torch.Tensor
    kernel_views: CacheViews | None
    transfer_views: CacheViews

    @staticmethod
    def set_transfer_views(layer: Any, views: CacheViews | None) -> None:
        layer._ascend_transfer_kv_cache = views

    @classmethod
    def resolve(cls, layer: Any, page: torch.Tensor, *, strict_planes: bool = False) -> "BoundKVCache":
        kernel = getattr(layer, "kv_cache", None)
        explicit = getattr(layer, "_ascend_transfer_kv_cache", None)
        physical = explicit if explicit is not None else kernel
        # A stale explicit binding must never fall back to transposed kernel views.
        if physical is not page and isinstance(physical, (tuple, torch.Tensor)):
            views = physical if isinstance(physical, tuple) else (physical,)
            stride = getattr(layer, "hisparse_block_stride", 1)
            if (
                explicit is None
                and type(stride) is int
                and stride > 1
                and views
                and isinstance(views[0], torch.Tensor)
                and views[0].ndim > 0
                and views[0].shape[0] > page.shape[0]
            ):
                views = tuple(view[::stride] for view in views)
                physical = views if isinstance(physical, tuple) else views[0]
            if _views_match_page(views, page):
                return cls(page, kernel, physical)
            if strict_planes and isinstance(views, KVCacheComponentPlanes) and len(views) > 1:
                raise RuntimeError("Stale component planes cannot be copied as a raw manager page.")
        return cls(page, kernel, page)

    @property
    def copy_views(self) -> tuple[torch.Tensor, ...]:
        """Only multi-plane storage needs to override Core block copying."""
        if isinstance(self.transfer_views, KVCacheComponentPlanes) and len(self.transfer_views) > 1:
            return self.transfer_views
        return (self.page,)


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
        bound = BoundKVCache.resolve(forward_context.get(name), page)
        if bound.transfer_views is not page:
            resolved[name] = bound.transfer_views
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


def bound_component_planes(
    layer: Any, page: torch.Tensor, spec: KVCacheSpec, *, strict_planes: bool = False
) -> KVCacheComponentPlanes | None:
    """Return the actual device planes for this allocation, or None.

    Runtime consumers must use the bound views, never the spec's planning
    preference. With strict_planes, stale planes force grouped copies to
    fall back to the runner's validated copy list. Block copies use this result to select planes or raw pages.
    Connectors use resolve_connector_kv_caches for both planes and page-local
    views, including backend-specific transfer views.
    """
    if getattr(spec, "store_on_host", False):
        return None
    copies = BoundKVCache.resolve(layer, page, strict_planes=strict_planes).copy_views
    return copies if isinstance(copies, KVCacheComponentPlanes) else None


def _incompatible_plane_overlaps(config, overlapping_layers, bindings) -> frozenset[str]:
    """Share planes only when all owners agree on their component boundaries.

    Kernel block counts and head shapes may differ. Every owner must put the
    same manager block at the same byte range in each plane.
    """
    slots: dict[tuple[bool, int], list[str]] = {}
    for tensor in config.kv_cache_tensors:
        for idx, name in enumerate(tensor.layers):
            if name in overlapping_layers:
                slots.setdefault(_slot_key(tensor, idx), []).append(name)

    def signature(name):
        if name not in bindings:
            return None
        layer, page, backend, spec = bindings[name]
        if getattr(spec, "store_on_host", False):
            return None
        if getattr(spec, "supports_shared_planes", False):
            planes = ("gqa",)
        elif (signature_fn := getattr(backend, "shared_plane_signature", None)) is not None:
            planes = signature_fn(spec)
            if planes is None:
                return None
        else:
            return None
        layout = describe_cache_layout(backend, spec, page, config)
        if layout is None or not layout.request_planes:
            return None
        pages, _ = manager_cache_pages(spec, page, config)
        if not tightly_packed_pages(pages):
            return None
        return pages.device, pages.data_ptr(), pages.shape, planes

    blocked = set()
    for owners in slots.values():
        signatures = {signature(name) for name in owners}
        if None in signatures or len(signatures) != 1:
            blocked.update(owners)
    return frozenset(blocked)


def bind_ascend_kv_caches(
    forward_context: dict[str, Any],
    kv_cache_config,
    *,
    record_copy_views: dict[str, tuple[torch.Tensor, ...]] | None = None,
    kv_cache_layout: Any = None,
) -> None:
    """Bind views on layers and record component planes for block copies.

    Core retains the raw pages. Connectors resolve transfer views from the
    current layer bindings at registration time.
    """
    if record_copy_views is not None:
        record_copy_views.clear()
    if kv_cache_layout is not None and getattr(kv_cache_config, "kv_cache_layout", None) is None:
        kv_cache_config = copy(kv_cache_config)
        kv_cache_config.kv_cache_layout = kv_cache_layout
    known_layers, overlapping_layers, has_any = _compute_cross_group_slot_overlaps(kv_cache_config)
    bindings = {}
    for group in kv_cache_config.kv_cache_groups:
        for name, spec in group.kv_cache_specs.items():
            layer = forward_context.get(name)
            if layer is None:
                continue
            page = getattr(layer, "kv_cache", None)
            if not (isinstance(page, torch.Tensor) and page.ndim == 4):
                continue
            backend = layer.get_attn_backend()
            if getattr(backend, "bind_kv_cache", None) is None:
                continue
            bindings[name] = (layer, page, backend, spec)

    if has_any:
        overlapping_layers = _incompatible_plane_overlaps(kv_cache_config, overlapping_layers, bindings)
    token = _ACTIVE_SLOT_OVERLAPS.set((kv_cache_config, known_layers, overlapping_layers, has_any))
    try:
        for name, (layer, page, backend, spec) in bindings.items():
            bind: BackendBinding = backend.bind_kv_cache
            bind(layer, page, spec, kv_cache_config)
            if record_copy_views is not None:
                planes = bound_component_planes(layer, page, spec)
                if planes is not None:
                    record_copy_views[name] = planes
    finally:
        _ACTIVE_SLOT_OVERLAPS.reset(token)


def can_use_component_planes(pages: torch.Tensor, config, layer) -> bool:
    """Whole-layer planes require compatible, tightly packed manager pages."""
    return tightly_packed_pages(pages) and _allows_planes(config, layer)


def _allows_planes(config, layer) -> bool:
    name = getattr(layer, "layer_name", None) or getattr(layer, "prefix", None)
    return not _has_cross_group_slot_overlap(config, name)


class KVCacheViewMixin:
    """Bind the physical layout described by the layer spec to Core's allocation."""

    @classmethod
    def bind_kv_cache(cls, layer, page, spec, config=None):
        layout = describe_cache_layout(cls, spec, page, config)
        if layout is None:
            return
        views = layout.create_views(
            spec, page, config, allow_planes=layout.request_planes and _allows_planes(config, layer)
        )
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
