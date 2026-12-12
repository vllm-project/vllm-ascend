# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend layout adaptation for vLLM's native offloading connector."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from heapq import merge
from itertools import product
from operator import itemgetter

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    _unpadded_page_size,
    derive_canonical_mappings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroupRole,
    MambaSpec,
    group_kernel_blocks,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
)

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec


def _row_runs(part: torch.Tensor) -> list[tuple[int, int]]:
    """Byte offset and length of each contiguous run, in logical tensor order."""
    width = part.element_size()
    itemsize = width
    axes = [(size, stride * itemsize) for size, stride in zip(part.shape[1:], part.stride()[1:]) if size > 1]
    while axes:
        size, stride = axes[-1]
        if stride != width:
            break
        width *= size
        axes.pop()
    return [
        (sum(i * stride for i, (_, stride) in zip(indices, axes)), width)
        for indices in product(*(range(size) for size, _ in axes))
    ]


@dataclass
class _PageRegion:
    raw: torch.Tensor
    start: int
    length: int
    page_stride: int

    @property
    def address(self) -> int:
        return self.raw.data_ptr() + self.start

    def intervals(self, num_blocks: int) -> Iterator[tuple[int, int]]:
        base = self.address
        for block in range(num_blocks):
            start = base + block * self.page_stride
            yield start, start + self.length


def _check_disjoint(regions: list[_PageRegion], num_blocks: int) -> None:
    by_device: dict[torch.device, list[_PageRegion]] = defaultdict(list)
    for region in regions:
        if num_blocks > 1 and region.length > region.page_stride:
            raise ValueError("Overlapping KV cache payload across manager blocks")
        by_device[region.raw.device].append(region)

    for regions_on_device in by_device.values():
        # Check independent allocations/planes separately. Their strides need
        # not agree, and the number of manager blocks can be large.
        slab: list[_PageRegion] = []
        slab_end = 0
        for region in sorted(regions_on_device, key=lambda r: r.address):
            if slab and region.address >= slab_end:
                _check_slab(slab, num_blocks)
                slab = []
            slab.append(region)
            slab_end = max(slab_end, region.address + (num_blocks - 1) * region.page_stride + region.length)
        _check_slab(slab, num_blocks)


def _check_slab(slab: list[_PageRegion], num_blocks: int) -> None:
    if len(slab) == 1:
        return
    first = slab[0]
    # Within a repeating page only the first row needs validation. For
    # different strides, disjoint first rows do not prove later rows safe.
    repeating = all(
        r.page_stride == first.page_stride and r.address + r.length <= first.address + first.page_stride for r in slab
    )
    count = 1 if repeating else num_blocks
    end = 0
    for start, next_end in merge(*(r.intervals(count) for r in slab)):
        if start < end:
            raise ValueError("Overlapping KV cache payload regions")
        end = next_end


def _payload_components(
    parts: tuple[torch.Tensor, ...], sizes: tuple[int, ...], num_blocks: int, page_bytes: int
) -> tuple[tuple[torch.Tensor, int], ...]:
    """Prefer a complete row when a producer also exposes aliases into it."""
    components = tuple(zip(parts, sizes))
    if len(parts) == 1:
        return components
    for full, size in sorted(components, key=itemgetter(1), reverse=True):
        factor, remainder = divmod(page_bytes, size)
        if remainder or full.shape[0] < num_blocks * factor or not full[:1].is_contiguous():
            continue
        for part in parts:
            span = 1 + sum((n - 1) * s for n, s in zip(part.shape[1:], part.stride()[1:]))
            if (
                part.device != full.device
                or part.untyped_storage().data_ptr() != full.untyped_storage().data_ptr()
                or part.stride(0) * part.element_size() != full.stride(0) * full.element_size()
                or part.shape[0] < num_blocks * factor
                or part.data_ptr() < full.data_ptr()
                or part.data_ptr() + span * part.element_size() > full.data_ptr() + size
            ):
                break
        else:
            return ((full, size),)
    return components


def _canonicalize_cache_components(
    cache: torch.Tensor | Sequence[torch.Tensor],
    num_blocks: int,
    unpadded_page_size_bytes: int,
    *,
    page_size_bytes: int | None = None,
) -> tuple[tuple[torch.Tensor, int], ...]:
    """Map a local page in kernel-row, component, then tensor-index order.

    Shaped payload views describe their own holes. A raw native page buffer
    follows vLLM's valid-prefix contract; interior padding needs payload views.
    """
    parts = (cache,) if isinstance(cache, torch.Tensor) else tuple(cache)
    if not parts or any(not isinstance(part, torch.Tensor) for part in parts):
        raise TypeError("An Ascend KV cache must contain one or more tensors")
    if any(part.ndim == 0 for part in parts):
        raise ValueError("Ascend KV cache components must have a block dimension")
    sizes = tuple(math.prod(part.shape[1:]) * part.element_size() for part in parts)
    if min(sizes) == 0 or unpadded_page_size_bytes <= 0:
        raise ValueError("Ascend KV cache components must be non-empty")

    if isinstance(cache, torch.Tensor):
        width = page_size_bytes or unpadded_page_size_bytes
        if cache.ndim == 1 and cache.stride(0) == 1:
            page = cache.view(torch.int8)[: num_blocks * width].view(num_blocks, width)
            return ((page, unpadded_page_size_bytes),)
        if sizes[0] == width and width > unpadded_page_size_bytes:
            # This view explicitly includes each manager row's trailing padding.
            if (
                not cache[:1].is_contiguous()
                or cache.shape[0] < num_blocks
                or cache.stride(0) * cache.element_size() < width
            ):
                raise ValueError("A padded raw KV page must expose a dense, non-overlapping row")
            raw = torch.empty(0, dtype=torch.int8, device=cache.device).set_(cache.untyped_storage())
            page = raw.as_strided(
                (num_blocks, width),
                (cache.stride(0) * cache.element_size(), 1),
                cache.storage_offset() * cache.element_size(),
            )
            return ((page, unpadded_page_size_bytes),)

    components = _payload_components(parts, sizes, num_blocks, unpadded_page_size_bytes)
    factor, remainder = divmod(unpadded_page_size_bytes, sum(size for _, size in components))
    if remainder:
        raise ValueError(f"KV cache components do not cover one logical page: {sizes=}, {unpadded_page_size_bytes=}")
    kernel_regions = []
    required_rows = num_blocks * factor
    for part, _ in components:
        if part.shape[0] < required_rows:
            raise ValueError("KV cache has too few physical blocks for the configured manager pages")
        manager_view = group_kernel_blocks(part[:required_rows], num_blocks)
        itemsize = part.element_size()
        raw = torch.empty(0, dtype=torch.int8, device=part.device).set_(part.untyped_storage())
        for offset, length in _row_runs(part):
            region = _PageRegion(
                raw, part.storage_offset() * itemsize + offset, length, manager_view.stride(0) * itemsize
            )
            kernel_regions.append((region, part.stride(0) * itemsize))

    # The list order supplies the logical offset (sum of preceding lengths).
    # Never sort by address to decide the order in the offloaded page.
    regions: list[_PageRegion] = []
    for index in range(factor):
        for region, kernel_stride in kernel_regions:
            start = region.start + index * kernel_stride
            if regions:
                prev = regions[-1]
                if (
                    prev.raw.device == region.raw.device
                    and prev.raw.data_ptr() == region.raw.data_ptr()
                    and prev.page_stride == region.page_stride
                    and prev.start + prev.length == start
                ):
                    prev.length += region.length
                    continue
            regions.append(_PageRegion(region.raw, start, region.length, region.page_stride))
    _check_disjoint(regions, num_blocks)
    return tuple((r.raw.as_strided((num_blocks, r.length), (r.page_stride, 1), r.start), r.length) for r in regions)


class AscendOffloadingConnectorWorker(OffloadingConnectorWorker):
    """Offloading worker boundary supporting Ascend's split KV layouts."""

    def register_kv_caches(
        self,
        kv_caches: dict[
            str,
            torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        ],
    ) -> None:
        kv_cache_config = self.kv_cache_config
        # Only the groups the scheduler actually offloads, i.e. the same
        # selection as vLLM's native offloading worker. Hybrid models expose
        # extra non-prefix-cacheable groups (e.g. DeepSeek-V4.1 Engram and
        # sparse attention); registering those here would make the group count
        # diverge from GPULoadStoreSpec.group_sizes and misalign block ids.
        selected_groups = tuple(
            kv_cache_config.kv_cache_groups[group_id] for group_id in get_offloading_group_ids(kv_cache_config)
        )

        num_blocks = kv_cache_config.num_blocks
        group_layouts = [(group, get_group_layer_layouts(group)) for group in selected_groups]
        canonical_tensors: list[CanonicalKVCacheTensor] = []
        tensor_indices: dict[tuple[torch.device, int, int, int], int] = {}
        refs_by_layer: dict[str, list[CanonicalKVCacheRef]] = {}

        def add_view(
            layer_name: str,
            tensor: torch.Tensor,
            copy_size_bytes: int,
            mapping: CanonicalPageMapping | None = None,
        ) -> None:
            key = (tensor.device, tensor.data_ptr(), tensor.stride(0), tensor.shape[1])
            tensor_idx = tensor_indices.get(key)
            if tensor_idx is None:
                tensor_idx = len(canonical_tensors)
                tensor_indices[key] = tensor_idx
                canonical_tensors.append(
                    CanonicalKVCacheTensor(
                        tensor=tensor,
                        page_size_bytes=tensor.shape[1],
                    )
                )
            if mapping is not None:
                assert mapping.local_page_size_bytes == copy_size_bytes
            refs_by_layer.setdefault(layer_name, []).append(
                CanonicalKVCacheRef(
                    tensor_idx=tensor_idx,
                    page_size_bytes=copy_size_bytes,
                    mapping=mapping,
                )
            )

        plans: dict[str, tuple[tuple[torch.Tensor, int], ...]] = {}
        mapped_layers: set[str] = set()
        use_native_worker = True
        for group, layouts in group_layouts:
            for layer_name, layer_spec in layouts.items():
                if layer_name in plans:
                    continue
                layer_cache = kv_caches[layer_name]

                unpadded_page_size_bytes = _unpadded_page_size(layer_spec)
                if unpadded_page_size_bytes is None:
                    raise NotImplementedError(f"Unsupported KV cache spec: {type(layer_spec).__name__}")
                if isinstance(layer_spec, MambaSpec) and isinstance(layer_cache, list):
                    if (
                        not layer_cache
                        or sum(math.prod(t.shape[1:]) * t.element_size() for t in layer_cache)
                        != unpadded_page_size_bytes
                    ):
                        raise ValueError(f"Mamba KV cache page size mismatch for {layer_name}")
                if (
                    isinstance(layer_cache, (tuple, list))
                    and isinstance(layer_spec, AscendSFAIndexerCacheSpec)
                    and group.role is KVCacheGroupRole.HISPARSE_INDEXER
                ):
                    from vllm_ascend.hisparse.binding import hisparse_indexer_transfer_views

                    layer = self.vllm_config.compilation_config.static_forward_context[layer_name]
                    layer_cache = hisparse_indexer_transfer_views(layer_cache, layer)
                views = _canonicalize_cache_components(
                    layer_cache, num_blocks, unpadded_page_size_bytes, page_size_bytes=layer_spec.page_size_bytes
                )
                plans[layer_name] = views
                if len(views) == 1 and (isinstance(layer_spec, AttentionSpec) or isinstance(layer_cache, torch.Tensor)):
                    mapped_layers.add(layer_name)
                # Delegate ordinary native pages only when the upstream worker would
                # see the same dense bytes. Extra physical capacity is not part of a page.
                use_native_worker &= (
                    isinstance(layer_cache, torch.Tensor)
                    and layer_cache.ndim > 0
                    and layer_cache.shape[0] == num_blocks
                    and len(views) == 1
                    and views[0][0].shape[1] == layer_spec.page_size_bytes
                    and views[0][0].stride(0) == layer_spec.page_size_bytes
                    and views[0][0].data_ptr() == layer_cache.data_ptr()
                )

        if use_native_worker:
            super().register_kv_caches(kv_caches)  # type: ignore[arg-type]
            return
        mappings = derive_canonical_mappings(self.vllm_config, kv_cache_config, kv_caches)  # type: ignore[arg-type]
        for layer_name, views in plans.items():
            mapping = mappings.get(layer_name) if layer_name in mapped_layers else None
            for view, copy_size_bytes in views:
                add_view(layer_name, view, copy_size_bytes, mapping)

        group_data_refs: list[list[CanonicalKVCacheRef]] = []
        for group in selected_groups:
            group_refs: list[CanonicalKVCacheRef] = []
            for layer_name in group.layer_names:
                group_refs.extend(refs_by_layer[layer_name])
            group_data_refs.append(group_refs)

        if not canonical_tensors:
            raise ValueError("No KV cache tensors were registered for native offloading")
        self._init_worker(
            CanonicalKVCaches(
                tensors=canonical_tensors,
                group_data_refs=group_data_refs,
            )
        )


class AscendOffloadingConnector(OffloadingConnector):
    """vLLM OffloadingConnector with an Ascend layout adapter."""

    connector_worker: OffloadingConnectorWorker | None

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        connector_worker = self.connector_worker
        if connector_worker is not None:
            self.connector_worker = AscendOffloadingConnectorWorker(
                connector_worker.spec,
                vllm_config,
                kv_cache_config,
            )
