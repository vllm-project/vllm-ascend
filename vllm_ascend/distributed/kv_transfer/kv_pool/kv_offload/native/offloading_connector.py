# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend layout adaptation for vLLM's native offloading connector."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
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
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
)

from vllm_ascend.core.kv_cache_compat import (
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.utils import get_kv_cache_tensor_layers


def _make_int8_block_view(
    tensor: torch.Tensor,
    num_blocks: int,
    physical_blocks_per_manager_block: int,
    bytes_per_physical_block: int,
) -> torch.Tensor:
    """Build a zero-copy ``[num_blocks, page_bytes]`` cache view."""
    required_blocks = num_blocks * physical_blocks_per_manager_block
    if tensor.ndim < 1 or tensor.shape[0] < required_blocks:
        raise ValueError(
            "KV cache tensor has too few physical blocks: "
            f"shape={tuple(tensor.shape)}, num_blocks={num_blocks}, "
            "physical_blocks_per_manager_block="
            f"{physical_blocks_per_manager_block}"
        )

    element_size = tensor.element_size()
    physical_stride_bytes = tensor.stride(0) * element_size
    expected_stride = 1
    for size, stride in zip(reversed(tensor.shape[1:]), reversed(tensor.stride()[1:])):
        if size > 1 and stride != expected_stride:
            raise ValueError(
                "Cannot offload an Ascend KV cache whose block payload is "
                f"non-contiguous: shape={tuple(tensor.shape)}, "
                f"stride={tensor.stride()}"
            )
        expected_stride *= size
    if physical_stride_bytes < bytes_per_physical_block:
        raise ValueError(
            "Ascend KV cache blocks overlap in storage: "
            f"stride_bytes={physical_stride_bytes}, "
            f"physical_block_bytes={bytes_per_physical_block}"
        )
    if physical_blocks_per_manager_block > 1 and physical_stride_bytes != bytes_per_physical_block:
        raise ValueError(
            "Cannot coalesce a non-contiguous Ascend KV cache layout: "
            f"stride_bytes={physical_stride_bytes}, "
            f"physical_block_bytes={bytes_per_physical_block}"
        )

    page_size_bytes = bytes_per_physical_block * physical_blocks_per_manager_block
    manager_stride_bytes = physical_stride_bytes * physical_blocks_per_manager_block
    byte_offset = tensor.storage_offset() * element_size
    raw = torch.empty(0, dtype=torch.int8, device=tensor.device).set_(tensor.untyped_storage())
    return torch.as_strided(
        raw,
        (num_blocks, page_size_bytes),
        (manager_stride_bytes, 1),
        byte_offset,
    )


def _canonicalize_cache_components(
    cache_parts: Sequence[torch.Tensor],
    num_blocks: int,
    unpadded_page_size_bytes: int,
) -> tuple[tuple[torch.Tensor, int], ...]:
    """Build zero-copy offload views from cache components."""
    parts = tuple(cache_parts)
    if not parts or any(not isinstance(part, torch.Tensor) for part in parts):
        raise TypeError("An Ascend KV cache must contain one or more tensors")

    part_block_bytes = tuple(math.prod(part.shape[1:]) * part.element_size() for part in parts)
    if any(size <= 0 for size in part_block_bytes):
        raise ValueError("Ascend KV cache components must be non-empty")

    # Some backends expose component views and an overlapping full-page view.
    # Use the full view only if it really contains every component's first
    # physical block; comparing shapes alone can silently omit V or scales.
    selected: tuple[tuple[torch.Tensor, int], ...] | None = None
    for part, part_bytes in sorted(zip(parts, part_block_bytes), key=lambda item: item[1], reverse=True):
        if unpadded_page_size_bytes % part_bytes:
            continue
        factor = unpadded_page_size_bytes // part_bytes
        candidate_start = part.data_ptr()
        candidate_end = candidate_start + part_bytes
        candidate_storage_ptr = part.untyped_storage().data_ptr()
        contains_all_parts = all(
            other.untyped_storage().data_ptr() == candidate_storage_ptr
            and candidate_start <= other.data_ptr()
            and other.data_ptr() + other_bytes <= candidate_end
            for other, other_bytes in zip(parts, part_block_bytes)
        )
        if contains_all_parts and part.shape[0] >= num_blocks * factor:
            selected = ((part, part_bytes),)
            break

    if selected is None:
        bytes_per_physical_block = sum(part_block_bytes)
        if unpadded_page_size_bytes % bytes_per_physical_block:
            raise ValueError(
                "Ascend KV cache components do not cover one logical page: "
                f"component_bytes={part_block_bytes}, "
                f"page_size_bytes={unpadded_page_size_bytes}"
            )
        selected = tuple(zip(parts, part_block_bytes))

    bytes_per_physical_block = sum(size for _, size in selected)
    factor = unpadded_page_size_bytes // bytes_per_physical_block

    def _prepare_kernel_block_views(
        components: tuple[tuple[torch.Tensor, int], ...], blocks_per_page: int
    ) -> tuple[tuple[tuple[torch.Tensor, int], ...], int]:
        """Use a whole row when it is dense, or keep strided components separate."""
        required_blocks = num_blocks * blocks_per_page
        ranges_by_storage: dict[tuple[torch.device, int], list[tuple[int, int, int]]] = defaultdict(list)
        has_gaps = False
        for part, part_bytes in components:
            if part.ndim == 0 or part.shape[0] < required_blocks:
                return components, blocks_per_page
            element_size = part.element_size()
            stride_bytes = part.stride(0) * element_size
            if stride_bytes < part_bytes:
                return components, blocks_per_page
            has_gaps |= stride_bytes > part_bytes
            storage = (part.device, part.untyped_storage().data_ptr())
            start = part.storage_offset() * element_size
            ranges_by_storage[storage].append((start, start + part_bytes, stride_bytes))

        if not has_gaps:
            return components, blocks_per_page

        # Shared components must fit into one repeating, non-overlapping kernel row.
        for ranges in ranges_by_storage.values():
            ranges.sort()
            first_start, _, row_stride = ranges[0]
            previous_end = first_start
            for start, end, stride_bytes in ranges:
                if stride_bytes != row_stride or start < previous_end or end > first_start + row_stride:
                    return components, blocks_per_page
                previous_end = end

        if len(ranges_by_storage) == 1 and required_blocks > 0:
            ranges = next(iter(ranges_by_storage.values()))
            first_start, _, row_stride = ranges[0]
            # Disjoint component payloads that fill the stride leave no padding.
            if row_stride == bytes_per_physical_block and all(part[0].is_contiguous() for part, _ in components):
                first_part = components[0][0]
                raw = torch.empty(0, dtype=torch.int8, device=first_part.device).set_(first_part.untyped_storage())
                row_view = torch.as_strided(raw, (required_blocks, row_stride), (row_stride, 1), first_start)
                return ((row_view, row_stride),), blocks_per_page

        # Select the same kernel block from every manager page, e.g. K0, K7, K14.
        slices = tuple(
            (part[kernel_index::blocks_per_page], part_bytes)
            for kernel_index in range(blocks_per_page)
            for part, part_bytes in components
        )
        return slices, 1

    if factor > 1:
        selected, factor = _prepare_kernel_block_views(selected, factor)

    return tuple(
        (
            _make_int8_block_view(
                part,
                num_blocks,
                factor,
                part_bytes,
            ),
            part_bytes * factor,
        )
        for part, part_bytes in selected
    )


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

        requires_layout_adaptation = False
        for group in selected_groups:
            group_spec = get_group_layout(group)
            per_layer_specs = group_spec.kv_cache_specs if isinstance(group_spec, UniformTypeKVCacheSpecs) else {}
            for layer_name in group.layer_names:
                layer_spec = per_layer_specs.get(layer_name, group_spec)
                layer_cache = kv_caches[layer_name]
                if (isinstance(layer_spec, AttentionSpec) and not isinstance(layer_cache, torch.Tensor)) or (
                    isinstance(layer_spec, MambaSpec) and isinstance(layer_cache, list)
                ):
                    requires_layout_adaptation = True
                    break
            if requires_layout_adaptation:
                break

        if not requires_layout_adaptation:
            super().register_kv_caches(kv_caches)  # type: ignore[arg-type]
            return

        num_blocks = kv_cache_config.num_blocks
        mappings = derive_canonical_mappings(
            self.vllm_config,
            kv_cache_config,
            kv_caches,  # type: ignore[arg-type]
        )
        layer_is_packed = {
            layer_name: bool(kv_tensor.block_stride)
            for kv_tensor in kv_cache_config.kv_cache_tensors
            for layer_name in get_kv_cache_tensor_layers(kv_tensor)
        }

        canonical_tensors: list[CanonicalKVCacheTensor] = []
        tensor_indices: dict[tuple[int, int, int], int] = {}
        refs_by_layer: dict[str, list[CanonicalKVCacheRef]] = {}

        def add_view(
            layer_name: str,
            tensor: torch.Tensor,
            copy_size_bytes: int,
            mapping: CanonicalPageMapping | None = None,
        ) -> None:
            key = (tensor.data_ptr(), tensor.stride(0), tensor.shape[1])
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

        for group in selected_groups:
            group_spec = get_group_layout(group)
            per_layer_specs = group_spec.kv_cache_specs if isinstance(group_spec, UniformTypeKVCacheSpecs) else {}
            for layer_name in group.layer_names:
                if layer_name in refs_by_layer:
                    continue
                layer_spec = per_layer_specs.get(layer_name, group_spec)
                layer_cache = kv_caches[layer_name]

                if isinstance(layer_spec, AttentionSpec):
                    if isinstance(layer_cache, torch.Tensor):
                        page_size_bytes = layer_spec.page_size_bytes
                        element_size = layer_cache.element_size()
                        block_stride_bytes = (
                            layer_cache.stride(0) * element_size
                            if layer_is_packed.get(layer_name, False)
                            else page_size_bytes
                        )
                        raw = torch.empty(0, dtype=torch.int8, device=layer_cache.device).set_(
                            layer_cache.untyped_storage()
                        )
                        view = torch.as_strided(
                            raw,
                            (num_blocks, page_size_bytes),
                            (block_stride_bytes, 1),
                            layer_cache.storage_offset() * element_size,
                        )
                        add_view(
                            layer_name,
                            view,
                            layer_spec.unpadded_page_size_bytes,
                            mappings.get(layer_name),
                        )
                    elif isinstance(layer_cache, (tuple, list)):
                        if group.role is KVCacheGroupRole.HISPARSE_INDEXER and isinstance(
                            layer_spec, AscendSFAIndexerCacheSpec
                        ):
                            from vllm_ascend.hisparse.binding import hisparse_indexer_transfer_views

                            layer = self.vllm_config.compilation_config.static_forward_context[layer_name]
                            layer_cache = hisparse_indexer_transfer_views(layer_cache, layer)
                        views = _canonicalize_cache_components(
                            layer_cache,
                            num_blocks,
                            layer_spec.unpadded_page_size_bytes,
                        )
                        # A page mapping describes the complete local page and
                        # is valid only when one canonical view covers it. For
                        # genuinely split K/V refs, leave mapping unset rather
                        # than applying incorrect offsets to every component.
                        mapping = mappings.get(layer_name) if len(views) == 1 else None
                        for view, copy_size_bytes in views:
                            add_view(
                                layer_name,
                                view,
                                copy_size_bytes,
                                mapping,
                            )
                    else:
                        raise TypeError(f"Unsupported KV cache type for {layer_name}: {type(layer_cache).__name__}")
                elif isinstance(layer_spec, MambaSpec):
                    if not isinstance(layer_cache, list) or not layer_cache:
                        raise TypeError(f"Mamba KV cache for {layer_name} must be a non-empty list")
                    unpadded_page_size_bytes = sum(
                        math.prod(state.shape[1:]) * state.element_size() for state in layer_cache
                    )
                    expected_page_size_bytes = replace(layer_spec, page_size_padded=None).page_size_bytes
                    if unpadded_page_size_bytes != expected_page_size_bytes:
                        raise ValueError(
                            f"Mamba KV cache page size mismatch for {layer_name}: "
                            f"tensors={unpadded_page_size_bytes}, "
                            f"spec={expected_page_size_bytes}"
                        )
                    for view, copy_size_bytes in _canonicalize_cache_components(
                        layer_cache,
                        num_blocks,
                        unpadded_page_size_bytes,
                    ):
                        add_view(layer_name, view, copy_size_bytes)
                else:
                    raise NotImplementedError(f"Unsupported KV cache spec: {type(layer_spec).__name__}")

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
