# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend layout adaptation for vLLM's native offloading connector."""

from __future__ import annotations

import math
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


def _attention_block_view(
    layer_cache: torch.Tensor,
    num_blocks: int,
    unpadded_page_size_bytes: int,
) -> torch.Tensor:
    """Zero-copy ``[num_blocks, unpadded_page]`` view over one attention cache tensor.

    Dim 0 may count *kernel* pages rather than manager blocks (Qwen4 QSA):
    ``kernel_pages = shape[0] // num_blocks`` adjacent kernel pages make one
    manager block, so the real manager-block stride is
    ``stride(0) * element_size * kernel_pages``. The row width is the unpadded
    page payload; a padded hybrid page only widens the stride between blocks.
    """
    if layer_cache.ndim < 1 or num_blocks <= 0:
        raise ValueError(
            "Ascend KV cache shape does not tile manager blocks: "
            f"shape={tuple(layer_cache.shape)}, num_blocks={num_blocks}"
        )
    if layer_cache.shape[0] < num_blocks or layer_cache.shape[0] % num_blocks:
        raise ValueError(
            "Ascend KV cache block dimension does not tile manager blocks: "
            f"shape={tuple(layer_cache.shape)}, num_blocks={num_blocks}"
        )
    expected_stride = 1
    for size, stride in zip(reversed(layer_cache.shape[1:]), reversed(layer_cache.stride()[1:])):
        if size > 1 and stride != expected_stride:
            raise ValueError(
                "Cannot offload an Ascend KV cache whose block payload is "
                f"non-contiguous: shape={tuple(layer_cache.shape)}, "
                f"stride={layer_cache.stride()}"
            )
        expected_stride *= size
    element_size = layer_cache.element_size()
    kernel_pages = layer_cache.shape[0] // num_blocks
    if kernel_pages > 1 and layer_cache.stride(0) != expected_stride:
        raise ValueError(
            "Cannot offload an Ascend KV cache whose packed kernel pages are "
            f"non-contiguous: shape={tuple(layer_cache.shape)}, "
            f"stride={layer_cache.stride()}"
        )
    manager_stride_bytes = layer_cache.stride(0) * element_size * kernel_pages
    if manager_stride_bytes < unpadded_page_size_bytes:
        raise ValueError(
            "Ascend KV cache manager blocks overlap in storage: "
            f"stride_bytes={manager_stride_bytes}, "
            f"unpadded_page_size_bytes={unpadded_page_size_bytes}"
        )
    byte_offset = layer_cache.storage_offset() * element_size
    if byte_offset + (num_blocks - 1) * manager_stride_bytes + unpadded_page_size_bytes > (
        layer_cache.untyped_storage().nbytes()
    ):
        raise ValueError(
            "Ascend KV cache view exceeds its backing storage: "
            f"byte_offset={byte_offset}, stride_bytes={manager_stride_bytes}, "
            f"num_blocks={num_blocks}, page_bytes={unpadded_page_size_bytes}, "
            f"storage_bytes={layer_cache.untyped_storage().nbytes()}"
        )
    raw = torch.empty(0, dtype=torch.int8, device=layer_cache.device).set_(layer_cache.untyped_storage())
    return torch.as_strided(
        raw,
        (num_blocks, unpadded_page_size_bytes),
        (manager_stride_bytes, 1),
        byte_offset,
    )


def _padded_state_page_bounds(states: Sequence[torch.Tensor], num_blocks: int, page_size_bytes: int) -> int | None:
    """Return a shared padded page's storage range when states fit exactly."""
    if num_blocks <= 0 or len(states) != 2 or any(state.ndim < 1 or state.shape[0] < num_blocks for state in states):
        return None
    first = states[0]
    element_size = first.element_size()
    if first.stride(0) * element_size != page_size_bytes:
        return None
    storage = first.untyped_storage()
    base = first.data_ptr()
    page_start = first.storage_offset() * element_size
    ranges = []
    for state in states:
        if state.untyped_storage().data_ptr() != storage.data_ptr():
            return None
        offset = state.data_ptr() - base
        size = math.prod(state.shape[1:]) * state.element_size()
        if offset < 0 or offset + size > page_size_bytes:
            return None
        if state.stride(0) * state.element_size() != page_size_bytes:
            return None
        expected_stride = 1
        for dim_size, dim_stride in zip(reversed(state.shape[1:]), reversed(state.stride()[1:])):
            if dim_size > 1 and dim_stride != expected_stride:
                return None
            expected_stride *= dim_size
        ranges.append((offset, offset + size))
    ranges.sort()
    # Adjacent states only: there is one contiguous payload to copy. A gap
    # between states must use the split per-state views or it would shift the
    # second state's bytes. Trailing padding after the last state is fine.
    if ranges[0][1] != ranges[1][0]:
        return None
    page_end = page_start + (num_blocks - 1) * page_size_bytes + page_size_bytes
    if page_start < 0 or page_end > storage.nbytes():
        return None
    return page_start


def _canonicalize_split_cache(
    cache_parts: Sequence[torch.Tensor],
    num_blocks: int,
    unpadded_page_size_bytes: int,
) -> tuple[tuple[torch.Tensor, int], ...]:
    """Canonicalize separate K/V, scale, or recurrent-state tensors."""
    parts = tuple(cache_parts)
    if not parts or any(not isinstance(part, torch.Tensor) for part in parts):
        raise TypeError("An Ascend KV cache must contain one or more tensors")

    part_block_bytes = tuple(math.prod(part.shape[1:]) * part.element_size() for part in parts)
    if any(size <= 0 for size in part_block_bytes):
        raise ValueError("Ascend KV cache components must be non-empty")

    if len(parts) == 2:
        first, second = parts
        first_bytes, second_bytes = part_block_bytes
        pair_bytes = first_bytes + second_bytes
        physical_stride_bytes = first.stride(0) * first.element_size()
        if (
            first_bytes == second_bytes
            and first.shape == second.shape
            and first.stride() == second.stride()
            and first.element_size() == second.element_size()
            and first.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()
            and first.data_ptr() + first_bytes == second.data_ptr()
            and physical_stride_bytes == pair_bytes
            and unpadded_page_size_bytes % pair_bytes == 0
        ):
            # Qwen4 QSA interleaves equally sized K/V kernel pages. The spec's
            # unpadded manager page contains K+V, not K alone.
            for part in parts:
                expected_stride = 1
                for size, stride in zip(reversed(part.shape[1:]), reversed(part.stride()[1:])):
                    if size > 1 and stride != expected_stride:
                        raise ValueError(
                            "Cannot offload an Ascend KV cache whose block payload is "
                            f"non-contiguous: shape={tuple(part.shape)}, "
                            f"stride={part.stride()}"
                        )
                    expected_stride *= size
            factor = unpadded_page_size_bytes // pair_bytes
            if first.shape[0] < num_blocks * factor:
                raise ValueError("QSA K/V pair view has too few physical pages")
            byte_offset = first.storage_offset() * first.element_size()
            manager_stride = physical_stride_bytes * factor
            if byte_offset + (num_blocks - 1) * manager_stride + unpadded_page_size_bytes > (
                first.untyped_storage().nbytes()
            ):
                raise ValueError("QSA K/V pair view exceeds its backing storage")
            raw = torch.empty(0, dtype=torch.int8, device=first.device).set_(first.untyped_storage())
            view = torch.as_strided(
                raw,
                (num_blocks, unpadded_page_size_bytes),
                (manager_stride, 1),
                byte_offset,
            )
            return ((view, unpadded_page_size_bytes),)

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
        num_blocks = kv_cache_config.num_blocks

        requires_layout_adaptation = False
        for group in selected_groups:
            group_spec = get_group_layout(group)
            per_layer_specs = group_spec.kv_cache_specs if isinstance(group_spec, UniformTypeKVCacheSpecs) else {}
            for layer_name in group.layer_names:
                layer_spec = per_layer_specs.get(layer_name, group_spec)
                layer_cache = kv_caches[layer_name]
                if (
                    isinstance(layer_spec, AttentionSpec)
                    and (
                        not isinstance(layer_cache, torch.Tensor)
                        or (layer_cache.ndim >= 1 and layer_cache.shape[0] > num_blocks)
                    )
                ) or (isinstance(layer_spec, MambaSpec) and isinstance(layer_cache, (tuple, list))):
                    requires_layout_adaptation = True
                    break
            if requires_layout_adaptation:
                break

        if not requires_layout_adaptation:
            super().register_kv_caches(kv_caches)  # type: ignore[arg-type]
            return

        mappings = derive_canonical_mappings(
            self.vllm_config,
            kv_cache_config,
            kv_caches,  # type: ignore[arg-type]
        )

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
                        page_size_bytes = layer_spec.unpadded_page_size_bytes
                        view = _attention_block_view(
                            layer_cache,
                            num_blocks,
                            page_size_bytes,
                        )
                        add_view(
                            layer_name,
                            view,
                            page_size_bytes,
                            mappings.get(layer_name),
                        )
                    elif isinstance(layer_cache, (tuple, list)):
                        if group.role is KVCacheGroupRole.HISPARSE_INDEXER and isinstance(
                            layer_spec, AscendSFAIndexerCacheSpec
                        ):
                            from vllm_ascend.hisparse.binding import hisparse_indexer_transfer_views

                            layer = self.vllm_config.compilation_config.static_forward_context[layer_name]
                            layer_cache = hisparse_indexer_transfer_views(layer_cache, layer)
                        views = _canonicalize_split_cache(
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
                    if not isinstance(layer_cache, (tuple, list)) or not layer_cache:
                        raise TypeError(f"Mamba KV cache for {layer_name} must be a non-empty tuple or list")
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
                    if layer_spec.page_size_padded is not None:
                        page_start = _padded_state_page_bounds(layer_cache, num_blocks, layer_spec.page_size_bytes)
                        if page_start is not None:
                            first = layer_cache[0]
                            raw = torch.empty(0, dtype=torch.int8, device=first.device).set_(first.untyped_storage())
                            view = torch.as_strided(
                                raw,
                                (num_blocks, layer_spec.page_size_bytes),
                                (layer_spec.page_size_bytes, 1),
                                page_start,
                            )
                            add_view(layer_name, view, unpadded_page_size_bytes)
                            continue
                    for view, copy_size_bytes in _canonicalize_split_cache(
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

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        # Upstream OffloadingConnector requests LBHNC (HND) for CUDA kernels,
        # which would force non-HiSparse Ascend GQA models onto 4D BNSD even
        # when legacy combined [K|V] pages are non-contiguous (unsupported by
        # arch22 FIA for shapes like head_dim=128). AscendOffloadingConnectorWorker
        # transfers raw block bytes and is layout-agnostic across NHD and HND,
        # so only require BLHNC for HiSparse and let default/env layout apply.
        if vllm_config.attention_config.hisparse_config is not None:
            return "BLHNC"
        return None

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
