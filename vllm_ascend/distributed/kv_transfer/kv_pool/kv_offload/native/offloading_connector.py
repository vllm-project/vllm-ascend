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

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec


def _kernel_block_view(tensor: torch.Tensor, num_rows: int, row_bytes: int) -> torch.Tensor:
    """Alias the payload of each physical kernel block as one int8 row."""
    if tensor.shape[0] < num_rows:
        raise ValueError(f"KV cache tensor has too few physical blocks: {tensor.shape[0]} < {num_rows}")
    expected_stride = 1
    for size, stride in zip(reversed(tensor.shape[1:]), reversed(tensor.stride()[1:])):
        if size > 1 and stride != expected_stride:
            raise ValueError(
                "Ascend KV cache block payload is non-contiguous: "
                f"shape={tuple(tensor.shape)}, stride={tensor.stride()}"
            )
        expected_stride *= size
    itemsize = tensor.element_size()
    stride_bytes = tensor.stride(0) * itemsize
    if stride_bytes < row_bytes:
        raise ValueError(f"Ascend KV cache blocks overlap in storage: stride={stride_bytes}, payload={row_bytes}")
    raw = torch.empty(0, dtype=torch.int8, device=tensor.device).set_(tensor.untyped_storage())
    return raw.as_strided((num_rows, row_bytes), (stride_bytes, 1), tensor.storage_offset() * itemsize)


def _canonicalize_cache_components(
    cache: torch.Tensor | Sequence[torch.Tensor],
    num_blocks: int,
    unpadded_page_size_bytes: int,
    *,
    page_size_bytes: int | None = None,
) -> tuple[tuple[torch.Tensor, int], ...]:
    """Return manager-block views and their copy lengths, aliasing the runner's storage."""
    if isinstance(cache, torch.Tensor) and cache.ndim > 1:
        # A full tensor can present dense page bytes in a different logical axis order.
        axes = sorted(range(1, cache.ndim), key=cache.stride, reverse=True)
        cache = cache.permute(0, *axes)
    parts = (cache,) if isinstance(cache, torch.Tensor) else tuple(cache)
    if not parts or any(not isinstance(part, torch.Tensor) for part in parts):
        raise TypeError("An Ascend KV cache must contain one or more tensors")
    if any(part.ndim == 0 for part in parts):
        raise ValueError("Ascend KV cache components must have a block dimension")
    sizes = tuple(math.prod(part.shape[1:]) * part.element_size() for part in parts)
    if min(sizes) == 0 or unpadded_page_size_bytes <= 0:
        raise ValueError("Ascend KV cache components must be non-empty")

    if isinstance(cache, torch.Tensor) and cache.ndim == 1 and cache.stride(0) == 1:
        # Flat allocations expose the storage of padded manager pages directly.
        width = page_size_bytes or unpadded_page_size_bytes
        raw = cache.view(torch.int8)
        return ((raw[: num_blocks * width].view(num_blocks, width), unpadded_page_size_bytes),)

    # A tensor may explicitly include trailing padding in each manager row.
    if isinstance(cache, torch.Tensor) and sizes[0] == page_size_bytes and sizes[0] > unpadded_page_size_bytes:
        return ((_kernel_block_view(cache, num_blocks, sizes[0]), unpadded_page_size_bytes),)

    components = tuple(zip(parts, sizes))
    if len(components) > 1:
        # Some backends expose a complete row alongside aliases into that row.
        for full, size in sorted(components, key=lambda item: item[1], reverse=True):
            factor, remainder = divmod(unpadded_page_size_bytes, size)
            if remainder:
                continue
            required_rows = num_blocks * factor
            if full.shape[0] < required_rows:
                continue
            if all(
                part.device == full.device
                and part.untyped_storage().data_ptr() == full.untyped_storage().data_ptr()
                and part.stride(0) * part.element_size() == full.stride(0) * full.element_size()
                and full.data_ptr() <= part.data_ptr()
                and part.shape[0] >= required_rows
                and (part.shape[0] == 0 or part[0].is_contiguous())
                and part.data_ptr() + nbytes <= full.data_ptr() + size
                for part, nbytes in components
            ):
                components = ((full, size),)
                break

    kernel_bytes = sum(size for _, size in components)
    blocks_per_page, remainder = divmod(unpadded_page_size_bytes, kernel_bytes)
    if remainder:
        raise ValueError(
            f"Ascend KV cache components do not cover one logical page: {sizes=}, {unpadded_page_size_bytes=}"
        )
    rows = tuple(_kernel_block_view(part, num_blocks * blocks_per_page, size) for part, size in components)
    if blocks_per_page == 1 or all(row.stride(0) == row.shape[1] for row in rows):
        return tuple(
            (row.view(num_blocks, row.shape[1] * blocks_per_page), row.shape[1] * blocks_per_page) for row in rows
        )

    # For interleaved components, check the byte ranges within a repeating kernel row.
    by_storage: dict[tuple[torch.device, int], list[torch.Tensor]] = defaultdict(list)
    for row in rows:
        by_storage[(row.device, row.untyped_storage().data_ptr())].append(row)
    for shared in by_storage.values():
        shared.sort(key=lambda row: row.storage_offset())
        first = shared[0]
        end = first.storage_offset()
        for row in shared:
            start = row.storage_offset()
            if (
                row.stride(0) != first.stride(0)
                or start < end
                or start + row.shape[1] > first.storage_offset() + first.stride(0)
            ):
                raise ValueError(
                    "Cannot coalesce a non-contiguous Ascend KV cache layout with overlapping or inconsistent rows"
                )
            end = start + row.shape[1]
        if len(shared) == len(rows) and first.stride(0) == kernel_bytes:
            # [K0 V0 K1 V1 ...] fills a whole manager page, even though K and V each have gaps.
            view = first.as_strided((num_blocks, unpadded_page_size_bytes), (unpadded_page_size_bytes, 1))
            return ((view, unpadded_page_size_bytes),)

    # Skip padding by registering one payload at the same kernel index in every manager block.
    return tuple((row[index::blocks_per_page], row.shape[1]) for index in range(blocks_per_page) for row in rows)


def _requires_layout_adaptation(spec: object, cache: torch.Tensor | Sequence[torch.Tensor], num_blocks: int) -> bool:
    if isinstance(spec, MambaSpec):
        return isinstance(cache, list)
    if not isinstance(spec, AttentionSpec):
        return False
    if not isinstance(cache, torch.Tensor):
        return True
    if cache.ndim == 0 or cache.shape[0] <= num_blocks:
        return False
    # Upstream can register ordinary manager pages directly. A kernel-row tensor
    # can have padding between the payloads belonging to the same manager page.
    row_bytes = math.prod(cache.shape[1:]) * cache.element_size()
    row_stride = cache.stride(0) * cache.element_size()
    return row_bytes < spec.unpadded_page_size_bytes and (
        row_stride > row_bytes or (row_stride == row_bytes and spec.page_size_bytes > spec.unpadded_page_size_bytes)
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
        group_layouts = [(group, get_group_layer_layouts(group)) for group in selected_groups]
        if not any(
            _requires_layout_adaptation(spec, kv_caches[name], num_blocks)
            for _, layouts in group_layouts
            for name, spec in layouts.items()
        ):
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

        for group, layouts in group_layouts:
            for layer_name, layer_spec in layouts.items():
                if layer_name in refs_by_layer:
                    continue
                layer_cache = kv_caches[layer_name]

                if isinstance(layer_spec, AttentionSpec):
                    if (
                        isinstance(layer_cache, (tuple, list))
                        and group.role is KVCacheGroupRole.HISPARSE_INDEXER
                        and isinstance(layer_spec, AscendSFAIndexerCacheSpec)
                    ):
                        from vllm_ascend.hisparse.binding import hisparse_indexer_transfer_views

                        layer = self.vllm_config.compilation_config.static_forward_context[layer_name]
                        layer_cache = hisparse_indexer_transfer_views(layer_cache, layer)
                    unpadded_page_size_bytes = layer_spec.unpadded_page_size_bytes
                elif isinstance(layer_spec, MambaSpec):
                    unpadded_page_size_bytes = replace(layer_spec, page_size_padded=None).page_size_bytes
                    if isinstance(layer_cache, list) and layer_cache:
                        state_bytes = sum(math.prod(state.shape[1:]) * state.element_size() for state in layer_cache)
                        if state_bytes != unpadded_page_size_bytes:
                            raise ValueError(
                                f"Mamba KV cache page size mismatch for {layer_name}: "
                                f"tensors={state_bytes}, spec={unpadded_page_size_bytes}"
                            )
                    elif not isinstance(layer_cache, torch.Tensor):
                        raise TypeError(f"Mamba KV cache for {layer_name} must be a tensor or a non-empty list")
                else:
                    raise NotImplementedError(f"Unsupported KV cache spec: {type(layer_spec).__name__}")

                views = _canonicalize_cache_components(
                    layer_cache, num_blocks, unpadded_page_size_bytes, page_size_bytes=layer_spec.page_size_bytes
                )
                # A mapping describes one complete page. Recurrent state lists use opaque local refs.
                has_page_mapping = isinstance(layer_spec, AttentionSpec) or isinstance(layer_cache, torch.Tensor)
                mapping = mappings.get(layer_name) if len(views) == 1 and has_page_mapping else None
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
