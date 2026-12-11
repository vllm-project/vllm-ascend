# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Pack two QSA HiSparse indexer pages in each device-pool block."""

from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

import torch
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

QSA_INDEXER_PAGE_TOKENS = 128
_INDEXER_PAGES_PER_BLOCK = 2
_INDEXER_PAGE_ALIGNMENT = 16


@dataclass(frozen=True, kw_only=True)
class CompactQSAHiSparseIndexerSpec(MLAAttentionSpec):
    """A 256-token allocator block exposing two 128-token kernel pages."""


def compact_qsa_hisparse_indexer(vllm_config: "VllmConfig", groups: list["KVCacheGroup"]) -> list["KVCacheGroup"]:
    """Choose a two-page indexer only if it fits in the existing device slab."""
    from vllm.v1.core.kv_cache_planning import _get_kv_cache_bytes_per_block

    parallel = vllm_config.parallel_config
    if (
        vllm_config.speculative_config is not None
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        return groups
    cache_config = vllm_config.cache_config
    layout = (
        cache_config.get_resolved_kv_cache_layout() if cache_config.kv_cache_layout is not None else KVCacheLayout.BLNHC
    )
    if not layout.is_block_outermost:
        return groups
    source = [spec for group in groups if group.host_resident for spec in group.kv_cache_specs.values()]
    if not source or any(
        spec.block_size != QSA_INDEXER_PAGE_TOKENS or spec.head_size_v != 0 or spec.state_content_bytes is None
        for spec in source
    ):
        return groups

    for index, group in enumerate(groups):
        if group.role != "hisparse_indexer":
            continue
        if not group.kv_cache_specs or any(
            type(spec) is not MLAAttentionSpec
            or spec.block_size != QSA_INDEXER_PAGE_TOKENS
            or spec.tokens_per_state != 4
            or spec.num_heads != 1
            for spec in group.kv_cache_specs.values()
        ):
            return groups

        specs = {
            name: CompactQSAHiSparseIndexerSpec(
                **{
                    field.name: getattr(spec, field.name)
                    for field in fields(spec)
                    if field.init and field.name not in ("block_size", "block_stride_alignment", "page_size_padded")
                },
                block_size=QSA_INDEXER_PAGE_TOKENS * _INDEXER_PAGES_PER_BLOCK,
                block_stride_alignment=_INDEXER_PAGES_PER_BLOCK * _INDEXER_PAGE_ALIGNMENT,
                page_size_padded=None,
            )
            for name, spec in group.kv_cache_specs.items()
        }
        compact_group = replace(group, kv_cache_specs=specs, block_size=next(iter(specs.values())).block_size)
        new_groups = [*groups[:index], compact_group, *groups[index + 1 :]]
        block_stride = _get_kv_cache_bytes_per_block([g for g in groups if not g.host_resident], layout)
        new_stride = _get_kv_cache_bytes_per_block([g for g in new_groups if not g.host_resident], layout)
        if (
            new_stride != block_stride
            or block_stride % (_INDEXER_PAGES_PER_BLOCK * _INDEXER_PAGE_ALIGNMENT)
            or compact_group.page_size_bytes > block_stride // _INDEXER_PAGES_PER_BLOCK
        ):
            return groups
        return new_groups
    return groups


def bind_compact_qsa_hisparse_indexer(kv_cache_config: "KVCacheConfig", kv_caches: dict[str, torch.Tensor]) -> None:
    """Expose affine kernel pages while retaining the shared slab allocation.

    Core places each layer's nominal two-page span near the beginning of
    its group's block. We use the first page there and place the second
    at the same offset in the other half. No other cache group owns these
    block IDs. Both QLI and Mooncake use the resulting constant half stride.
    """
    for group in kv_cache_config.kv_cache_groups:
        if group.role != "hisparse_indexer":
            continue
        for name, spec in group.kv_cache_specs.items():
            if not isinstance(spec, CompactQSAHiSparseIndexerSpec):
                continue
            cache = kv_caches[name]
            num_rows = spec.get_num_kernel_states(QSA_INDEXER_PAGE_TOKENS)
            if (
                cache.ndim != 4
                or cache.shape[:3] != (kv_cache_config.num_blocks, 1, spec.num_states)
                or cache.stride(-2) != cache.shape[-1]
                or cache.stride(-1) != 1
            ):
                raise ValueError(f"Invalid compact HiSparse indexer view for {name!r}")
            itemsize = cache.element_size()
            slot_stride = cache.stride(0)
            kernel_stride, remainder = divmod(slot_stride, _INDEXER_PAGES_PER_BLOCK)
            layer_offset = cache.storage_offset() % slot_stride
            if (
                remainder
                or kernel_stride * itemsize % _INDEXER_PAGE_ALIGNMENT
                or layer_offset * itemsize % _INDEXER_PAGE_ALIGNMENT
                or layer_offset + num_rows * cache.shape[-1] > kernel_stride
            ):
                raise ValueError(f"Compact HiSparse indexer pages do not fit the slab for {name!r}")
            kv_caches[name] = cache.as_strided(
                (cache.shape[0] * _INDEXER_PAGES_PER_BLOCK, 1, num_rows, cache.shape[-1]),
                (kernel_stride, *cache.stride()[1:]),
            )
