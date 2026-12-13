# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bind shared-slab views while retaining Core HiSparse allocation."""

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import torch
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    HiSparseHotSpec,
    HiSparseResidentSpec,
    KVCacheConfig,
    KVCacheSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
    SparseCacheRole,
    UniformTypeKVCacheSpecs,
)

from vllm_ascend.core.kv_cache_interface import AlignedKVCacheTensor, AscendSFAIndexerCacheSpec
from vllm_ascend.hisparse.layout import get_group_layer_layouts, get_hisparse_layout

# Ascend PA_BSND requires block_size >= 16 and divisible by 16.
PA_BLOCK_ALIGNMENT = 16


def _align_hisparse_slab_views(kv_cache_config: KVCacheConfig, kv_caches: dict[str, Any]) -> list[AlignedKVCacheTensor]:
    """Rebase Core's device views onto one aligned slice, without allocating or copying KV."""
    device_tensors = [t for t in kv_cache_config.kv_cache_tensors if not t.host_resident]
    reserved = [t for t in device_tensors if isinstance(t, AlignedKVCacheTensor)]
    if not reserved:
        if any(
            getattr(g.kv_cache_spec, "requires_aligned_device_slab", False) for g in kv_cache_config.kv_cache_groups
        ):
            raise RuntimeError("HiSparse AscendStore device views require a slab alignment reservation.")
        return []
    logical_size_bytes, alignment = reserved[0].logical_size, reserved[0].alignment
    if len(reserved) != len(device_tensors) or any(
        (t.logical_size, t.alignment) != (logical_size_bytes, alignment) for t in reserved
    ):
        raise ValueError("HiSparse device views require a consistent slab alignment reservation.")
    first_view = kv_caches[reserved[0].layers[0]]
    backing_storage = first_view.untyped_storage()
    reserved_bytes = logical_size_bytes + alignment - 1
    if backing_storage.nbytes() < reserved_bytes:
        raise ValueError("HiSparse device slab is missing its reserved alignment padding.")

    # Skip the fewest bytes needed to reach the next aligned address (zero if aligned).
    align_offset_bytes = -backing_storage.data_ptr() % alignment
    aligned_storage = backing_storage[align_offset_bytes : align_offset_bytes + logical_size_bytes]
    for tensor in reserved:
        for name in tensor.layers:
            view = kv_caches[name]
            if view.untyped_storage().data_ptr() != backing_storage.data_ptr():
                raise ValueError("HiSparse device cache views must share one backing allocation.")
            if view.ndim == 1 and view.element_size() == 1:
                # Core gives Resident and Hot the flat byte buffer. Drop all allocator padding.
                if view.storage_offset() != 0 or view.stride(0) != 1 or view.numel() < reserved_bytes:
                    raise ValueError("HiSparse raw device view must cover the reserved slab from its base.")
                kv_caches[name] = view.new_empty(0).set_(aligned_storage, 0, (logical_size_bytes,), (1,))
            else:
                # Typed offsets are in elements and remain relative to the shared slab base.
                kv_caches[name] = view.new_empty(0).set_(
                    aligned_storage, view.storage_offset(), view.size(), view.stride()
                )
    return reserved


def prepare_hisparse_cache_views(
    kv_cache_config: KVCacheConfig, kv_caches: dict[str, Any], forward_context: dict[str, Any]
) -> None:
    """Replace the view objects before Core binds them to layers or registers them with connectors.

    Callers that retain individual tensors before this hook would keep the original views.
    """
    prepared_caches = kv_caches.copy()
    reserved = _align_hisparse_slab_views(kv_cache_config, prepared_caches)
    _bind_dspark_views(kv_cache_config, prepared_caches, forward_context)
    _bind_indexer_views(prepared_caches, get_hisparse_indexer_specs(kv_cache_config), forward_context)
    kv_caches.update(prepared_caches)
    for tensor in reserved:
        tensor.size = tensor.logical_size


def align_hisparse_indexer_specs(
    specs: dict[str, KVCacheSpec],
    *,
    packed_row_bytes: int | None = None,
) -> dict[str, KVCacheSpec]:
    """Declare dense indexer-page and C8 sub-page alignment to Core's planner.

    Core includes this alignment when sizing each physical device block, before
    choosing the block count. Non-sparse source MLA specs and host layout stay
    intact.
    """
    if packed_row_bytes is not None and packed_row_bytes <= 0:
        raise ValueError("HiSparse packed row width must be positive")
    aligned = {}
    for name, spec in specs.items():
        current = spec.get_block_stride_alignment()
        alignment = current
        updates: dict[str, Any] = {}
        if isinstance(spec, AscendSFAIndexerCacheSpec):
            _validate_indexer_spec(spec)
            if spec.cache_sparse_li_c8:
                # K and scale occupy separate contiguous regions within each
                # page. Reserve both before Core computes the layer stride.
                updates["page_size_padded"] = max(spec.page_size_bytes, spec.page_size_padded or 0)
                alignment = math.lcm(alignment, spec.head_size, torch.float32.itemsize)
            else:
                alignment = math.lcm(alignment, spec.page_size_bytes)
        elif packed_row_bytes is not None and isinstance(spec, (HiSparseResidentSpec, HiSparseHotSpec)):
            # Core derives these synthetic specs without the source row alignment.
            # Declare it before shared-slab sizing, never round runtime addresses.
            alignment = math.lcm(alignment, packed_row_bytes)
        elif (
            packed_row_bytes is not None
            and isinstance(spec, MLAAttentionSpec)
            and spec.cache_role is SparseCacheRole.SPARSE
            and spec.block_size >= PA_BLOCK_ALIGNMENT
            and spec.block_size % PA_BLOCK_ALIGNMENT == 0
        ):
            # Declare 16-row C8 PA_BSND sub-page alignment on sparse MLA specs
            # so Core propagates it when deriving HiSparseHotSpec.
            existing = spec.block_stride_alignment
            if existing is None or isinstance(existing, MultipleOf):
                target = MultipleOf(math.lcm(existing.base if existing is not None else 1, PA_BLOCK_ALIGNMENT))
                if target != existing:
                    updates["block_stride_alignment"] = target
            else:
                alignment = math.lcm(alignment, PA_BLOCK_ALIGNMENT * packed_row_bytes)
        if alignment != current:
            updates["block_stride_alignment"] = alignment
        aligned[name] = replace(spec, **updates) if updates else spec
    return aligned


def resolve_ascend_hisparse_specs(
    config: Any, specs: dict[str, KVCacheSpec], attn_layers: dict[str, Any], *, packed: bool
) -> dict[str, KVCacheSpec]:
    """Resolve hybrid geometry before applying the common Ascend alignment."""
    from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

    layout = get_hisparse_layout(specs.values())
    c8_sources = {
        name: spec
        for name, spec in specs.items()
        if packed and isinstance(spec, MLAAttentionSpec) and spec.cache_role is SparseCacheRole.SPARSE
    }
    resolved = layout.resolve_specs(config, specs, attn_layers, c8_sources)
    aligned = align_hisparse_indexer_specs(resolved, packed_row_bytes=C8_ROW_BYTES if packed else None)
    return layout.finalize_specs(config, aligned)


def _bind_dspark_views(config: KVCacheConfig, caches: dict[str, Any], layers: dict[str, Any]) -> None:
    """Keep BF16 DSpark K/V views in the original block-outermost slab."""
    from vllm_ascend.worker.v2.attn_utils import create_cache_component_views

    for group in config.kv_cache_groups:
        if group.host_resident:
            continue
        for name, spec in get_group_layer_layouts(group).items():
            if (
                type(spec) not in (FullAttentionSpec, SlidingWindowSpec)
                or not spec.is_draft
                or spec.dtype != torch.bfloat16
            ):
                continue
            layer = layers.get(name)
            if layer is None:
                continue
            backend = layer.get_attn_backend()
            if not getattr(backend, "uses_contiguous_cache_components", False):
                continue
            cache = caches[name]
            if not isinstance(cache, torch.Tensor) or cache.ndim != 4 or cache.dtype != spec.dtype:
                raise ValueError(f"Invalid HiSparse DSpark backing view for {name}.")
            blocks = cache.shape[0]
            block_stride = cache.stride(0)
            page_elements = spec.real_page_size_bytes // cache.element_size()
            raw = cache.as_strided(((blocks - 1) * block_stride + page_elements,), (1,)).view(torch.int8)
            shapes = [
                backend.get_kv_cache_shape(blocks, spec.block_size, spec.num_kv_heads, size)[1:]
                for size in (spec.head_size, spec.head_size_v)
            ]
            caches[name] = tuple(
                create_cache_component_views(raw, shapes, (spec.dtype, spec.dtype), block_stride * cache.element_size())
            )


def get_hisparse_indexer_specs(
    kv_cache_config: KVCacheConfig,
) -> dict[str, AscendSFAIndexerCacheSpec]:
    """Collect the Ascend indexer specs keyed by layer."""
    indexer_specs = {}
    for group in kv_cache_config.kv_cache_groups:
        for name in group.layer_names:
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[name]
            if isinstance(spec, AscendSFAIndexerCacheSpec):
                indexer_specs[name] = spec

    return indexer_specs


def hisparse_indexer_transfer_views(caches: Sequence[torch.Tensor], layer: Any) -> tuple[torch.Tensor, ...]:
    """Recover logical pages from the dense Indexer alias used by attention."""
    stride = getattr(layer, "hisparse_block_stride", 1)
    if stride > 1:
        (dense_cache,) = caches
        return (dense_cache[::stride],)
    return tuple(caches)


def _validate_indexer_spec(spec: AscendSFAIndexerCacheSpec) -> None:
    if spec.cache_sparse_li_c4:
        raise ValueError("HiSparse indexer C4 is not supported by this adapter.")
    if spec.cache_sparse_li_c8:
        if not (
            (spec.dtype, spec.scale_dtype) in ((torch.int8, torch.float16), (torch.float8_e4m3fn, torch.float32))
            and spec.scale_dim == 1
            and spec.num_kv_heads == 1
            and spec.head_size == 128
            and spec.hisparse_pages_per_block >= 1
            and spec.block_size == 128 * spec.hisparse_pages_per_block
            and spec.sfa_dcp_replicated_indexer_size == 1
        ):
            raise ValueError("HiSparse indexer C8 requires INT8/FP16 or E4M3FN/FP32 K128, block128.")
    elif spec.scale_dim:
        raise ValueError("HiSparse indexer scales require an explicit supported quantization format.")


def _quantized_indexer_views(cache: torch.Tensor, spec: AscendSFAIndexerCacheSpec):
    """Alias the current Core allocation; retain no additional storage owner."""
    pages, heads, block, row_bytes = cache.shape
    stride = cache.stride(0)
    offset = cache.storage_offset()
    factor = spec.hisparse_pages_per_block
    if factor > 1:
        # Core creates a single BLHNC Indexer descriptor at offset zero,
        # with one manager-sized slice per layer. Reinterpret it as
        # [manager, native page, layer, K then scales], without a copy.
        # The last byte of a layer must remain inside each native page.
        if (
            block != spec.block_size
            or block % factor
            or stride % factor
            or offset % spec.page_size_bytes
            or offset + spec.page_size_bytes > stride
        ):
            raise ValueError("Invalid packed HiSparse Indexer manager view.")
        offset //= factor
        stride //= factor
        block //= factor
        pages *= factor
    width = spec.head_size
    key_bytes = block * heads * width
    scale_size = spec.scale_dtype.itemsize
    scale_bytes = block * heads * scale_size
    # Core's view covers all bytes reserved for each token. The Indexer
    # kernels use a page with contiguous K followed by contiguous scales.
    if (
        cache.dtype != spec.dtype
        or (heads, block * factor, row_bytes) != (1, spec.block_size, spec.state_content_size_bytes)
        or cache.stride()[2:] != (row_bytes, 1)
        or pages <= 0
        or stride < key_bytes + scale_bytes
        or stride % width
        or (offset + key_bytes) % scale_size
        or stride % scale_size
        or offset + (pages - 1) * stride + key_bytes + scale_bytes > cache.untyped_storage().nbytes()
    ):
        raise ValueError("Invalid HiSparse C8 indexer K/scale page geometry.")
    key = torch.as_strided(cache, (pages, block, heads, width), (stride, width, width, 1), storage_offset=offset)
    # Reinterpret only a zero-length contiguous alias before constructing the
    # scale view; dtype conversion of a strided tensor would impose unrelated
    # constraints on its last axis. Offsets below are absolute storage offsets.
    raw = torch.as_strided(cache, (0,), (1,), storage_offset=0).view(spec.scale_dtype)
    scale = torch.as_strided(
        raw,
        (pages, block, heads, 1),
        (stride // scale_size, 1, 1, 1),
        storage_offset=(offset + key_bytes) // scale_size,
    )
    return key, scale


def write_hisparse_indexer_c8(key, scale, values, scales, slots) -> None:
    """Write byte-preserving K and scales using this layer's page stride.

    Derive aliases from the current cache tuple, so profiling-cache replacement
    and teardown cannot leave a second set of persistent cache references.
    """
    from vllm_ascend.ops.triton.sfa_indexer_store import store_indexer_key_scale

    block, width = key.shape[1], key.shape[-1]
    count = slots.numel()
    if values.numel() != count * width or scales.numel() != count:
        raise ValueError("HiSparse C8 indexer writes require matching token/slot counts.")
    if (
        values.dtype != key.dtype
        or (key.dtype, scale.dtype) not in ((torch.int8, torch.float16), (torch.float8_e4m3fn, torch.float32))
        or scales.dtype not in (scale.dtype, torch.float32)
    ):
        raise ValueError("HiSparse C8 indexer writes require matching K and scale dtypes.")
    scale_bits = torch.int16 if scale.dtype == torch.float16 else torch.int32
    store_indexer_key_scale(
        values.contiguous().view(torch.int8).reshape(-1, width),
        scales.to(scale.dtype).contiguous().view(scale_bits).reshape(-1),
        slots.reshape(-1),
        key.view(torch.int8),
        scale.view(scale_bits),
        block_size=block,
        key_block_stride=key.stride(0),
        scale_block_stride=scale.stride(0),
    )


def _bind_indexer_views(
    kv_caches: dict[str, Any], indexer_specs: dict[str, AscendSFAIndexerCacheSpec], forward_context: dict[str, Any]
) -> None:
    block_strides = []
    for name, spec in indexer_specs.items():
        cache = kv_caches[name]
        # The indexer kernels address dense pages. Expand the view over the
        # shared slab and let the layer scale its block IDs and write slots.
        if cache.ndim != 4 or cache.shape[1] != spec.num_kv_heads:
            raise ValueError(f"Unexpected HiSparse indexer cache shape for {name}: {tuple(cache.shape)}")
        if spec.cache_sparse_li_c8:
            kv_caches[name] = _quantized_indexer_views(cache, spec)
            block_strides.append((forward_context[name], 1))
            continue
        block_size = cache.shape[2]
        page_elements = block_size * spec.num_kv_heads * spec.head_size
        if cache.stride(0) % page_elements:
            raise ValueError("HiSparse indexer slab stride must be a whole number of indexer pages.")
        block_stride = cache.stride(0) // page_elements
        physical_blocks = (cache.shape[0] - 1) * block_stride + 1
        indexer_cache = torch.as_strided(
            cache,
            size=(physical_blocks, block_size, spec.num_kv_heads, spec.head_size),
            stride=(page_elements, spec.num_kv_heads * spec.head_size, spec.head_size, 1),
        )
        block_strides.append((forward_context[name], block_stride))
        kv_caches[name] = (indexer_cache,)
    for layer, block_stride in block_strides:
        layer.hisparse_block_stride = block_stride
