# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bind shared-slab views while retaining Core HiSparse allocation."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_interface import AlignedKVCacheTensor, AscendSFAIndexerCacheSpec
from vllm_ascend.hisparse.layout import C8_INDEXER_PAGE_SIZE, HISPARSE_PAGE_TYPES, get_hisparse_layout

# Ascend PA_BSND requires block_size >= 16 and divisible by 16.
PA_BLOCK_ALIGNMENT = 16


def is_hisparse_c8_source_spec(spec: KVCacheSpec) -> bool:
    """Whether ``spec`` is a C8 row-packed HiSparse MLA source spec."""
    from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

    return (
        type(spec) is MLAAttentionSpec
        and spec.cache_role is SparseCacheRole.SPARSE
        and spec.head_size == C8_ROW_BYTES
        and spec.dtype in (torch.int8, torch.float8_e4m3fn)
    )


def _align_c8_sparse_mla_spec(spec: MLAAttentionSpec, packed_row_bytes: int) -> MLAAttentionSpec:
    """Declare 16-row C8 PA_BSND sub-page alignment on 16-divisible sparse MLA blocks."""
    if spec.block_size < PA_BLOCK_ALIGNMENT or spec.block_size % PA_BLOCK_ALIGNMENT != 0:
        return spec
    existing = spec.block_stride_alignment
    if existing in (None, 1) or isinstance(existing, MultipleOf):
        base = existing.base if isinstance(existing, MultipleOf) else 1
        target = MultipleOf(math.lcm(base, PA_BLOCK_ALIGNMENT))
        return replace(spec, block_stride_alignment=target) if target != existing else spec
    target_bytes = math.lcm(spec.get_block_stride_alignment(), PA_BLOCK_ALIGNMENT * packed_row_bytes)
    return replace(spec, block_stride_alignment=target_bytes) if target_bytes != existing else spec


def customize_hisparse_source_spec(spec: MLAAttentionSpec) -> MLAAttentionSpec:
    """Declare sub-page/row stride alignment so customize_attention_spec skips MultipleOf(128)."""
    if is_hisparse_c8_source_spec(spec):
        spec = _align_c8_sparse_mla_spec(spec, spec.head_size)
    if spec.block_stride_alignment is None:
        return replace(spec, block_stride_alignment=1)
    return spec


def _align_hisparse_slab_views(kv_cache_config: KVCacheConfig, kv_caches: dict[str, Any]) -> list[AlignedKVCacheTensor]:
    """Rebase Core's device views onto one aligned slice, without allocating or copying KV."""
    device_tensors = [t for t in kv_cache_config.kv_cache_tensors if not t.host_resident]
    reserved = [t for t in device_tensors if isinstance(t, AlignedKVCacheTensor)]
    if not reserved:
        if any(
            getattr(spec, "requires_aligned_device_slab", False)
            for g in kv_cache_config.kv_cache_groups
            for spec in g.kv_cache_specs.values()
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
    indexer_specs = get_hisparse_indexer_specs(kv_cache_config)
    spans = {}
    if any(s.cache_sparse_li_c8 and s.block_size > C8_INDEXER_PAGE_SIZE for s in indexer_specs.values()):
        # TODO: Drop the plain dict fallback after vLLM 0.35 support ends.
        # Newer versions publish view geometry through KVCacheViews.
        if hasattr(kv_caches, "memory"):
            spans = kv_caches.memory.layer_spans.copy()
        _split_indexer_pages(kv_cache_config, prepared_caches, indexer_specs, spans)
    _bind_indexer_views(prepared_caches, indexer_specs, forward_context)
    kv_caches.update(prepared_caches)
    if spans and hasattr(kv_caches, "memory") and hasattr(kv_caches, "kernel_block_sizes"):
        kv_caches.memory = replace(kv_caches.memory, layer_spans=spans)
        sizes = list(kv_caches.kernel_block_sizes)
        for name, spec in indexer_specs.items():
            sizes[kv_cache_config.group_id_by_layer[name]] = spec.block_size
        kv_caches.kernel_block_sizes = tuple(sizes)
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
                # Only the layout planner can combine native kernel pages.
                if spec.block_size != C8_INDEXER_PAGE_SIZE:
                    raise ValueError("HiSparse C8 Indexer input must use 128-token pages.")
                # K and scale occupy separate contiguous regions within each
                # page. Reserve both before Core computes the layer stride.
                updates["page_size_padded"] = max(spec.page_size_bytes, spec.page_size_padded or 0)
                alignment = math.lcm(alignment, spec.head_size, torch.float32.itemsize)
            else:
                alignment = math.lcm(alignment, spec.page_size_bytes)
        elif packed_row_bytes is not None and isinstance(spec, HISPARSE_PAGE_TYPES):
            # Core derives these synthetic specs without the source row alignment.
            # Declare it before shared-slab sizing, never round runtime addresses.
            alignment = math.lcm(alignment, packed_row_bytes)
        elif (
            packed_row_bytes is not None
            and isinstance(spec, MLAAttentionSpec)
            and spec.cache_role is SparseCacheRole.SPARSE
        ):
            aligned[name] = _align_c8_sparse_mla_spec(spec, packed_row_bytes)
            continue
        if alignment != current:
            updates["block_stride_alignment"] = alignment
        aligned[name] = replace(spec, **updates) if updates else spec
    return aligned


def resolve_ascend_hisparse_specs(
    vllm_config: VllmConfig,
    kv_cache_spec: dict[str, KVCacheSpec],
    attn_layers: Mapping[str, Any],
    configs: dict[str, Any],
) -> tuple[dict[str, KVCacheSpec], dict[str, Any]]:
    """Resolve HiSparse specs and apply Ascend indexer/packed-row alignment."""
    from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

    layout = get_hisparse_layout(kv_cache_spec.values())
    c8_sources = {name: spec for name, spec in kv_cache_spec.items() if is_hisparse_c8_source_spec(spec)}
    resolved_specs, resolved_configs = layout.resolve_specs(
        vllm_config, kv_cache_spec, attn_layers, configs, c8_sources
    )
    aligned_specs = align_hisparse_indexer_specs(resolved_specs, packed_row_bytes=C8_ROW_BYTES if c8_sources else None)
    final_specs = layout.finalize_specs(vllm_config, aligned_specs)
    resolved_configs = {name: replace(config, spec=final_specs[name]) for name, config in resolved_configs.items()}
    return final_specs, resolved_configs


def get_hisparse_indexer_specs(
    kv_cache_config: KVCacheConfig,
) -> dict[str, AscendSFAIndexerCacheSpec]:
    """Collect the Ascend indexer specs keyed by layer."""
    indexer_specs = {}
    for group in kv_cache_config.kv_cache_groups:
        for name, spec in group.kv_cache_specs.items():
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
            and spec.block_size > 0
            and spec.block_size % C8_INDEXER_PAGE_SIZE == 0
            and spec.sfa_dcp_replicated_indexer_size == 1
        ):
            raise ValueError("HiSparse indexer C8 requires INT8/FP16 or E4M3FN/FP32 K128 and 128-token kernel pages.")
    elif spec.scale_dim:
        raise ValueError("HiSparse indexer scales require an explicit supported quantization format.")


def _split_indexer_pages(
    config: KVCacheConfig,
    caches: dict[str, Any],
    specs: dict[str, AscendSFAIndexerCacheSpec],
    spans: dict,
) -> None:
    """View the shared slab as [manager block, kernel page, layer, H, N, C].

    Core expands block IDs to block * pages + page. Give each kernel page
    the same fraction of the stride, including padding, so the existing C8
    writer and attention kernels can use the expanded IDs directly.
    """
    for tensor in config.kv_cache_tensors:
        first = tensor.layers[0]
        spec = specs.get(first)
        if spec is None or not spec.cache_sparse_li_c8 or spec.block_size == C8_INDEXER_PAGE_SIZE:
            continue
        pages, remainder = divmod(spec.block_size, C8_INDEXER_PAGE_SIZE)
        if remainder or not pages:
            raise ValueError("Invalid packed HiSparse Indexer block size.")
        native = spec.copy_with_new_block_size(C8_INDEXER_PAGE_SIZE)
        page_stride, remainder = divmod(tensor.block_stride, pages)
        if (
            remainder
            or tensor.block_stride % spec.get_block_stride_alignment()
            or page_stride < len(tensor.layers) * native.page_size_bytes
        ):
            raise ValueError("Invalid packed HiSparse Indexer block stride.")
        # The first layer already includes the pool's storage offset and the
        # tensor offset. Only the relative layer and page strides change.
        descriptor = replace(tensor, offset=0, layer_stride=native.page_size_bytes, block_stride=page_stride)
        views = create_kv_cache_views(
            caches[first].view(torch.int8), native, config.num_blocks * pages, KVCacheLayout.BLHNC, descriptor
        )
        for i, (name, view) in enumerate(zip(tensor.layers, views, strict=True)):
            caches[name] = view
            specs[name] = native
            if name in spans:
                (span,) = spans[name]
                start = tensor.offset + i * descriptor.layer_stride
                spans[name] = tuple(
                    span._replace(offset=start + j * page_stride, length=native.page_size_bytes) for j in range(pages)
                )


def _quantized_indexer_views(cache: torch.Tensor, spec: AscendSFAIndexerCacheSpec):
    """Alias the current Core allocation; retain no additional storage owner."""
    pages, heads, block, row_bytes = cache.shape
    stride = cache.stride(0)
    width = spec.head_size
    key_bytes = block * heads * width
    scale_size = spec.scale_dtype.itemsize
    scale_bytes = block * heads * scale_size
    offset = cache.storage_offset()
    # Core's view covers all bytes reserved for each token. The Indexer
    # kernels use a page with contiguous K followed by contiguous scales.
    if (
        cache.dtype != spec.dtype
        or (heads, block, row_bytes) != (1, spec.block_size, spec.state_content_size_bytes)
        or cache.stride()[2:] != (row_bytes, 1)
        or pages <= 0
        or stride < key_bytes + scale_bytes
        or stride % width
        or (offset + key_bytes) % scale_size
        or stride % scale_size
        or offset + (pages - 1) * stride + key_bytes + scale_bytes > cache.untyped_storage().nbytes()
    ):
        raise ValueError("Invalid HiSparse C8 indexer K/scale page geometry.")
    key = torch.as_strided(cache, (pages, block, heads, width), (stride, width, width, 1))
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


def _bind_dspark_views(
    kv_cache_config: KVCacheConfig,
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
) -> None:
    """Expose separate BF16 K/V planes for device-resident DSpark caches."""
    # TODO: Adapt view binding here if future models use non-BF16/non-SWA draft
    # specs (e.g. MLA/C8) or non-BLHNC block-outermost layouts.
    from vllm_ascend.worker.v2.attn_utils import create_cache_component_views

    for group in kv_cache_config.kv_cache_groups:
        if (
            not getattr(group, "draft_prefix_only", False)
            or group.host_resident
            or not issubclass(group.manager_cls, SlidingWindowManager)
        ):
            continue
        for name, spec in group.kv_cache_specs.items():
            if not isinstance(spec, AttentionSpec) or spec.dtype != torch.bfloat16:
                continue
            layer = forward_context.get(name)
            backend = layer.get_attn_backend() if layer is not None else None
            if backend is not None and getattr(backend, "get_runtime_shapes_and_dtypes", None) is None:
                continue
            cache = kv_caches[name]
            blocks, heads, tokens, width = cache.shape
            block_stride = cache.stride(0)
            span = (blocks - 1) * block_stride + heads * tokens * width
            # Reinterpret the original slab at the same offset and page stride.
            raw = cache.as_strided((span,), (1,)).view(torch.int8)
            head_sizes = (spec.head_size, spec.head_size_v)
            shapes = (
                tuple((blocks, tokens, heads, head_size) for head_size in head_sizes)
                if backend is None
                else tuple(backend.get_kv_cache_shape(blocks, tokens, heads, head_size)[1:] for head_size in head_sizes)
            )
            kv_caches[name] = tuple(
                create_cache_component_views(
                    raw,
                    shapes,
                    (spec.dtype, spec.dtype),
                    block_stride * cache.element_size(),
                )
            )
