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
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts, get_group_layout
from vllm_ascend.core.kv_cache_interface import AlignedKVCacheTensor, AscendSFAIndexerCacheSpec
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import HiSparseHotSpec, HiSparseResidentSpec

    _SYNTHETIC_PAGE_SPECS: tuple[type[KVCacheSpec], ...] = (HiSparseHotSpec, HiSparseResidentSpec)
else:
    from vllm.v1.kv_cache_interface import HiSparsePageSpec

    _SYNTHETIC_PAGE_SPECS = (HiSparsePageSpec,)

# Ascend PA_BSND requires block_size >= 16 and divisible by 16.
PA_BLOCK_ALIGNMENT = 16
_INDEXER_C8_KERNEL_BLOCK_SIZE = 128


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
            getattr(get_group_layout(g), "requires_aligned_device_slab", False) for g in kv_cache_config.kv_cache_groups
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
    indexer_specs = get_hisparse_indexer_specs(kv_cache_config)
    _bind_indexer_views(prepared_caches, indexer_specs, forward_context)
    if any(spec.block_size > _INDEXER_C8_KERNEL_BLOCK_SIZE for spec in indexer_specs.values()):
        _bind_mamba_views(prepared_caches, kv_cache_config)
        _bind_draft_mla_views(prepared_caches, kv_cache_config, forward_context)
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
        elif packed_row_bytes is not None and isinstance(spec, _SYNTHETIC_PAGE_SPECS):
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
    configs: dict[str, Any] | None = None,
) -> tuple[dict[str, KVCacheSpec], dict[str, Any]]:
    """Resolve HiSparse specs and apply Ascend indexer/packed-row alignment."""
    from vllm.v1.hisparse.binding import resolve_hisparse_specs

    from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

    packed_row_bytes = (
        C8_ROW_BYTES if any(is_hisparse_c8_source_spec(spec) for spec in kv_cache_spec.values()) else None
    )
    resolved_configs = configs or {}
    if vllm_version_is("0.34.0"):
        resolved_specs = resolve_hisparse_specs(vllm_config, kv_cache_spec, attn_layers)
        return align_hisparse_indexer_specs(resolved_specs, packed_row_bytes=packed_row_bytes), resolved_configs
    resolved_configs = resolve_hisparse_specs(
        vllm_config,
        {name: replace(resolved_configs[name], spec=spec) for name, spec in kv_cache_spec.items()},
        attn_layers,
    )
    resolved_specs = {name: config.spec for name, config in resolved_configs.items()}
    aligned_specs = align_hisparse_indexer_specs(resolved_specs, packed_row_bytes=packed_row_bytes)
    resolved_configs = {name: replace(config, spec=aligned_specs[name]) for name, config in resolved_configs.items()}
    return aligned_specs, resolved_configs


def get_hisparse_indexer_specs(
    kv_cache_config: KVCacheConfig,
) -> dict[str, AscendSFAIndexerCacheSpec]:
    """Collect the Ascend indexer specs keyed by layer."""
    indexer_specs = {}
    for group in kv_cache_config.kv_cache_groups:
        for name, spec in get_group_layer_layouts(group).items():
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
            and spec.block_size >= _INDEXER_C8_KERNEL_BLOCK_SIZE
            and spec.block_size % _INDEXER_C8_KERNEL_BLOCK_SIZE == 0
            and spec.sfa_dcp_replicated_indexer_size == 1
        ):
            raise ValueError(
                "HiSparse indexer C8 requires INT8/FP16 or E4M3FN/FP32 K128, block_size a multiple of 128."
            )
    elif spec.scale_dim:
        raise ValueError("HiSparse indexer scales require an explicit supported quantization format.")


def _quantized_indexer_views(
    cache: torch.Tensor, spec: AscendSFAIndexerCacheSpec
) -> tuple[tuple[torch.Tensor, torch.Tensor], int, int]:
    """Alias the current Core allocation; retain no additional storage owner.

    Returns ``((key, scale), block_stride_pages, pages_per_block)``.
    When ``spec.block_size == 128`` (single-page blocks), ``block_stride_pages == 1``
    and ``pages_per_block == 1`` match the original direct-page addressing.
    When ``spec.block_size == 128 * pages_per_block`` (multi-page blocks packed
    inside a larger shared slab, e.g. Kimi K3.1 hybrid KDA), every 128-token
    sub-page ``(b, j)`` sits at dense page index ``b * block_stride_pages + j``
    with uniform page stride ``16,896 B``.
    """
    pages, heads, block, row_bytes = cache.shape
    stride = cache.stride(0)
    width = spec.head_size
    kernel_block = _INDEXER_C8_KERNEL_BLOCK_SIZE
    pages_per_block, remainder = divmod(block, kernel_block)
    key_bytes = kernel_block * heads * width
    scale_size = spec.scale_dtype.itemsize
    scale_bytes = kernel_block * heads * scale_size
    page_bytes = key_bytes + scale_bytes
    offset = cache.storage_offset()
    # Core's view covers all bytes reserved for each token. The Indexer
    # kernels use a 128-token page with contiguous K followed by contiguous scales.
    if (
        cache.dtype != spec.dtype
        or remainder != 0
        or pages_per_block <= 0
        or (heads, block, row_bytes) != (1, spec.block_size, spec.state_content_size_bytes)
        or cache.stride()[2:] != (row_bytes, 1)
        or pages <= 0
        or stride < pages_per_block * page_bytes
        or stride % width
        or (offset + key_bytes) % scale_size
        or stride % scale_size
        or offset + (pages - 1) * stride + pages_per_block * page_bytes > cache.untyped_storage().nbytes()
    ):
        raise ValueError("Invalid HiSparse C8 indexer K/scale page geometry.")

    raw = torch.as_strided(cache, (0,), (1,), storage_offset=0).view(spec.scale_dtype)
    if pages_per_block == 1:
        key = torch.as_strided(cache, (pages, kernel_block, heads, width), (stride, width, width, 1))
        scale = torch.as_strided(
            raw,
            (pages, kernel_block, heads, 1),
            (stride // scale_size, 1, 1, 1),
            storage_offset=(offset + key_bytes) // scale_size,
        )
        return (key, scale), 1, 1

    if stride % page_bytes:
        raise ValueError(
            f"Multi-page HiSparse C8 indexer requires block stride ({stride}) divisible by page size ({page_bytes})."
        )
    block_stride_pages = stride // page_bytes
    physical_pages = (pages - 1) * block_stride_pages + pages_per_block
    key = torch.as_strided(cache, (physical_pages, kernel_block, heads, width), (page_bytes, width, width, 1))
    scale = torch.as_strided(
        raw,
        (physical_pages, kernel_block, heads, 1),
        (page_bytes // scale_size, 1, 1, 1),
        storage_offset=(offset + key_bytes) // scale_size,
    )
    return (key, scale), block_stride_pages, pages_per_block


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
            views, block_stride_pages, pages_per_block = _quantized_indexer_views(cache, spec)
            kv_caches[name] = views
            block_strides.append((forward_context[name], block_stride_pages, pages_per_block))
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
        block_strides.append((forward_context[name], block_stride, 1))
        kv_caches[name] = (indexer_cache,)
    for layer, block_stride, pages_per_block in block_strides:
        layer.hisparse_block_stride = block_stride
        layer.hisparse_pages_per_block = pages_per_block


def _bind_mamba_views(kv_caches: dict[str, Any], kv_cache_config: KVCacheConfig) -> None:
    """Split Core's flat per-layer Mamba view into strided ``[conv_state, ssm_state]`` tensors."""
    for group in kv_cache_config.kv_cache_groups:
        for name, spec in get_group_layer_layouts(group).items():
            if not isinstance(spec, MambaSpec) or name not in kv_caches:
                continue
            cache = kv_caches[name]
            if not isinstance(cache, torch.Tensor):
                continue
            num_blocks = cache.shape[0]
            block_stride = cache.stride(0) * cache.element_size()
            base_offset = cache.storage_offset() * cache.element_size()
            storage_nbytes = cache.untyped_storage().nbytes()
            offset = base_offset
            views: list[torch.Tensor] = []
            for shape, dtype in zip(spec.shapes, spec.dtypes, strict=True):
                itemsize = dtype.itemsize
                if offset % itemsize or block_stride % itemsize:
                    raise ValueError(f"HiSparse Mamba cache component for {name} is not aligned to {dtype}.")
                comp_bytes = math.prod(shape) * itemsize
                if num_blocks > 0 and offset + (num_blocks - 1) * block_stride + comp_bytes > storage_nbytes:
                    raise ValueError(f"HiSparse Mamba cache view for {name} exceeds backing storage.")
                dense_strides = tuple(math.prod(shape[d + 1 :]) for d in range(len(shape)))
                raw = torch.as_strided(cache, (0,), (1,), storage_offset=0).view(dtype)
                views.append(
                    torch.as_strided(
                        raw,
                        (num_blocks, *shape),
                        (block_stride // itemsize, *dense_strides),
                        storage_offset=offset // itemsize,
                    )
                )
                alignment = getattr(spec, "state_alignment", 1)
                offset += (comp_bytes + alignment - 1) // alignment * alignment
            kv_caches[name] = views


def _bind_draft_mla_views(
    kv_caches: dict[str, Any],
    kv_cache_config: KVCacheConfig,
    forward_context: dict[str, Any],
) -> None:
    """Reshape Core's single-layer DSpark draft MLA view into kernel-block strided views."""
    tensor_by_layer = {
        layer_name: tensor
        for tensor in kv_cache_config.kv_cache_tensors
        if not tensor.host_resident
        for layer_name in tensor.layers
    }
    for group in kv_cache_config.kv_cache_groups:
        if group.host_resident:
            continue
        for name, spec in get_group_layer_layouts(group).items():
            if not (isinstance(spec, AttentionSpec) and spec.is_draft) or name not in kv_caches:
                continue
            cache = kv_caches[name]
            if not isinstance(cache, torch.Tensor):
                continue
            tensor = tensor_by_layer.get(name)
            if tensor is None:
                continue
            num_blocks = kv_cache_config.num_blocks
            kernel_block_size = min(spec.block_size, _INDEXER_C8_KERNEL_BLOCK_SIZE)
            pages_per_block, remainder = divmod(spec.block_size, kernel_block_size)
            if remainder != 0 or pages_per_block <= 0:
                raise ValueError(
                    f"HiSparse draft MLA layer {name} block_size={spec.block_size} "
                    f"must be divisible by {kernel_block_size}."
                )
            dtype = spec.dtype
            dtype_size = dtype.itemsize
            block_stride = tensor.block_stride
            if block_stride % (pages_per_block * dtype_size):
                raise ValueError(
                    f"HiSparse draft MLA layer {name} block_stride={block_stride} must divide evenly into "
                    f"{pages_per_block} dtype-aligned kernel slots."
                )
            slot_stride_bytes = block_stride // pages_per_block
            num_kernel_blocks = num_blocks * pages_per_block
            base_offset_bytes = cache.storage_offset() * cache.element_size()
            if base_offset_bytes % dtype_size:
                raise ValueError(f"HiSparse draft MLA layer {name} offset={base_offset_bytes} is not dtype-aligned.")

            layer = forward_context.get(name)
            attn_impl = getattr(layer, "impl", None)
            use_flashmla = bool(getattr(attn_impl, "use_flashmla", False))
            nope_dim = getattr(attn_impl, "kv_lora_rank", None)
            rope_dim = getattr(attn_impl, "qk_rope_head_dim", None)
            if nope_dim is None or rope_dim is None or nope_dim + rope_dim > spec.head_size:
                nope_dim = spec.head_size
                rope_dim = 0
            fused_dim = nope_dim + rope_dim
            slot_payload_bytes = kernel_block_size * spec.num_kv_heads * fused_dim * dtype_size
            if slot_payload_bytes > slot_stride_bytes:
                raise ValueError(
                    f"HiSparse draft MLA layer {name} kernel slot ({slot_stride_bytes} B) "
                    f"is smaller than payload ({slot_payload_bytes} B)."
                )
            storage_nbytes = cache.untyped_storage().nbytes()
            if (
                num_kernel_blocks > 0
                and base_offset_bytes + (num_kernel_blocks - 1) * slot_stride_bytes + slot_payload_bytes
                > storage_nbytes
            ):
                raise ValueError(f"HiSparse draft MLA view for {name} exceeds backing storage.")

            typed_zero = torch.as_strided(cache, (0,), (1,), storage_offset=0).view(dtype)
            slot_stride_elems = slot_stride_bytes // dtype_size
            if use_flashmla or rope_dim == 0:
                kv_caches[name] = torch.as_strided(
                    typed_zero,
                    size=(num_kernel_blocks, kernel_block_size, spec.num_kv_heads, fused_dim),
                    stride=(slot_stride_elems, spec.num_kv_heads * fused_dim, fused_dim, 1),
                    storage_offset=base_offset_bytes // dtype_size,
                )
            else:
                k_block_bytes = kernel_block_size * spec.num_kv_heads * nope_dim * dtype_size
                k_view = torch.as_strided(
                    typed_zero,
                    size=(num_kernel_blocks, kernel_block_size, spec.num_kv_heads, nope_dim),
                    stride=(slot_stride_elems, spec.num_kv_heads * nope_dim, nope_dim, 1),
                    storage_offset=base_offset_bytes // dtype_size,
                )
                v_view = torch.as_strided(
                    typed_zero,
                    size=(num_kernel_blocks, kernel_block_size, spec.num_kv_heads, rope_dim),
                    stride=(slot_stride_elems, spec.num_kv_heads * rope_dim, rope_dim, 1),
                    storage_offset=(base_offset_bytes + k_block_bytes) // dtype_size,
                )
                kv_caches[name] = (k_view, v_view)
