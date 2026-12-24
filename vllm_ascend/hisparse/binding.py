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
    KVCacheGroupRole,
    KVCacheSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

from vllm_ascend.core.kv_cache_interface import (
    AlignedKVCacheTensor,
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
)
from vllm_ascend.hisparse.layout import HISPARSE_PAGE_TYPES, get_hisparse_layout
from vllm_ascend.hisparse.utils import is_pooled_hisparse_indexer

# Ascend PA_BSND requires block_size >= 16 and divisible by 16.
PA_BLOCK_ALIGNMENT = 16


def is_hisparse_c8_source_spec(spec: KVCacheSpec) -> bool:
    """Whether ``spec`` is a C8 row-packed HiSparse MLA source spec."""
    from vllm_ascend.hisparse.c8 import C8_NOPE_ROW_BYTES, C8_ROW_BYTES

    return (
        type(spec) is MLAAttentionSpec
        and spec.cache_role is SparseCacheRole.SPARSE
        and spec.head_size in (C8_NOPE_ROW_BYTES, C8_ROW_BYTES)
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
    _bind_indexer_views(prepared_caches, _get_indexer_view_specs(kv_cache_config), forward_context)
    _bind_packed_window_views(kv_cache_config, prepared_caches, forward_context)
    kv_caches.update(prepared_caches)
    for tensor in reserved:
        tensor.size = tensor.logical_size


def use_expanded_hisparse_indexer(vllm_config: Any) -> bool:
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if not getattr(transfer, "is_kv_consumer", False):
        return False
    extra = transfer.kv_connector_extra_config or {}
    for child in extra.get("connectors", ()):
        options = child.get("kv_connector_extra_config") or {}
        if (
            child.get("kv_connector") == "MooncakeConnectorV2"
            and options.get("transfer_backend") == "memfabric"
            and options.get("use_layerwise", False)
        ):
            return True
    return False


def align_hisparse_indexer_specs(
    specs: dict[str, KVCacheSpec],
    *,
    packed_row_bytes: int | None = None,
    expand_indexer_pages: bool = False,
) -> dict[str, KVCacheSpec]:
    """Declare dense indexer-page and C8 sub-page alignment to Core's planner.

    Core includes this alignment when sizing each physical device block, before
    choosing the block count. Non-sparse source MLA specs and host layout stay
    intact.
    """
    if packed_row_bytes is not None and packed_row_bytes <= 0:
        raise ValueError("HiSparse packed row width must be positive")
    indexer_page_alignment = 1
    if expand_indexer_pages:
        indexer_page_alignment = math.lcm(
            *(spec.page_size_bytes for spec in specs.values() if isinstance(spec, AscendSFAIndexerCacheSpec))
        )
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
        elif isinstance(spec, AscendIndexerKPoolTailSpec):
            alignment = math.lcm(alignment, spec.unpadded_page_size_bytes // spec.ring_capacity)
        elif packed_row_bytes is not None and isinstance(spec, HISPARSE_PAGE_TYPES):
            # Core derives these synthetic specs without the source row alignment.
            # Declare it before shared-slab sizing, never round runtime addresses.
            alignment = math.lcm(alignment, packed_row_bytes)
        elif (
            packed_row_bytes is not None
            and isinstance(spec, MLAAttentionSpec)
            and spec.cache_role is SparseCacheRole.SPARSE
        ):
            spec = _align_c8_sparse_mla_spec(spec, packed_row_bytes)
            if not expand_indexer_pages:
                aligned[name] = spec
                continue
            alignment = math.lcm(spec.get_block_stride_alignment(), indexer_page_alignment)
        if expand_indexer_pages and getattr(spec, "uses_packed_sfa_main_cache", False):
            alignment = math.lcm(alignment, indexer_page_alignment)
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
    layout = get_hisparse_layout(kv_cache_spec.values())
    c8_sources = {name: spec for name, spec in kv_cache_spec.items() if is_hisparse_c8_source_spec(spec)}
    resolved_specs, resolved_configs = layout.resolve_specs(
        vllm_config, kv_cache_spec, attn_layers, configs, c8_sources
    )
    row_widths = {spec.head_size for spec in c8_sources.values()}
    if len(row_widths) > 1:
        raise ValueError(f"Mixed HiSparse C8 row widths are not supported: {sorted(row_widths)}.")
    row_bytes = next(iter(row_widths)) if row_widths else None
    aligned_specs = align_hisparse_indexer_specs(resolved_specs, packed_row_bytes=row_bytes)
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


def _get_indexer_view_specs(kv_cache_config: KVCacheConfig) -> dict[str, KVCacheSpec]:
    """Collect Ascend SFA indexer, pooled KPool indexer, and KPool tail specs."""
    return {
        name: spec
        for group in kv_cache_config.kv_cache_groups
        for name, spec in group.kv_cache_specs.items()
        if isinstance(spec, (AscendSFAIndexerCacheSpec, AscendIndexerKPoolTailSpec)) or is_pooled_hisparse_indexer(spec)
    }


def hisparse_indexer_transfer_views(caches: Sequence[torch.Tensor], layer: Any) -> tuple[torch.Tensor, ...]:
    """Recover logical pages from the dense Indexer alias used by attention."""
    stride = getattr(layer, "hisparse_block_stride", 1)
    if stride > 1:
        (dense_cache,) = caches
        manager_size = getattr(layer, "hisparse_manager_block_size", dense_cache.shape[1])
        return (
            dense_cache.as_strided(
                ((dense_cache.shape[0] - 1) // stride + 1, manager_size, *dense_cache.shape[2:]),
                (dense_cache.stride(0) * stride, *dense_cache.stride()[1:]),
            ),
        )
    return tuple(caches)


def hisparse_indexer_zero_views(caches: Sequence[torch.Tensor], layer: Any) -> tuple[torch.Tensor, ...]:
    stride = layer.hisparse_block_stride
    if len(caches) == 1:
        return hisparse_indexer_transfer_views(caches, layer)
    # Expanded C8 pages interleave K and scale per kernel page. Zero exactly
    # the combined payload of each manager page, preserving neighboring layers.
    key = caches[0].view(torch.uint8)
    pages_per_block = layer.hisparse_manager_block_size // key.shape[1]
    kernel_bytes = key.stride(0)
    return (
        torch.as_strided(
            key,
            ((key.shape[0] - 1) // stride + 1, pages_per_block * kernel_bytes),
            (stride * kernel_bytes, 1),
        ),
    )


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
            and spec.block_size % 128 == 0
            and spec.sfa_dcp_replicated_indexer_size == 1
        ):
            raise ValueError("HiSparse quantized indexer requires supported K128 scales and whole 128-token pages.")
    elif spec.scale_dim:
        raise ValueError("HiSparse indexer scales require an explicit supported quantization format.")


def _quantized_indexer_views(cache: torch.Tensor, spec: AscendSFAIndexerCacheSpec | AscendMLAAttentionSpec):
    """Alias the current Core allocation; retain no additional storage owner."""
    from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend

    (block,) = AscendHiSparseIndexerBackend.get_supported_kernel_block_sizes()
    pages, heads, manager_size, row_bytes = cache.shape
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
        or (heads, manager_size, row_bytes) != (1, spec.block_size, spec.state_content_size_bytes)
        or manager_size % block
        or cache.stride()[2:] != (row_bytes, 1)
        or pages <= 0
        or stride < manager_size * row_bytes
        or stride % width
        or (offset + key_bytes) % scale_size
        or stride % scale_size
        or offset + (pages - 1) * stride + manager_size * row_bytes > cache.untyped_storage().nbytes()
    ):
        raise ValueError("Invalid HiSparse C8 indexer K/scale page geometry.")
    if manager_size != block:
        # Store contiguous K and scale for each 128-token subpage. The
        # expanded aliases span slab gaps, which are skipped by physical IDs.
        kernel_bytes = key_bytes + scale_bytes
        block_stride, remainder = divmod(stride, kernel_bytes)
        if remainder:
            raise ValueError("HiSparse C8 Indexer slab stride must cover whole kernel pages.")
        pages = (pages - 1) * block_stride + manager_size // block
        stride = kernel_bytes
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
    kv_caches: dict[str, Any],
    indexer_specs: Mapping[str, KVCacheSpec],
    forward_context: dict[str, Any],
) -> None:
    from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend

    (kernel_block_size,) = AscendHiSparseIndexerBackend.get_supported_kernel_block_sizes()
    block_strides = []
    for name, spec in indexer_specs.items():
        cache = kv_caches[name]
        if is_pooled_hisparse_indexer(spec):
            kv_caches[name] = _quantized_indexer_views(cache, spec)
            continue
        if isinstance(spec, AscendIndexerKPoolTailSpec):
            kv_caches[name] = (cache.squeeze(1),)
            continue
        assert isinstance(spec, AscendSFAIndexerCacheSpec)
        # The indexer kernels address dense pages. Expand the view over the
        # shared slab and let the layer scale its block IDs and write slots.
        if cache.ndim != 4 or cache.shape[1] != spec.num_kv_heads:
            raise ValueError(f"Unexpected HiSparse indexer cache shape for {name}: {tuple(cache.shape)}")
        if spec.cache_sparse_li_c8:
            kv_caches[name] = _quantized_indexer_views(cache, spec)
            stride = cache.stride(0) // kv_caches[name][0].stride(0)
            block_strides.append((forward_context[name], cache.shape[2], stride))
            continue
        manager_size = cache.shape[2]
        block_size = min(kernel_block_size, manager_size)
        page_elements = block_size * spec.num_kv_heads * spec.head_size
        if manager_size % block_size or cache.stride(0) % page_elements:
            raise ValueError("HiSparse indexer slab stride must be a whole number of indexer pages.")
        block_stride = cache.stride(0) // page_elements
        physical_blocks = (cache.shape[0] - 1) * block_stride + manager_size // block_size
        indexer_cache = torch.as_strided(
            cache,
            size=(physical_blocks, block_size, spec.num_kv_heads, spec.head_size),
            stride=(page_elements, spec.num_kv_heads * spec.head_size, spec.head_size, 1),
        )
        block_strides.append((forward_context[name], manager_size, block_stride))
        kv_caches[name] = (indexer_cache,)
    for layer, manager_size, block_stride in block_strides:
        layer.hisparse_manager_block_size = manager_size
        layer.hisparse_block_stride = block_stride


def _bind_packed_window_views(kv_cache_config, kv_caches, forward_context) -> None:
    from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

    for group in kv_cache_config.kv_cache_groups:
        if group.host_resident or not issubclass(group.manager_cls, SlidingWindowManager):
            continue
        for name, spec in group.kv_cache_specs.items():
            layer = forward_context.get(name)
            impl = getattr(layer, "impl", None)
            if impl is None or not getattr(impl, "uses_physical_c8_window_pages", False):
                continue

            cache = kv_caches[name]
            page_bytes = spec.block_size * C8_ROW_BYTES
            stride, remainder = divmod(cache.stride(0), page_bytes)
            if (
                cache.dtype not in (torch.int8, torch.float8_e4m3fn)
                or cache.shape[1:] != (1, spec.block_size, C8_ROW_BYTES)
                or cache.stride()[2:] != (C8_ROW_BYTES, 1)
                or not stride
                or remainder
            ):
                raise ValueError(
                    "HiSparse Loop Window requires packed C8 pages with a whole-page stride: "
                    f"shape={tuple(cache.shape)}, stride={cache.stride()}, dtype={cache.dtype}"
                )
            pages = (cache.shape[0] - 1) * stride + 1
            kv_caches[name] = (
                torch.as_strided(
                    cache,
                    (pages, spec.block_size, 1, C8_ROW_BYTES),
                    (page_bytes, C8_ROW_BYTES, C8_ROW_BYTES, 1),
                ),
            )
            impl.block_stride = stride
            layer.hisparse_block_stride = stride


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


def get_hisparse_push_window_alignment(vllm_config, groups) -> int:
    """Return the prefix alignment of a HiSparse Push consumer."""
    cache = getattr(vllm_config, "cache_config", None)
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    # Push sees a child transfer config. The resolved cache groups, rather
    # than that config's connector list, carry the Indexer page geometry.
    if not (
        getattr(cache, "enable_prefix_caching", False)
        and getattr(transfer, "is_kv_consumer", False)
        and any(group.role is KVCacheGroupRole.HISPARSE_INDEXER for group in groups)
    ):
        return 0
    dcp = vllm_config.parallel_config.decode_context_parallel_size
    sizes = []
    for group in groups:
        spec = get_group_layout(group)
        if getattr(group, "prefix_cacheable", getattr(spec, "prefix_cacheable", True)):
            sizes.append(spec.block_size * (dcp if spec.dcp_sharded else 1))
    return math.lcm(*sizes)


def adapt_hisparse_window_retention(vllm_config: Any, groups: list[Any]) -> list[Any]:
    """Extend Window retention across HiSparse's coarse prefix alignment."""
    from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, UniformTypeKVCacheSpecs
    from vllm_ascend.core.single_type_kv_cache_manager import HiSparsePushWindowManager
    from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec, is_glm54_model

    if not (use_expanded_hisparse_indexer(vllm_config) and is_glm54_model(vllm_config)):
        return groups
    alignment = get_hisparse_push_window_alignment(vllm_config, groups)
    if not alignment:
        return groups
    lookahead = max(0, getattr(vllm_config, "num_hash_lookahead_tokens", 0) - 1)
    result = []
    for group in groups:
        layouts = get_group_layer_layouts(group)
        if not all(isinstance(spec, Glm54WindowCacheSpec) for spec in layouts.values()):
            result.append(group)
            continue
        block_size = next(iter(layouts.values())).block_size
        if alignment <= block_size:
            result.append(group)
            continue
        # Keep the last reusable Window across the possible distance to the
        # coarse boundary, including Core's existing lookahead allowance.
        updated_layouts = {
            name: replace(spec, extra_retained_tokens=alignment + max(spec.extra_retained_tokens, lookahead))
            for name, spec in layouts.items()
        }
        if not isinstance(group, KVCacheGroupSpec):
            params = group.manager_config.params
            manager_config = replace(
                group.manager_config,
                manager_cls=HiSparsePushWindowManager,
                params=replace(params, extra_retained_tokens=alignment + max(params.extra_retained_tokens, lookahead)),
            )
            result.append(replace(group, kv_cache_specs=updated_layouts, manager_config=manager_config))
        else:
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = UniformTypeKVCacheSpecs.from_specs(updated_layouts)
                assert spec is not None
            else:
                spec = next(iter(updated_layouts.values()))
            result.append(replace(group, kv_cache_spec=spec))
    return result
