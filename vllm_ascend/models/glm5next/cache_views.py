# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pooled-cache physical views for GLM-Next."""

from collections.abc import Callable

import torch
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    get_kv_cache_compression_ratio,
)
from vllm_ascend.quantization.utils import enable_fa_quant
from vllm_ascend.utils import is_c8_mxfp_kv_quant


def _row_major_strides(shape: tuple[int, ...]) -> list[int]:
    strides = [1] * len(shape)
    for dim_idx in range(len(shape) - 2, -1, -1):
        strides[dim_idx] = strides[dim_idx + 1] * shape[dim_idx + 1]
    return strides


def view_kpool_tail_cache(
    layer_name: str,
    kv_cache_spec: AscendIndexerKPoolTailSpec,
    raw_cache: torch.Tensor | tuple[torch.Tensor, ...],
    num_blocks: int,
) -> list[torch.Tensor]:
    if not isinstance(raw_cache, torch.Tensor):
        raise ValueError(f"KPool tail cache for {layer_name} must use one raw tensor.")
    typed_slot = raw_cache.view(kv_cache_spec.dtype)
    dtype_size = get_dtype_size(kv_cache_spec.dtype)
    page_el = typed_slot.numel() // num_blocks if num_blocks else 0
    tail_block_el = kv_cache_spec.unpadded_page_size_bytes // dtype_size
    if num_blocks and tail_block_el > page_el:
        raise ValueError(
            f"KPool tail cache for {layer_name} does not fit one small page: "
            f"tail={tail_block_el} elements, page={page_el} elements."
        )
    return [
        torch.as_strided(
            typed_slot,
            size=(num_blocks, kv_cache_spec.ring_capacity, 2 * kv_cache_spec.head_size),
            stride=(page_el, 2 * kv_cache_spec.head_size, 1),
        )
    ]


def view_compressed_indexer_cache(
    layer_name: str,
    kv_cache_spec: AscendMLAAttentionSpec,
    raw_cache: torch.Tensor | tuple[torch.Tensor, ...],
    attn_backend: AttentionBackend,
    kernel_block_size: int,
) -> tuple[torch.Tensor, ...]:
    if isinstance(raw_cache, tuple):
        if len(raw_cache) != 1:
            raise ValueError(f"Compressed indexer cache for {layer_name} must be a single tensor.")
        raw_single = raw_cache[0]
    else:
        raw_single = raw_cache
    compression_ratio = get_kv_cache_compression_ratio(kv_cache_spec)
    indexer_kernel_block_size = kernel_block_size // compression_ratio
    num_blocks = raw_single.numel() // kv_cache_spec.page_size_bytes
    num_blocks_per_kv_block = kv_cache_spec.num_states // indexer_kernel_block_size
    shape = tuple(
        attn_backend.get_kv_cache_shape(
            num_blocks * num_blocks_per_kv_block,
            indexer_kernel_block_size,
            kv_cache_spec.num_kv_heads,
            kv_cache_spec.head_size,
        )
    )
    strides = _row_major_strides(shape)
    typed_slot = raw_single.view(kv_cache_spec.dtype)
    if kv_cache_spec.scale_dim:
        # Each kernel block holds a contiguous K region followed by scales.
        # Interleave these regions when one scheduler page contains multiple
        # kernel blocks, so both tensors have a uniform physical block stride.
        page_bytes = kv_cache_spec.page_size_bytes // num_blocks_per_kv_block
        key_bytes = strides[0] * get_dtype_size(kv_cache_spec.dtype)
        scale_shape = (*shape[:-1], kv_cache_spec.scale_dim)
        scale_strides = _row_major_strides(scale_shape)
        scale_bytes = scale_strides[0] * get_dtype_size(kv_cache_spec.scale_dtype)
        if (
            kv_cache_spec.page_size_bytes % num_blocks_per_kv_block
            or page_bytes < key_bytes + scale_bytes
            or page_bytes % get_dtype_size(kv_cache_spec.scale_dtype)
        ):
            raise ValueError(f"Compressed indexer key and scale for {layer_name} do not fit aligned kernel pages.")
        strides[0] = page_bytes // get_dtype_size(kv_cache_spec.dtype)
        scale_strides[0] = page_bytes // get_dtype_size(kv_cache_spec.scale_dtype)
        scale_slot = raw_single.view(kv_cache_spec.scale_dtype)
        return (
            torch.as_strided(typed_slot, size=shape, stride=tuple(strides)),
            torch.as_strided(
                scale_slot,
                size=scale_shape,
                stride=tuple(scale_strides),
                storage_offset=scale_slot.storage_offset() + key_bytes // get_dtype_size(kv_cache_spec.scale_dtype),
            ),
        )
    if strides[0] * shape[0] != typed_slot.numel():
        raise ValueError(
            f"Compressed indexer cache for {layer_name} does not exactly fill the small slot: "
            f"packed={strides[0] * shape[0]} elements, slot={typed_slot.numel()}."
        )
    return (torch.as_strided(typed_slot, size=shape, stride=tuple(strides)),)


def _view_nope_main_mla_cache(
    kv_cache_spec: AscendMLAAttentionSpec,
    raw_cache: torch.Tensor,
    attn_backend: AttentionBackend,
    kernel_block_size: int,
) -> list[torch.Tensor]:
    num_blocks = raw_cache.numel() // kv_cache_spec.page_size_bytes
    num_blocks_per_kv_block = kv_cache_spec.num_states // kernel_block_size
    shape = tuple(
        attn_backend.get_kv_cache_shape(
            num_blocks * num_blocks_per_kv_block,
            kernel_block_size,
            kv_cache_spec.num_kv_heads,
            kv_cache_spec.head_size,
        )
    )
    strides = _row_major_strides(shape)
    typed_slot = raw_cache.view(kv_cache_spec.dtype)
    k_cache = torch.as_strided(typed_slot, size=shape, stride=tuple(strides))
    rope_cache = torch.as_strided(
        typed_slot,
        size=(*shape[:-1], 0),
        stride=tuple(strides[:-1]) + (1,),
    )
    return [k_cache, rope_cache]


def view_glm5_next_cache(
    layer_name: str,
    kv_cache_spec: KVCacheSpec,
    raw_cache: torch.Tensor | tuple[torch.Tensor, ...],
    *,
    attn_backend: AttentionBackend,
    kernel_block_size: int,
    num_blocks: int,
    get_kv_cache_dims: Callable[[str, AttentionSpec], tuple[int, int]],
) -> list[torch.Tensor] | tuple[torch.Tensor, ...] | None:
    """Build the pooled-cache views for one GLM-Next layer.

    Returns the view container the runner registers for the layer, or None
    when the spec is not owned by the GLM-Next pooled layout, so the caller
    falls through to its generic reshape paths.
    """
    if isinstance(kv_cache_spec, AscendIndexerKPoolTailSpec):
        return view_kpool_tail_cache(layer_name, kv_cache_spec, raw_cache, num_blocks)
    if isinstance(kv_cache_spec, AscendMLAAttentionSpec) and getattr(
        kv_cache_spec, "indexes_kv_by_block_stride", False
    ):
        if get_kv_cache_compression_ratio(kv_cache_spec) > 1:
            return view_compressed_indexer_cache(layer_name, kv_cache_spec, raw_cache, attn_backend, kernel_block_size)
        _k_dim, v_dim = get_kv_cache_dims(layer_name, kv_cache_spec)
        if v_dim == 0:
            return _view_nope_main_mla_cache(kv_cache_spec, raw_cache, attn_backend, kernel_block_size)
    return None


def allocate_glm5next_kpool_tail_tensor(
    kv_cache_tensor,
    shared_names: list[str],
    layer_kv_cache_spec: dict[str, KVCacheSpec],
    allocate_fn: Callable[[int], torch.Tensor],
) -> dict[str, torch.Tensor] | None:
    """Allocate the shared small-page backing for GLM5Next KPool tail slots."""
    if not any(isinstance(layer_kv_cache_spec[name], AscendIndexerKPoolTailSpec) for name in shared_names):
        return None
    raw_tensor = allocate_fn(kv_cache_tensor.size)
    return {layer_name: raw_tensor for layer_name in shared_names}


def reshape_glm5next_kv_cache_layer(
    layer_name: str,
    kv_cache_spec: KVCacheSpec,
    raw_cache: torch.Tensor | tuple[torch.Tensor, ...],
    *,
    attn_backend: AttentionBackend | None,
    num_blocks: int,
    kernel_block_size: int,
) -> tuple[bool, list[torch.Tensor] | tuple[torch.Tensor, ...] | None]:
    """Build GLM5Next KPool tail and compressed indexer views in MRV2."""
    if isinstance(kv_cache_spec, AscendIndexerKPoolTailSpec):
        return True, view_kpool_tail_cache(layer_name, kv_cache_spec, raw_cache, num_blocks)
    if (
        isinstance(kv_cache_spec, AscendMLAAttentionSpec)
        and getattr(kv_cache_spec, "model_version", None) == "glm5_next"
        and get_kv_cache_compression_ratio(kv_cache_spec) > 1
    ):
        if attn_backend is None:
            raise ValueError(f"Compressed indexer cache for {layer_name} requires an attention backend.")
        return True, view_compressed_indexer_cache(
            layer_name,
            kv_cache_spec,
            raw_cache,
            attn_backend,
            kernel_block_size * get_kv_cache_compression_ratio(kv_cache_spec),
        )
    return False, None


def can_use_glm_unified_kv_cache(
    vllm_config,
    kv_cache_config,
    attn_groups,
    kernel_block_sizes,
    *,
    uses_specialized_allocator: bool | Callable[[], bool],
    runtime_cache_groups,
    c8_mxfp_enabled: bool | Callable[[], bool] | None = None,
    fa_quant_enabled: bool | Callable[[], bool] | None = None,
) -> bool:
    """Gate GLM's unified-pool path while legacy specialized modes remain active."""
    if uses_specialized_allocator() if callable(uses_specialized_allocator) else uses_specialized_allocator:
        return False
    is_c8_mxfp = (
        is_c8_mxfp_kv_quant(vllm_config)
        if c8_mxfp_enabled is None
        else (c8_mxfp_enabled() if callable(c8_mxfp_enabled) else c8_mxfp_enabled)
    )
    if is_c8_mxfp:
        return False
    is_fa_quant = (
        enable_fa_quant(vllm_config)
        if fa_quant_enabled is None
        else (fa_quant_enabled() if callable(fa_quant_enabled) else fa_quant_enabled)
    )
    if is_fa_quant:
        return False
    strides = {name: d.block_stride for d in kv_cache_config.kv_cache_tensors for name in d.layers}
    return all(
        hasattr(g.backend, "get_runtime_shapes")
        and (
            not getattr(g.backend, "uses_contiguous_cache_components", False)
            or (
                getattr(g.kv_cache_spec, "page_size_padded", None) is None
                and all(strides.get(name) == g.kv_cache_spec.page_size_bytes for name in g.layer_names)
            )
        )
        for g, _ in runtime_cache_groups(attn_groups, kernel_block_sizes)
    )
