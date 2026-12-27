# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Create zero-copy tensor views from physical cache slots, independent of model policy."""

import math
from collections.abc import Sequence

import torch
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.kv_cache_layout import KVCacheLayout


class KVCacheComponentPlanes(tuple[torch.Tensor, ...]):
    """Each entry spans all blocks of one component in physical storage order.

    A plain tuple can also describe components interleaved within every page.
    Only the code that constructs whole-layer planes can declare this layout.
    """

    __slots__ = ()


def create_contiguous_cache_component_views(
    raw_tensor: torch.Tensor,
    cache_shapes: Sequence[tuple[int, ...]],
    cache_dtypes: Sequence[torch.dtype],
    expected_size: int | None = None,
) -> KVCacheComponentPlanes:
    """A component-major layer is a single slot containing complete component planes."""
    shapes = [(1, *shape) for shape in cache_shapes]
    size = sum(
        math.prod(shape) * get_dtype_size(dtype) for shape, dtype in zip(cache_shapes, cache_dtypes, strict=True)
    )
    if expected_size is not None and (
        size != expected_size or raw_tensor.nbytes != expected_size or not raw_tensor.is_contiguous()
    ):
        raise ValueError("Contiguous cache components require dense unpadded layer blocks.")
    return KVCacheComponentPlanes(
        view[0] for view in create_cache_component_views(raw_tensor, shapes, cache_dtypes, size)
    )


def create_cache_component_views(
    raw_tensor: torch.Tensor,
    cache_shapes: Sequence[tuple[int, ...]],
    cache_dtypes: Sequence[torch.dtype],
    block_stride: int | None = None,
    *,
    dense_kv_blocks_per_page: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Create dense page-internal components with a fixed physical page stride.

    Components can have different ranks and dtypes. Keep the layer slice's
    storage offset and the physical byte pitch, including any padding.
    """
    slots = raw_tensor.view(torch.int8)
    blocks = cache_shapes[0][0]
    if block_stride is None:
        if slots.ndim == 2:
            # Split dense manager pages without collapsing the gap between shared pages.
            ratio, rem = divmod(blocks, slots.shape[0])
            if rem or not ratio or (ratio > 1 and (slots.stride(0) != slots.shape[1] or slots.shape[1] % ratio)):
                raise ValueError("Splitting manager pages requires adjacent physical kernel slots.")
            slots = slots.view(blocks, 1, 1, -1)
        if slots.ndim != 4:
            raise ValueError("A flat cache allocation requires a physical block stride.")
        block_stride = slots.stride(0)
    if dense_kv_blocks_per_page is not None:
        # Dense K/V stores a complete pair in each kernel slot, including padding.
        key, value = cache_shapes
        if len(key) != 4 or len(value) != 4 or key[:3] != value[:3]:
            raise ValueError("Combined cache components must have matching block/token/head dimensions.")
        if dense_kv_blocks_per_page < 1:
            raise ValueError("Combined cache requires a positive kernel-block ratio.")
        block_stride, remainder = divmod(block_stride, dense_kv_blocks_per_page)
        if remainder or block_stride <= 0 or any(block_stride % get_dtype_size(dt) for dt in cache_dtypes):
            raise ValueError("Combined pages must split into dtype-aligned kernel slots.")
        if key[0] * block_stride > raw_tensor.nbytes:
            raise ValueError("Kernel slots exceed the layer's raw cache slice.")
    if any(shape[0] != blocks for shape in cache_shapes):
        raise ValueError("Cache components must have the same block count.")
    widths = [math.prod(shape[1:]) * dtype.itemsize for shape, dtype in zip(cache_shapes, cache_dtypes, strict=True)]
    size = sum(widths)
    if size > block_stride:
        raise ValueError("Cache components do not fit in a physical slot.")
    if slots.ndim == 4:
        if blocks != slots.shape[0] or size > slots.numel() // blocks:
            raise ValueError("Cache components exceed the Core page.")
        if (
            len(widths) == 1
            and raw_tensor.ndim == 4
            and raw_tensor.shape[1] == 1
            and raw_tensor.dtype == cache_dtypes[0]
            and size * blocks == raw_tensor.nbytes
        ):
            return (raw_tensor.view(cache_shapes[0]),)
    elif (blocks - 1) * block_stride + size > raw_tensor.nbytes:
        raise ValueError("Cache view exceeds the backing allocation")
    # Core pages already carry the layer offset and physical block stride.
    if slots.ndim != 4 or slots.shape[1] != 1 or slots.shape[2] != 1 or slots.stride(0) != block_stride:
        slots = slots.as_strided((blocks, 1, 1, size), (block_stride, size, size, 1))
    if hasattr(kvi, "MultiComponentSpec"):
        spec = kvi.MultiComponentSpec(
            block_size=1,
            component_specs=tuple(
                (str(i), kvi.ComponentSpec(block_size=1, state_content_bytes=width)) for i, width in enumerate(widths)
            ),
        )
        parts = spec.split(slots).values()
    else:  # v0.35 has no MultiComponentSpec.
        parts = slots[..., :size].split(widths, dim=-1)
    views = []
    for part, shape, dtype in zip(parts, cache_shapes, cache_dtypes, strict=True):
        if part.storage_offset() % dtype.itemsize or part.stride(0) % dtype.itemsize:
            raise ValueError(f"Cache component placement is not aligned to {dtype}.")
        views.append(part[:, 0, 0].view(dtype).view(shape))
    return tuple(views)


def create_dense_kv_views(
    spec: kvi.AttentionSpec,
    pages: torch.Tensor,
    block_size: int,
    layout: KVCacheLayout,
    *,
    contiguous: bool,
) -> tuple[torch.Tensor, ...]:
    """Unpacked Core attention specs and PA's layer-wide K/V planes."""
    if block_size <= 0 or spec.block_size % block_size:
        raise ValueError("Attention kernel block size must divide the manager block size.")
    if (
        spec.tokens_per_state != 1
        or spec.num_head_slots is not None
        or spec.state_content_bytes is not None
        or spec.kv_quant_mode not in (kvi.KVQuantMode.NONE, kvi.KVQuantMode.FP8_PER_TENSOR, kvi.KVQuantMode.CUSTOM)
    ):
        raise ValueError("Dense attention runtime views require one unpacked K/V row per token.")
    blocks = pages.shape[0] * (spec.block_size // block_size)
    if layout in (KVCacheLayout.LBHNC, KVCacheLayout.BLHNC):
        prefix = (blocks, spec.num_kv_heads, block_size)
    elif layout in (KVCacheLayout.LBNHC, KVCacheLayout.BLNHC):
        prefix = (blocks, block_size, spec.num_kv_heads)
    else:
        raise ValueError(f"Unsupported KV cache layout {layout.name}.")
    shapes = ((*prefix, spec.head_size), (*prefix, spec.head_size_v))
    dtypes = (spec.dtype, spec.dtype)
    if contiguous:
        return create_contiguous_cache_component_views(pages, shapes, dtypes, pages.nbytes)
    return create_cache_component_views(pages, shapes, dtypes)
