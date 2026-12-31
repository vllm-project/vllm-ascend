# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Copy selected cache pages directly, without materializing the whole cache.

Only privately writable, nonoverlapping pages are supported. Indices must be
in range; scatter destinations must be distinct. Source indices may repeat.
Gather and scatter are separate launches so page permutations use a complete
snapshot before the caller starts writing. Unsupported metadata is declined
before any cache write; the caller owns its existing fallback.
"""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_tasks"])
def _copy_pages_kernel(
    cache_ptr,
    indices_ptr,
    scratch_ptr,
    num_tasks,
    cache_pages,
    index_stride,
    page_stride,
    stride0,
    stride1,
    stride2,
    DIM1: tl.constexpr,
    DIM2: tl.constexpr,
    PAGE_ELEMENTS: tl.constexpr,
    TILES_PER_PAGE: tl.constexpr,
    DENSE_INNER: tl.constexpr,
    ELEMENT_BYTES: tl.constexpr,
    GATHER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One physical-core-scale program loops over compact logical page tiles."""
    if ELEMENT_BYTES == 4:
        bits: tl.constexpr = tl.uint32
    else:
        bits: tl.constexpr = tl.uint16
    cache_bits = cache_ptr.to(tl.pointer_type(bits))
    scratch_bits = scratch_ptr.to(tl.pointer_type(bits))
    lanes = tl.arange(0, BLOCK)
    task = tl.program_id(0)
    while task < num_tasks:
        selected = task // TILES_PER_PAGE
        tile = task % TILES_PER_PAGE
        offsets = tile * BLOCK + lanes
        page = tl.load(indices_ptr + selected * index_stride).to(tl.int64)
        valid = (page >= 0) & (page < cache_pages) & (offsets < PAGE_ELEMENTS)
        if DENSE_INNER:
            within_page = offsets.to(tl.int64)
        else:
            axis0 = offsets // (DIM1 * DIM2)
            axis1 = offsets // DIM2 % DIM1
            axis2 = offsets % DIM2
            within_page = axis0.to(tl.int64) * stride0 + axis1.to(tl.int64) * stride1 + axis2.to(tl.int64) * stride2
        cache_address = cache_bits + page * page_stride + within_page
        scratch_address = scratch_bits + selected.to(tl.int64) * PAGE_ELEMENTS + offsets
        if GATHER:
            value = tl.load(cache_address, valid, other=0)
            tl.store(scratch_address, value, offsets < PAGE_ELEMENTS)
        else:
            value = tl.load(scratch_address, valid, other=0)
            tl.store(cache_address, value, valid)
        task += tl.num_programs(0)


def can_copy_strided_pages(cache: torch.Tensor, indices: torch.Tensor) -> bool:
    """Metadata eligibility only; ownership and in-range indices are caller contracts."""
    if cache.ndim not in (3, 4) or indices.ndim != 1:
        return False
    if cache.dtype not in (torch.bfloat16, torch.float32) or indices.dtype not in (torch.int32, torch.int64):
        return False
    if cache.device.type not in ("npu", "privateuseone") or indices.device != cache.device:
        return False
    if any(size <= 0 for size in cache.shape) or indices.stride(0) <= 0:
        return False
    # Ordered positive strides permit holes but not overlapping axes/pages.
    # Transposed or overlapping layouts keep the caller's existing path.
    span = 1
    for size, stride in reversed(list(zip(cache.shape[1:], cache.stride()[1:]))):
        if stride <= 0 or (size > 1 and stride < span):
            return False
        span += (size - 1) * stride
    if cache.stride(0) < span or cache.untyped_storage().data_ptr() == indices.untyped_storage().data_ptr():
        return False
    # Match the canonical Triton property API used by rms_norm.py. Some
    # torch_npu property objects do not expose vector_core_num at all.
    props = triton.runtime.driver.active.utils.get_device_properties(cache.device)
    return int(props.get("num_vectorcore", 0)) > 0


def _launch_copy(cache, indices, scratch, *, gather):
    if not can_copy_strided_pages(cache, indices):
        raise ValueError("Unsupported page-copy metadata; caller must use its reference path")
    expected_shape = (indices.numel(), *cache.shape[1:])
    if scratch.shape != expected_shape or scratch.dtype != cache.dtype or scratch.device != cache.device:
        raise ValueError("Scratch must have the exact selected-page shape, dtype, and device")
    # Empty tensors may share the null storage pointer without overlapping
    # any elements. Metadata is still checked, but there is no copy or write.
    if not indices.numel():
        return
    if not scratch.is_contiguous() or scratch.untyped_storage().data_ptr() in (
        cache.untyped_storage().data_ptr(),
        indices.untyped_storage().data_ptr(),
    ):
        raise ValueError("Scratch must be contiguous and must not alias cache or index storage")
    # Query the actual selected device, never assume an A2/A3/A5 core count.
    props = triton.runtime.driver.active.utils.get_device_properties(cache.device)
    vector_cores = int(props.get("num_vectorcore", 0))
    if vector_cores <= 0:
        raise ValueError("Selected device does not report its vector core count")
    inner = tuple(cache.shape[1:])
    strides = tuple(cache.stride()[1:])
    if len(inner) == 2:
        inner = (1, *inner)
        strides = (0, *strides)
    elements = inner[0] * inner[1] * inner[2]
    expected_stride = 1
    dense = True
    for size, stride in reversed(list(zip(cache.shape[1:], cache.stride()[1:]))):
        dense = dense and (size == 1 or stride == expected_stride)
        expected_stride *= size
    block = 4096
    tiles = triton.cdiv(elements, block)
    tasks = indices.numel() * tiles
    _copy_pages_kernel[(min(vector_cores, tasks),)](
        cache,
        indices,
        scratch,
        tasks,
        cache.shape[0],
        indices.stride(0),
        cache.stride(0),
        *strides,
        inner[1],
        inner[2],
        elements,
        tiles,
        dense,
        cache.element_size(),
        gather,
        block,
    )


def gather_strided_pages(cache: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather all selected logical pages into fresh compact storage.

    Repeated source pages are allowed. No cache data is written. Bits are
    transferred as integers, preserving nonfinite payloads and signed zero.
    """
    if not can_copy_strided_pages(cache, indices):
        raise ValueError("Unsupported page gather; caller must use its reference path")
    scratch = torch.empty((indices.numel(), *cache.shape[1:]), dtype=cache.dtype, device=cache.device)
    _launch_copy(cache, indices, scratch, gather=True)
    return scratch


def scatter_strided_pages(cache: torch.Tensor, indices: torch.Tensor, scratch: torch.Tensor) -> None:
    """Scatter a completed compact snapshot to distinct private cache pages.

    Complete all related gathers first. Stream launch ordering then protects
    source/destination permutations without a host synchronize or extra event.
    """
    _launch_copy(cache, indices, scratch, gather=False)
