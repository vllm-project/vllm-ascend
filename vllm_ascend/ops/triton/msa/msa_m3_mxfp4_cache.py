# SPDX-License-Identifier: Apache-2.0
"""Insert packed MXFP4 index keys and E8M0 scales into managed paged caches."""

import torch
import torch_npu
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@triton.jit(do_not_specialize=["num_tokens"])
def _scatter_mxfp4_cache_kernel(
    packed,
    scales,
    slots,
    key_cache,
    scale_cache,
    num_tokens,
    PACKED_STRIDE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    PACKED_WIDTH: tl.constexpr,
    SCALE_WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    programs = tl.num_programs(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_WIDTH)
    for token in range(program, num_tokens, programs):
        slot = tl.load(slots + token).to(tl.int64)
        if slot >= 0:
            key = tl.load(packed + token * PACKED_STRIDE + offsets, offsets < PACKED_WIDTH, other=0)
            tl.store(key_cache + slot * PACKED_WIDTH + offsets, key, offsets < PACKED_WIDTH)
            scale = tl.load(scales + token * SCALE_STRIDE + offsets, offsets < SCALE_WIDTH, other=0)
            tl.store(scale_cache + slot * SCALE_WIDTH + offsets, scale, offsets < SCALE_WIDTH)


def scatter_mxfp4_cache(
    packed: torch.Tensor,
    scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_cache: torch.Tensor,
    scale_cache: torch.Tensor,
) -> None:
    """Update current token slots; graph-padding slots (-1) never write cache."""
    tokens = slot_mapping.numel()
    if tokens == 0:
        return
    if slot_mapping.ndim != 1 or not slot_mapping.is_contiguous():
        raise ValueError("MiniMax M3 MXFP4 cache insertion requires a contiguous 1-D slot mapping")
    if not (
        packed.is_contiguous() and scales.is_contiguous() and key_cache.is_contiguous() and scale_cache.is_contiguous()
    ):
        raise ValueError("MiniMax M3 MXFP4 cache insertion requires contiguous packed data and scales")
    packed = packed.view(torch.uint8).reshape(tokens, -1)
    scales = scales.view(torch.uint8).reshape(tokens, -1)
    key_bytes = key_cache.view(torch.uint8)
    scale_bytes = scale_cache.view(torch.uint8)
    if key_bytes.ndim != 3 or key_bytes.shape[1] != 128 or key_bytes.shape[-1] not in (32, 64):
        raise ValueError("Managed MXFP4 key cache must have shape [pages, 128, D/2] for D=64 or 128")
    scale_width = key_bytes.shape[-1] // 16
    if scale_bytes.shape != (*key_bytes.shape[:2], scale_width // 2, 2):
        raise ValueError("Managed MXFP4 scale cache must match key-cache pages and have D/32 bytes per slot")
    if packed.shape[1] != key_bytes.shape[-1]:
        raise ValueError("Packed index-key width differs from the managed cache")
    if scales.shape[1] != key_bytes.shape[-1] // 16:
        raise ValueError("MXFP4 index keys require one E8M0 scale per 32 logical elements")
    # Past the A5 crossover, two native scatters beat the per-token Triton loop.
    if tokens >= 1280:
        slots = slot_mapping.view(-1, 1)
        torch_npu.npu_scatter_nd_update_(key_bytes.view(-1, packed.shape[1]), slots, packed)
        torch_npu.npu_scatter_nd_update_(scale_bytes.view(-1, scale_width), slots, scales)
        return
    init_device_properties_triton()
    num_programs = min(tokens, get_vectorcore_num())
    _scatter_mxfp4_cache_kernel[(num_programs,)](
        packed,
        scales,
        slot_mapping,
        key_bytes,
        scale_bytes,
        tokens,
        PACKED_STRIDE=packed.stride(0),
        SCALE_STRIDE=scales.stride(0),
        PACKED_WIDTH=packed.shape[1],
        SCALE_WIDTH=scales.shape[1],
        BLOCK_WIDTH=triton.next_power_of_2(packed.shape[1]),
    )
