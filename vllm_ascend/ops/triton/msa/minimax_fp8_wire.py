# SPDX-License-Identifier: Apache-2.0
"""Convert just the scheduled FP8 rows to the existing D80 C4 wire layout."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.msa.msa_m3_compact_a8c4_cache import _fp4_codes


@triton.jit
def _pack_fp8_wire_kernel(
    K,
    V,
    Codes,
    Scales,
    Plan,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    TILE: tl.constexpr,
):
    program = tl.program_id(0)
    page = program // (2 * (128 // TILE))
    plane = program % 2
    row = ((program // 2) % (128 // TILE)) * TILE + tl.arange(0, TILE)
    src = tl.load(Plan + page * 4).to(tl.int64)
    dst = tl.load(Plan + page * 4 + 1).to(tl.int64)
    lo = tl.load(Plan + page * 4 + 2)
    hi = tl.load(Plan + page * 4 + 3)
    keep = (row >= lo) & (row < hi)
    pos = row[:, None] * 128 + tl.arange(0, 128)[None, :]
    if plane == 0:
        x = tl.load(K + src * K_STRIDE + pos, keep[:, None], other=0.0).to(tl.float32)
    else:
        x = tl.load(V + src * V_STRIDE + pos, keep[:, None], other=0.0).to(tl.float32)
    codes, scales = _fp4_codes(x.reshape(TILE * 8, 16))
    low, high = tl.split(codes.reshape(TILE * 64, 2))
    payload = (low | (high << 4)).to(tl.uint8)
    # Each destination slot contains its K page followed by its V page.
    target = dst * 2 + plane
    tl.store(
        Codes + target * 10240 + row[:, None] * 64 + tl.arange(0, 64)[None, :], payload.reshape(TILE, 64), keep[:, None]
    )
    tl.store(
        Scales + target * 5120 + 4096 + row[:, None] * 8 + tl.arange(0, 8)[None, :],
        scales.reshape(TILE, 8),
        keep[:, None],
    )


def pack_wire(k, v, dst, plan):
    """Pack native E4M3 KV rows to D80 pages in-place, leaving other rows untouched."""
    if (
        k.dtype != torch.float8_e4m3fn
        or v.dtype != k.dtype
        or k.shape != v.shape
        or tuple(k.shape[1:]) != (128, 1, 128)
    ):
        raise ValueError("MiniMax wire packing requires native E4M3 D128 KV")
    if not k[0].is_contiguous() or not v[0].is_contiguous():
        raise ValueError("Expected dense KV rows")
    if dst.dtype != torch.uint8 or dst.shape[1:] != (2, 128, 1, 80) or not dst.is_contiguous():
        raise ValueError("Expected a contiguous uint8 C4 wire buffer with shape [slots, 2, 128, 1, 80]")
    if not plan.shape[0]:
        return
    _pack_fp8_wire_kernel[(4 * plan.shape[0],)](
        k,
        v,
        dst,
        dst.view(torch.bfloat16),
        plan,
        k.stride(0),
        v.stride(0),
        64,
        enable_fp_fusion=False,
    )
