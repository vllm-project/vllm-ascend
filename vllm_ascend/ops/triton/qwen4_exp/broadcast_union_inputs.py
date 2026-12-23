# SPDX-License-Identifier: Apache-2.0
"""Multi-head sparse metadata broadcast for Qwen4Exp Union GBSA prefill."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_BROADCAST_UNION_BLOCK = 8192


def _vector_core_count() -> int:
    try:
        return get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        return get_vectorcore_num()


@triton.jit(do_not_specialize=("n0", "n1", "n2", "tiles0", "tiles01", "total_tiles"))
def _broadcast_union_inputs_kernel(
    src0_ptr,
    src1_ptr,
    src2_ptr,
    dst0_ptr,
    dst1_ptr,
    dst2_ptr,
    n0,
    n1,
    n2,
    tiles0,
    tiles01,
    total_tiles,
    KV_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    cols = tl.arange(0, BLOCK_SIZE)
    n0_64 = n0.to(tl.int64)
    n1_64 = n1.to(tl.int64)
    n2_64 = n2.to(tl.int64)
    for tile_id in range(tl.program_id(0), total_tiles, tl.num_programs(0)):
        if tile_id < tiles0:
            offs = tile_id.to(tl.int64) * BLOCK_SIZE + cols
            mask = offs < n0_64
            vals = tl.load(src0_ptr + offs, mask=mask, other=0)
            for h in tl.static_range(KV_HEADS):
                tl.store(dst0_ptr + h * n0_64 + offs, vals, mask=mask)
        elif tile_id < tiles01:
            offs = (tile_id - tiles0).to(tl.int64) * BLOCK_SIZE + cols
            mask = offs < n1_64
            vals = tl.load(src1_ptr + offs, mask=mask, other=0)
            for h in tl.static_range(KV_HEADS):
                tl.store(dst1_ptr + h * n1_64 + offs, vals, mask=mask)
        else:
            offs = (tile_id - tiles01).to(tl.int64) * BLOCK_SIZE + cols
            mask = offs < n2_64
            vals = tl.load(src2_ptr + offs, mask=mask, other=0)
            for h in tl.static_range(KV_HEADS):
                tl.store(dst2_ptr + h * n2_64 + offs, vals, mask=mask)


def broadcast_union_inputs(
    union_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replicate `(union_idx, union_count, exact)` across `kv_heads` in one AIV launch."""
    if kv_heads <= 1:
        return union_inputs
    if len(union_inputs) != 3 or any(
        t.device.type != "npu"
        or t.dtype != torch.int32
        or t.ndim < 2
        or t.shape[0] != 1
        or not t.is_contiguous()
        for t in union_inputs
    ):
        return tuple(t.expand(kv_heads, *t.shape[1:]).contiguous() for t in union_inputs)
    u_idx, u_cnt, exact = union_inputs
    out0 = torch.empty((kv_heads, *u_idx.shape[1:]), dtype=torch.int32, device=u_idx.device)
    out1 = torch.empty((kv_heads, *u_cnt.shape[1:]), dtype=torch.int32, device=u_cnt.device)
    out2 = torch.empty((kv_heads, *exact.shape[1:]), dtype=torch.int32, device=exact.device)
    n0, n1, n2 = u_idx.numel(), u_cnt.numel(), exact.numel()
    tiles0 = triton.cdiv(n0, _BROADCAST_UNION_BLOCK)
    tiles1 = triton.cdiv(n1, _BROADCAST_UNION_BLOCK)
    tiles2 = triton.cdiv(n2, _BROADCAST_UNION_BLOCK)
    total_tiles = tiles0 + tiles1 + tiles2
    if total_tiles == 0:
        return out0, out1, out2
    cores = min(total_tiles, _vector_core_count())
    _broadcast_union_inputs_kernel[(cores,)](
        u_idx,
        u_cnt,
        exact,
        out0,
        out1,
        out2,
        n0,
        n1,
        n2,
        tiles0,
        tiles0 + tiles1,
        total_tiles,
        KV_HEADS=kv_heads,
        BLOCK_SIZE=_BROADCAST_UNION_BLOCK,
        num_warps=4,
    )
    return out0, out1, out2


__all__ = ["broadcast_union_inputs"]
