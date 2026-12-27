# SPDX-License-Identifier: Apache-2.0
"""Multi-head sparse metadata broadcast for Qwen4Exp Union GBSA prefill."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_BROADCAST_UNION_BLOCK = 8192


def _get_vector_cores() -> int:
    try:
        return get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        return get_vectorcore_num()


@triton.jit(do_not_specialize=("n0", "n1", "n2", "tiles0", "tiles1", "tiles2"))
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
    tiles1,
    tiles2,
    KV_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    """Contiguous per-core 3-tensor head replication without inner pointer branching."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_SIZE)
    zero64 = tl.full((), 0, tl.int64)
    n0_64 = n0.to(tl.int64)
    n1_64 = n1.to(tl.int64)
    n2_64 = n2.to(tl.int64)

    per0 = tl.cdiv(tiles0, nprog)
    s0 = pid * per0
    e0 = tl.minimum(s0 + per0, tiles0)
    for t0 in range(s0, e0):
        offs0 = (t0 + zero64) * BLOCK_SIZE + cols
        mask0 = offs0 < n0_64
        vals0 = tl.load(src0_ptr + offs0, mask=mask0, other=0)
        for h in tl.static_range(KV_HEADS):
            tl.store(dst0_ptr + h * n0_64 + offs0, vals0, mask=mask0)

    per1 = tl.cdiv(tiles1, nprog)
    s1 = pid * per1
    e1 = tl.minimum(s1 + per1, tiles1)
    for t1 in range(s1, e1):
        offs1 = (t1 + zero64) * BLOCK_SIZE + cols
        mask1 = offs1 < n1_64
        vals1 = tl.load(src1_ptr + offs1, mask=mask1, other=0)
        for h in tl.static_range(KV_HEADS):
            tl.store(dst1_ptr + h * n1_64 + offs1, vals1, mask=mask1)

    per2 = tl.cdiv(tiles2, nprog)
    s2 = pid * per2
    e2 = tl.minimum(s2 + per2, tiles2)
    for t2 in range(s2, e2):
        offs2 = (t2 + zero64) * BLOCK_SIZE + cols
        mask2 = offs2 < n2_64
        vals2 = tl.load(src2_ptr + offs2, mask=mask2, other=0)
        for h in tl.static_range(KV_HEADS):
            tl.store(dst2_ptr + h * n2_64 + offs2, vals2, mask=mask2)


def broadcast_union_inputs(
    union_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replicate ``(union_idx, union_count, exact)`` across ``kv_heads`` in one AIV launch."""
    if kv_heads <= 1:
        return union_inputs
    if (
        not HAS_TRITON
        or len(union_inputs) != 3
        or any(
            t.device.type != "npu" or t.dtype != torch.int32 or t.ndim < 2 or t.shape[0] != 1 or not t.is_contiguous()
            for t in union_inputs
        )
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
    if max(tiles0, tiles1, tiles2) == 0:
        return out0, out1, out2
    cores = min(tiles0 + tiles1 + tiles2, _get_vector_cores())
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
        tiles1,
        tiles2,
        KV_HEADS=kv_heads,
        BLOCK_SIZE=_BROADCAST_UNION_BLOCK,
        num_warps=1,
    )
    return out0, out1, out2


__all__ = ["broadcast_union_inputs"]
