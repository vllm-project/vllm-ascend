# SPDX-License-Identifier: Apache-2.0
"""Multi-head sparse metadata broadcast for Qwen4Exp Union GBSA prefill."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_BROADCAST_UNION_BLOCK = 8192


@triton.jit
def _copy_head_planes(src_ptr, dst_ptr, n_el, tiles, pid, nprog, KV_HEADS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    cols = tl.arange(0, BLOCK_SIZE)
    zero64 = tl.full((), 0, tl.int64)
    n64 = n_el.to(tl.int64)
    per = tl.cdiv(tiles, nprog)
    for t in range(pid * per, tl.minimum((pid + 1) * per, tiles)):
        offs = (t + zero64) * BLOCK_SIZE + cols
        mask = offs < n64
        vals = tl.load(src_ptr + offs, mask=mask, other=0)
        for h in tl.static_range(KV_HEADS):
            tl.store(dst_ptr + h * n64 + offs, vals, mask=mask)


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
    _copy_head_planes(src0_ptr, dst0_ptr, n0, tiles0, pid, nprog, KV_HEADS, BLOCK_SIZE)
    _copy_head_planes(src1_ptr, dst1_ptr, n1, tiles1, pid, nprog, KV_HEADS, BLOCK_SIZE)
    _copy_head_planes(src2_ptr, dst2_ptr, n2, tiles2, pid, nprog, KV_HEADS, BLOCK_SIZE)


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
        return tuple(t.expand(kv_heads, *t.shape[1:]).contiguous() for t in union_inputs)  # type: ignore[return-value]
    u_idx, u_cnt, exact = union_inputs
    outs = tuple(torch.empty((kv_heads, *t.shape[1:]), dtype=torch.int32, device=t.device) for t in union_inputs)
    ns = (u_idx.numel(), u_cnt.numel(), exact.numel())
    tiles = tuple(triton.cdiv(n, _BROADCAST_UNION_BLOCK) for n in ns)
    if max(tiles) == 0:
        return outs  # type: ignore[return-value]
    try:
        vcores = get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        vcores = get_vectorcore_num()
    _broadcast_union_inputs_kernel[(min(sum(tiles), vcores),)](
        *union_inputs, *outs, *ns, *tiles, KV_HEADS=kv_heads, BLOCK_SIZE=_BROADCAST_UNION_BLOCK, num_warps=1
    )
    return outs  # type: ignore[return-value]


__all__ = ["broadcast_union_inputs"]
