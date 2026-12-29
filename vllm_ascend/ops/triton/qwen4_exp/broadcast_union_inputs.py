# SPDX-License-Identifier: Apache-2.0
"""Multi-head sparse metadata broadcast for Qwen4Exp Union GBSA prefill."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_BROADCAST_UNION_BLOCK = 8192


@triton.jit
def _copy_head_planes(src_ptr, dst_ptr, n_el, t_start, t_end, KV_HEADS: tl.constexpr, BLOCK_SIZE: tl.constexpr) -> None:
    cols = tl.arange(0, BLOCK_SIZE)
    zero64 = tl.full((), 0, tl.int64)
    n64 = n_el.to(tl.int64)
    for t in range(t_start, t_end):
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
    """Partition global tiles [0, tiles0 + tiles1 + tiles2) evenly across cores without inner pointer branching."""
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    t0 = tiles0.to(tl.int64)
    t1 = tiles1.to(tl.int64)
    t2 = tiles2.to(tl.int64)
    t01 = t0 + t1
    total_tiles = t01 + t2
    g_start = (pid * total_tiles) // nprog
    g_end = ((pid + 1) * total_tiles) // nprog
    s0 = tl.minimum(tl.maximum(g_start, 0), t0)
    e0 = tl.minimum(tl.maximum(g_end, 0), t0)
    s1 = tl.minimum(tl.maximum(g_start - t0, 0), t1)
    e1 = tl.minimum(tl.maximum(g_end - t0, 0), t1)
    s2 = tl.minimum(tl.maximum(g_start - t01, 0), t2)
    e2 = tl.minimum(tl.maximum(g_end - t01, 0), t2)
    _copy_head_planes(src0_ptr, dst0_ptr, n0, s0, e0, KV_HEADS, BLOCK_SIZE)
    _copy_head_planes(src1_ptr, dst1_ptr, n1, s1, e1, KV_HEADS, BLOCK_SIZE)
    _copy_head_planes(src2_ptr, dst2_ptr, n2, s2, e2, KV_HEADS, BLOCK_SIZE)


def broadcast_union_inputs(
    union_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replicate ``(union_idx, union_count, exact)`` across ``kv_heads`` in one AIV launch."""
    if len(union_inputs) != 3:
        raise ValueError("broadcast_union_inputs expects a 3-tuple of tensors")
    for t in union_inputs:
        if t.device.type != "npu":
            raise ValueError("broadcast_union_inputs requires NPU tensors")
        if t.ndim < 2 or t.shape[0] != 1:
            raise ValueError("broadcast_union_inputs expects leading singleton head dim [1, ...]")
    if kv_heads <= 1:
        return union_inputs
    srcs = tuple(t if t.is_contiguous() else t.contiguous() for t in union_inputs)
    outs = tuple(torch.empty((kv_heads, *t.shape[1:]), dtype=t.dtype, device=t.device) for t in srcs)
    word_dtype = torch.int32 if all((t.numel() * t.element_size()) % 4 == 0 for t in srcs) else torch.uint8
    src_words = tuple(t.view(word_dtype) for t in srcs)
    out_words = tuple(o.view(word_dtype) for o in outs)
    ns = tuple(w.numel() for w in src_words)
    tiles = tuple(triton.cdiv(n, _BROADCAST_UNION_BLOCK) for n in ns)
    if max(tiles) == 0:
        return outs  # type: ignore[return-value]
    try:
        vcores = get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        vcores = get_vectorcore_num()
    _broadcast_union_inputs_kernel[(min(sum(tiles), vcores),)](
        *src_words, *out_words, *ns, *tiles, KV_HEADS=kv_heads, BLOCK_SIZE=_BROADCAST_UNION_BLOCK, num_warps=1
    )
    return outs  # type: ignore[return-value]


__all__ = ["broadcast_union_inputs"]
