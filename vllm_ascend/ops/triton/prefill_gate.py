# SPDX-License-Identifier: Apache-2.0
"""Tile large BF16 gates over vector cores, including shared-expert row gates."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num


@triton.jit(do_not_specialize=["n"])
def _gate_tiled_kernel(X, G, Out, n, B: tl.constexpr):
    for i in range(tl.program_id(0), tl.cdiv(n, B), tl.num_programs(0)):
        idx = i * B + tl.arange(0, B)
        valid = idx < n
        x = tl.load(X + idx, valid, other=0)
        g = tl.load(G + idx, valid, other=0)
        tl.store(Out + idx, x * tl.sigmoid(g.to(tl.float32)).to(g.dtype), valid)


@triton.jit(do_not_specialize=["n"])
def _shared_gate_tiled_kernel(X, G, Out, n, D: tl.constexpr, B: tl.constexpr):
    for i in range(tl.program_id(0), tl.cdiv(n, B), tl.num_programs(0)):
        t = i * B + tl.arange(0, B)
        idx = t[:, None] * D + tl.arange(0, D)[None, :]
        x = tl.load(X + idx, t[:, None] < n, other=0)
        g = tl.load(G + t, t < n, other=0)
        w = tl.sigmoid(g.to(tl.float32)).to(g.dtype)
        tl.store(Out + idx, x * w[:, None], t[:, None] < n)


def try_gate(x, gate, out=None):
    """Return None outside the validated large contiguous BF16 layouts."""
    if not (
        x.dtype == gate.dtype == torch.bfloat16
        and x.device == gate.device
        and x.is_contiguous()
        and gate.is_contiguous()
        and 1024 * 1024 <= x.numel() < 2**31
    ):
        return None
    grid = (get_vectorcore_num(),)
    if out is None:
        if not (x.ndim == 2 and gate.shape == (x.size(0), 1) and x.size(1) in (1024, 2048, 4096, 8192)):
            return None
        out = torch.empty_like(x)
        _shared_gate_tiled_kernel[grid](x, gate, out, x.size(0), x.size(1), 16384 // x.size(1))
    else:
        if not (
            out.dtype == x.dtype
            and out.device == x.device
            and out.is_contiguous()
            and out.numel() >= x.numel()
            and gate.numel() >= x.numel()
        ):
            return None
        _gate_tiled_kernel[grid](x, gate, out, x.numel(), 8192)
    return out
