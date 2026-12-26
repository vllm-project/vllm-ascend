# SPDX-License-Identifier: Apache-2.0
"""Inference-only RMSNorm + SiLU for a strided Z view into flat QKVZ."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num


@triton.jit(do_not_specialize=["n"])
def _gdn_gate(X, Z, W, Y, n, eps: tl.constexpr, H: tl.constexpr, B: tl.constexpr):
    d = tl.arange(0, 128)
    w = tl.load(W + d).to(tl.float32)
    for i in range(tl.program_id(0), tl.cdiv(n, B), tl.num_programs(0)):
        t = i * B + tl.arange(0, B)
        col = tl.arange(0, H * 128)
        off = t[:, None] * (H * 128) + col[None, :]
        zo = t[:, None] * (H * 320) + col[None, :]
        valid = t[:, None] < n
        x = tl.load(X + off, valid, other=0).reshape(B * H, 128).to(tl.float32)
        z = tl.load(Z + zo, valid, other=0).reshape(B * H, 128).to(tl.float32)
        r = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 128 + eps)
        y = (x * r[:, None]) * w[None, :]
        tl.store(Y + off, (y * (z * tl.sigmoid(z))).reshape(B, H * 128), valid)


def packed_norm(x, z, norm, out):
    if x.ndim != 3 or z.ndim != 3 or torch.is_grad_enabled() and x.requires_grad:
        return None
    n, h, d = x.shape
    if not (
        h == 32
        and d == 128
        and 128 <= n < 2**31 // (h * 320)
        and x.is_contiguous()
        and z.shape == x.shape
        and z.stride() == (h * 320, 128, 1)
        and x.dtype == z.dtype == norm.weight.dtype == torch.bfloat16
        and x.device == z.device == norm.weight.device
        and norm.weight.is_contiguous()
        and norm.weight.shape == (128,)
        and norm.bias is None
        and norm.norm_before_gate
        and getattr(norm, "group_size", None) in (None, 128)
        and getattr(norm, "activation", None) in ("swish", "silu")
    ):
        return None
    if out.shape != x.shape or out.device != x.device or out.dtype != x.dtype or not out.is_contiguous():
        return None
    _gdn_gate[(get_vectorcore_num(),)](x, z, norm.weight, out, n, norm.eps, h, 2)
    return out
