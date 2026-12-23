# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed pure-verify path for native CausalConv1d and strided RecoverSSM."""
import torch
from vllm.triton_utils import triton, tl


@triton.jit
def _gdn_prepare_conv_kernel(X, QKV, INDICES, DENSE, count,
                             STRIDE: tl.constexpr, WIDTH: tl.constexpr,
                             INDEX_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    # BA and Z stay in the projection buffers. Only native Conv needs dense QKV.
    pid = tl.program_id(0)
    row = pid // (WIDTH // BLOCK)
    col = (pid % (WIDTH // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + row * STRIDE + col)
    tl.store(QKV + row * WIDTH + col, values)
    if pid == 0:
        ids = tl.arange(0, 512)
        idx = tl.load(INDICES + ids * INDEX_STRIDE, mask=ids < count, other=0)
        tl.store(DENSE + ids, idx, mask=ids < count)


def prepare_conv(x, width, indices):
    """Gather the native convolution input and first state column in one launch."""
    assert width in (4096, 8192) and x.stride(1) == 1
    flat = indices if indices.ndim == 1 else indices[:, 0]
    if flat.is_contiguous() or flat.numel() > 512:
        dense = flat.contiguous()
        count = 0
    else:
        dense = torch.empty(flat.shape, device=flat.device, dtype=flat.dtype)
        count = flat.numel()
    qkv = x.new_empty((x.size(0), width))
    block = 4096
    _gdn_prepare_conv_kernel[(x.size(0) * (width // block),)](
        x, qkv, flat, dense, count, x.stride(0), width, flat.stride(0), block
    )
    return qkv, dense


@triton.jit
def _gdn_strided_norm_kernel(X, Z, W, Y, END, eps,
                             HEADS: tl.constexpr, STRIDE: tl.constexpr,
                             SILU: tl.constexpr):
    live = tl.load(END)
    token = tl.program_id(0)
    rows = tl.arange(0, HEADS)[:, None]
    cols = tl.arange(0, 128)
    idx = rows * 128 + cols[None, :]
    offset = token * (HEADS * 128) + idx
    x = tl.load(X + offset, mask=token < live, other=0.).to(tl.float32)
    z = tl.load(Z + token * STRIDE + idx).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 128 + eps)
    gate = tl.sigmoid(z)
    if SILU:
        gate = z * gate
    result = x * inv[:, None] * w[None, :] * gate
    tl.store(Y + offset, tl.where(token < live, result, 0.))


def norm_out(x, z, norm, out, end):
    """Read Z with its projection stride and clear padded graph rows."""
    _gdn_strided_norm_kernel[(x.size(0),)](
        x, z, norm.weight, out, end, norm.eps, x.size(1), z.stride(0),
        norm.activation in ("silu", "swish")
    )
