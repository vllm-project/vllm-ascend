# SPDX-License-Identifier: Apache-2.0
"""Per-head FP32 transforms for encoding, attention queries and output recovery."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _transform(
    X,
    W,
    BIAS,
    Y,
    MEAN,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    SUBTRACT: tl.constexpr,
    CORRECT: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    head = (row // G) % H
    i = tl.arange(0, D)
    j = tl.program_id(1) * TILE + tl.arange(0, TILE)
    x = tl.load(X + row * D + i).to(tl.float32)
    if SUBTRACT or CORRECT:
        mu = tl.load(BIAS + head * D + i).to(tl.float32)
        if SUBTRACT:
            x = x - mu
        if CORRECT:
            if tl.program_id(1) == 0:
                tl.store(MEAN + row, tl.sum(x * mu, 0))
    base = W + head * D * D
    if TRANSPOSE:
        weights = tl.load(base + j[:, None] * D + i[None, :])
        y = tl.sum(weights * x[None, :], 1)
    else:
        weights = tl.load(base + i[:, None] * D + j[None, :])
        y = tl.sum(weights * x[:, None], 0)
    tl.store(Y + row * D + j, y)


def transform(x, weight, *, subtract=None, correction=None, transpose=False):
    """Map [tokens, heads, (groups,) dim] without expanding weights across tokens."""
    if x.ndim not in (3, 4):
        raise ValueError("Expected THD or THGD input")
    heads, dim = x.shape[1], x.shape[-1]
    groups = x.shape[2] if x.ndim == 4 else 1
    if dim not in (256, 512) or weight.shape != (heads, dim, dim) or not weight.is_contiguous():
        raise ValueError("Invalid NOVA-KV transform")
    result = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    mean = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device) if correction is not None else None
    if x.numel():
        _transform[(x.numel() // dim, dim // 32)](
            x.contiguous(),
            weight,
            subtract if subtract is not None else correction,
            result,
            mean,
            heads,
            groups,
            dim,
            subtract is not None,
            correction is not None,
            transpose,
            32,
            compile_mode="simd",
            num_stages=1,
            enable_fp_fusion=False,
            enable_auto_bind_sub_block=False,
        )
    return result, mean


def project_query(query, books):
    return transform(query, books.key.inverse, correction=books.key.mean, transpose=True)


def restore_output(values, books):
    return transform(values, books.value.transform, transpose=True)[0]
