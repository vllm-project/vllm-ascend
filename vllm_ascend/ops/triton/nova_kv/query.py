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


@triton.jit
def _transform_batch(
    X,
    W,
    BIAS,
    Y,
    MEAN,
    ROWS,
    HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    D: tl.constexpr,
    SUBTRACT: tl.constexpr,
    CORRECT: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    h = tl.program_id(1)
    head = h // GROUPS
    row = m * (HEADS * GROUPS) + h
    j = tl.program_id(2) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, D, BK):
        k = k0 + tl.arange(0, BK)
        a = tl.load(X + row[:, None] * D + k[None, :], mask=m[:, None] < ROWS, other=0.0).to(tl.float32)
        if SUBTRACT:
            a = a - tl.load(BIAS + head * D + k)[None, :]
        if TRANSPOSE:
            w = tl.load(W + head * D * D + j[None, :] * D + k[:, None])
        else:
            w = tl.load(W + head * D * D + k[:, None] * D + j[None, :])
        acc = tl.dot(a, w, acc, allow_tf32=False)
    tl.store(Y + row[:, None] * D + j[None, :], acc, mask=m[:, None] < ROWS)
    if CORRECT:
        if tl.program_id(2) == 0:
            lane = tl.arange(0, D)
            q = tl.load(X + row[:, None] * D + lane[None, :], mask=m[:, None] < ROWS, other=0.0).to(tl.float32)
            mu = tl.load(BIAS + head * D + lane)
            tl.store(MEAN + row, tl.sum(q * mu[None, :], 1), mask=m < ROWS)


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
    if x.shape[0] >= 128 and dim == 256 and weight.dtype == torch.float32:
        _transform_batch[(triton.cdiv(x.shape[0], 64), heads * groups, dim // 128)](
            x.contiguous(),
            weight,
            subtract if subtract is not None else correction,
            result,
            mean,
            x.shape[0],
            heads,
            groups,
            dim,
            subtract is not None,
            correction is not None,
            transpose,
            64,
            128,
            128,
        )
    elif x.numel():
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
