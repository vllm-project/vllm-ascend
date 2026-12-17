# SPDX-License-Identifier: Apache-2.0
"""NOVA-KV vector encoding for prefill, decode and speculative verification."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.nova_kv.query import transform
from vllm_ascend.quantization.methods.kv_cache.nova_kv import SCALE_FLOOR


@triton.jit
def _normalize(X, RMS, D: tl.constexpr, FLOOR: tl.constexpr):
    row = tl.program_id(0)
    lane = row * D + tl.arange(0, D)
    x = tl.load(X + lane)
    rms = tl.maximum(tl.sqrt(tl.sum(x * x, 0) / D), FLOOR)
    tl.store(RMS + row, rms)
    tl.store(X + lane, x / rms)


@triton.jit
def _nearest_center(X, BOOK, CODES, H: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    g = tl.program_id(1) * TILE + tl.arange(0, TILE)
    c = tl.arange(0, 256)
    d = tl.arange(0, 4)
    x = tl.load(X + (row * N + g[:, None]) * 4 + d[None, :])
    offset = ((row % H * N + g[:, None, None]) * 256 + c[None, :, None]) * 4 + d[None, None, :]
    centers = tl.load(BOOK + offset).to(tl.float32)
    norm = tl.sum(centers * centers, 2)
    dot = tl.sum(centers * x[:, None, :], 2)
    dist = tl.sum(x * x, 1)[:, None] + norm - 2.0 * dot
    tl.store(CODES + row * N + g, tl.argmin(dist, 1, tie_break_left=True))


@triton.jit
def _nearest_batch(X, BOOK, OUT, ROWS, HG: tl.constexpr, BM: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    g = tl.program_id(1)
    j = tl.arange(0, 256)
    pos = (r * HG + g) * 4
    a = tl.load(X + pos, r < ROWS, 0.0)
    b = tl.load(X + pos + 1, r < ROWS, 0.0)
    c = tl.load(X + pos + 2, r < ROWS, 0.0)
    d = tl.load(X + pos + 3, r < ROWS, 0.0)
    # A tile of 64 tokens shares a single contiguous four-dimensional codebook.
    lut = tl.load(BOOK + g * 1024 + tl.arange(0, 1024))
    w0 = tl.gather(lut, j * 4, 0).to(tl.float32)
    w1 = tl.gather(lut, j * 4 + 1, 0).to(tl.float32)
    w2 = tl.gather(lut, j * 4 + 2, 0).to(tl.float32)
    w3 = tl.gather(lut, j * 4 + 3, 0).to(tl.float32)
    norm = (w0 * w0 + w1 * w1) + (w2 * w2 + w3 * w3)
    xnorm = (a * a + b * b) + (c * c + d * d)
    dot = (a[:, None] * w0[None, :] + b[:, None] * w1[None, :]) + (c[:, None] * w2[None, :] + d[:, None] * w3[None, :])
    score = xnorm[:, None] + norm[None, :] - 2.0 * dot
    # Keep the FP32 distance expression and choose the first center on ties.
    minimum = tl.min(score, 1)
    ids = tl.min(tl.where(score == minimum[:, None], j[None, :].to(tl.float32), 256.0), 1).to(tl.int32)
    tl.store(OUT + r * HG + g, ids, r < ROWS)


def encode_vector(x, matrix, centers, mean=None):
    """Return uint8 indices and FP32 RMS. Round RMS only at the cache boundary."""
    rows, heads, dim = x.shape
    groups = dim // 4
    if centers.shape != (heads, groups, 256, 4) or centers.dtype != torch.float16 or not centers.is_contiguous():
        raise ValueError("Expected contiguous FP16 NOVA-KV centers")
    values, _ = transform(x, matrix, subtract=mean)
    codes = torch.empty((rows, heads, groups), device=x.device, dtype=torch.uint8)
    rms = torch.empty((rows, heads), device=x.device, dtype=torch.float32)
    if rows:
        _normalize[(rows * heads,)](
            values,
            rms,
            dim,
            SCALE_FLOOR,
            compile_mode="simd",
            num_stages=1,
            enable_fp_fusion=False,
            enable_auto_bind_sub_block=False,
        )
        if rows >= 128:
            _nearest_batch[(triton.cdiv(rows, 64), heads * groups)](
                values,
                centers,
                codes,
                rows,
                heads * groups,
                64,
                compile_mode="simd",
                num_stages=1,
                enable_fp_fusion=False,
                enable_auto_bind_sub_block=False,
            )
            return codes, rms
        _nearest_center[(rows * heads, groups // 4)](
            values,
            centers,
            codes,
            heads,
            groups,
            4,
            compile_mode="simd",
            num_stages=1,
            enable_fp_fusion=False,
            enable_auto_bind_sub_block=False,
        )
    return codes, rms
