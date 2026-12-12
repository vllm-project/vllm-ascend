# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 iHC gates/residuals and precision-preserving decode row reductions."""

from functools import cache

import torch
import torch_npu
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["tokens"])
def _hy4_first_ihc_pre(
    embedding,
    token_ids,
    gates,
    reduced,
    post,
    tokens,
    VOCAB_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    TILE: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    row_live = row < tokens if HAS_TAIL else tl.full((ROWS,), True, tl.int1)
    live = row_live[:, None] & (col[None, :] < WIDTH)
    offset = row[:, None] * WIDTH + col[None, :]
    token = tl.load(token_ids + row, row_live, other=VOCAB_SIZE)
    token = tl.where((token >= 0) & (token < VOCAB_SIZE), token, VOCAB_SIZE)
    gate_row = token * (2 * CHANNELS)
    x = tl.load(embedding + offset, live, 0).to(tl.float32)
    mixed = tl.full((ROWS, TILE), 0, tl.float32)
    for channel in tl.static_range(CHANNELS):
        pre = tl.load(gates + gate_row + channel, row_live, 0)
        mixed = mixed + x * pre[:, None]
        if tl.program_id(1) == 0:
            p = tl.load(gates + gate_row + CHANNELS + channel, row_live, 0)
            tl.store(post + row * CHANNELS + channel, p, row_live)
    tl.store(reduced + offset, mixed, live)


@triton.jit(do_not_specialize=["tokens"])
def _hy4_first_ihc_post(
    hidden,
    embedding,
    post,
    output,
    tokens,
    WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    HIDDEN_ROW_STRIDE: tl.constexpr,
    HIDDEN_COL_STRIDE: tl.constexpr,
    TILE: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    row_live = row < tokens if HAS_TAIL else tl.full((ROWS,), True, tl.int1)
    live = row_live[:, None] & (col[None, :] < WIDTH)
    offset = row[:, None] * WIDTH + col[None, :]
    hidden_offset = row[:, None] * HIDDEN_ROW_STRIDE + col[None, :] * HIDDEN_COL_STRIDE
    x = tl.load(hidden + hidden_offset, live, 0).to(tl.float32)
    residual = tl.load(embedding + offset, live, 0).to(tl.float32)
    for channel in tl.static_range(CHANNELS):
        gate = tl.load(post + row * CHANNELS + channel, row_live, 0)
        dst = (row[:, None] * CHANNELS + channel) * WIDTH + col[None, :]
        tl.store(output + dst, residual + x * gate[:, None], live)


def first_ihc_pre(
    embedding: torch.Tensor, token_ids: torch.Tensor, gates: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read prepacked gates for contiguous [tokens, width] embeddings."""
    tokens, width = embedding.shape
    channels = gates.shape[1] // 2
    reduced = torch.empty_like(embedding)
    post = torch.empty((tokens, channels), dtype=torch.float32, device=embedding.device)
    rows, tile = 4, 1024
    _hy4_first_ihc_pre[(triton.cdiv(tokens, rows), triton.cdiv(width, tile))](
        embedding,
        token_ids,
        gates,
        reduced,
        post,
        tokens,
        gates.shape[0] - 1,
        width,
        channels,
        tile,
        rows,
        tokens % rows != 0,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return reduced, post


def first_ihc_post(hidden: torch.Tensor, embedding: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
    """Broadcast a strided [tokens, width] residual into the iHC channels."""
    tokens, width = embedding.shape
    channels = post.shape[1]
    output = torch.empty((tokens, channels, width), dtype=hidden.dtype, device=embedding.device)
    rows, tile = 4, 1024
    _hy4_first_ihc_post[(triton.cdiv(tokens, rows), triton.cdiv(width, tile))](
        hidden,
        embedding,
        post,
        output,
        tokens,
        width,
        channels,
        hidden.stride(0),
        hidden.stride(1),
        tile,
        rows,
        tokens % rows != 0,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return output


# CANN 9.3 FP32 width-12288 means use the single-row reduction order at
# these outer-row tile sizes. Decompose precise request spans without changing
# their arithmetic; general batch reductions can change speculative decisions.
_PRECISE_MEAN_TILE_ROWS = (126, 84, 63, 28, 18, 9, 6, 2, 1)

DECODE_CHANNELS = 4

DECODE_HIDDEN_SIZE = 3072

_FUSED_PRE_GATE_BLOCK = 128

_FUSED_PRE_WEIGHT_BLOCK = 1024


@triton.jit(do_not_specialize=["tokens"])
def _ihc_pre_gate_logits_kernel(
    mixes,
    inverse_rms,
    scales,
    bias,
    pre_logits,
    post_logits,
    tokens,
    CHANNELS: tl.constexpr,
    MIX_ROW_STRIDE: tl.constexpr,
    MIX_COL_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offset < tokens * CHANNELS
    token = offset // CHANNELS
    channel = offset % CHANNELS
    inverse = tl.load(inverse_rms + token, live, 0.0)
    pre = tl.load(mixes + token * MIX_ROW_STRIDE + channel * MIX_COL_STRIDE, live, 0.0)
    post = tl.load(mixes + token * MIX_ROW_STRIDE + (CHANNELS + channel) * MIX_COL_STRIDE, live, 0.0)
    pre_scale = tl.load(scales)
    post_scale = tl.load(scales + 1)
    pre_bias = tl.load(bias + channel, live, 0.0)
    post_bias = tl.load(bias + CHANNELS + channel, live, 0.0)
    # Keep the eager FP32 operation order; launches disable FMA contraction.
    pre = (pre * inverse) * pre_scale + pre_bias
    post = (post * inverse) * post_scale + post_bias
    tl.store(pre_logits + offset, pre, live)
    tl.store(post_logits + offset, post, live)


@triton.jit(do_not_specialize=["tokens"])
def _ihc_pre_weighted_channels_kernel(
    hidden,
    pre_probability,
    post_probability,
    weighted,
    post_gates,
    tokens,
    CHANNELS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    MAGNITUDE: tl.constexpr,
    EPSILON: tl.constexpr,
    GATE_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offset < tokens * CHANNELS * HIDDEN_SIZE
    channel_row = offset // HIDDEN_SIZE
    probability = tl.load(pre_probability + channel_row, live, 0.0)
    value = tl.load(hidden + offset, live, 0.0).to(tl.float32)
    tl.store(weighted + offset, (probability + EPSILON) * value, live)
    gate_start = tl.program_id(0) * GATE_BLOCK
    if gate_start < tokens * CHANNELS:
        gate = gate_start + tl.arange(0, GATE_BLOCK)
        gate_live = gate < tokens * CHANNELS
        post_gate_probability = tl.load(post_probability + gate, gate_live, 0.0)
        tl.store(post_gates + gate, MAGNITUDE * post_gate_probability + EPSILON, gate_live)


def fused_ihc_pre_tail(
    hidden: torch.Tensor,
    mixes: torch.Tensor,
    inverse_rms: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    magnitude: float,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse decode gate arithmetic while keeping CANN sigmoid and channel sum."""
    tokens, channels, width = hidden.shape
    pre_logits = torch.empty((tokens, channels), dtype=torch.float32, device=hidden.device)
    post_logits = torch.empty_like(pre_logits)
    _ihc_pre_gate_logits_kernel[(triton.cdiv(tokens * channels, _FUSED_PRE_GATE_BLOCK),)](
        mixes,
        inverse_rms,
        scales,
        bias,
        pre_logits,
        post_logits,
        tokens,
        channels,
        mixes.stride(0),
        mixes.stride(1),
        _FUSED_PRE_GATE_BLOCK,
        num_warps=1,
        enable_fp_fusion=False,
    )
    # Preserve the original [tokens, channels] native sigmoid calls. Folding
    # sigmoid or ReduceSum into Triton requires separate numerical validation.
    pre_probability = pre_logits.sigmoid()
    post_probability = post_logits.sigmoid()
    weighted = torch.empty(hidden.shape, dtype=torch.float32, device=hidden.device)
    post_gates = torch.empty_like(post_probability)
    _ihc_pre_weighted_channels_kernel[(triton.cdiv(hidden.numel(), _FUSED_PRE_WEIGHT_BLOCK),)](
        hidden,
        pre_probability,
        post_probability,
        weighted,
        post_gates,
        tokens,
        channels,
        width,
        magnitude,
        epsilon,
        _FUSED_PRE_GATE_BLOCK,
        _FUSED_PRE_WEIGHT_BLOCK,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return torch.sum(weighted, dim=1).to(hidden.dtype), post_gates


@triton.jit
def _ihc_post_kernel(
    hidden,
    residual,
    gates,
    output,
    HIDDEN_SIZE: tl.constexpr,
    CHANNELS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    channel = tl.program_id(1)
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = col < HIDDEN_SIZE
    lane = token * CHANNELS + channel
    x = tl.load(hidden + token * HIDDEN_SIZE + col, mask, 0.0).to(tl.float32)
    r = tl.load(residual + lane * HIDDEN_SIZE + col, mask, 0.0).to(tl.float32)
    p = tl.load(gates + lane)
    tl.store(output + lane * HIDDEN_SIZE + col, r + p * x, mask)


def fused_ihc_post(hidden: torch.Tensor, residual: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
    """Add [tokens, channels, width] residuals using FP32 gates, then cast once."""
    tokens, channels, hidden_size = residual.shape
    output = torch.empty_like(residual)
    block_size = 1024
    _ihc_post_kernel[(tokens, channels, triton.cdiv(hidden_size, block_size))](
        hidden,
        residual,
        gates,
        output,
        hidden_size,
        channels,
        block_size,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return output


@cache
def decode_mean_workers(device_index: int) -> tuple[torch_npu.npu.Stream, ...]:
    """Reuse three streams per worker device; they outlive all captured graphs."""
    return tuple(torch_npu.npu.Stream(device=device_index) for _ in range(3))


def precise_row_mean(
    squares: torch.Tensor, means: torch.Tensor | None, rows: list[int], workers: tuple[torch_npu.npu.Stream, ...]
) -> torch.Tensor:
    """Keep each original single-row CANN mean, using independent output rows."""
    if means is None:
        means = torch.empty((squares.shape[0], 1), dtype=squares.dtype, device=squares.device)
    if squares.is_contiguous():
        # Keep single-row FP32 reduction order, including mixed/padded batches.
        # Only consecutive precise rows may share a CANN operation.
        at = 0
        while at < len(rows):
            end = at + 1
            while end < len(rows) and rows[end] == rows[end - 1] + 1:
                end += 1
            start, limit = rows[at], rows[end - 1] + 1
            for size in _PRECISE_MEAN_TILE_ROWS:
                while start + size <= limit:
                    stop = start + size
                    torch.mean(squares[start:stop], dim=-1, keepdim=True, out=means[start:stop])
                    start = stop
            at = end
        return means

    main = torch_npu.npu.current_stream()
    workers = workers[:1] if len(rows) < 18 else workers
    for stream in workers:
        stream.wait_stream(main)
    streams = (main, *workers)
    for offset, stream in enumerate(streams):
        with torch_npu.npu.stream(stream):
            for row in rows[offset :: len(streams)]:
                torch.mean(squares[row : row + 1], dim=-1, keepdim=True, out=means[row : row + 1])
    for stream in workers:
        main.wait_stream(stream)
    return means
