# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed BF16 MTP3 GDN convolution for Ascend 950.

One Triton launch reads raw QKV from the QKVZ projection, updates the
speculative convolution history, and writes the filtered QKV. Model contract:
the first three cache rows were compacted after the preceding sampling step.
The caller must supply nondecreasing offsets and distinct positive active
page IDs. No device-to-host reads occur in the launch path.
"""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _tap4(x0, x1, x2, x3, w0, w1, w2, w3):
    y = x0.to(tl.float32) * w0
    y = tl.fma(x1.to(tl.float32), w1, y)
    y = tl.fma(x2.to(tl.float32), w2, y)
    y = tl.fma(x3.to(tl.float32), w3, y)
    return (y / (1.0 + tl.exp(-y))).to(tl.bfloat16)


@triton.jit(do_not_specialize=["tokens", "pages"])
def _packed_conv4_a5(
    X,
    S,
    W,
    LOC,
    IDS,
    Y,
    tokens,
    pages,
    PITCH_X: tl.constexpr,
    PITCH_S: tl.constexpr,
    PITCH_LOC: tl.constexpr,
    PITCH_IDS: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    lane = tile * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(LOC + row * PITCH_LOC).to(tl.int64)
    end = tl.load(LOC + (row + 1) * PITCH_LOC).to(tl.int64)
    n = end - start
    if row == tl.num_programs(1) - 1:
        # Empty final rows are common in a replayed graph.
        for t in range(tl.maximum(end, 0), tokens):
            tl.store(Y + t * C + lane, 0.0)
    if (n <= 0) | (n > 4) | (start < 0) | (end > tokens):
        return
    page = tl.load(IDS + row * PITCH_IDS).to(tl.int64)
    if (page <= 0) | (page >= pages):
        for t in range(start, end):
            tl.store(Y + t * C + lane, 0.0)
        return

    state = S + page * PITCH_S + lane
    x = X + start * PITCH_X + lane
    y = Y + start * C + lane
    h0 = tl.load(state)
    h1 = tl.load(state + C)
    h2 = tl.load(state + 2 * C)
    w0 = tl.load(W + lane).to(tl.float32)
    w1 = tl.load(W + C + lane).to(tl.float32)
    w2 = tl.load(W + 2 * C + lane).to(tl.float32)
    w3 = tl.load(W + 3 * C + lane).to(tl.float32)
    x0 = tl.load(x)
    tl.store(y, _tap4(h0, h1, h2, x0, w0, w1, w2, w3))
    # Copy the raw, unfiltered values to rows [0, n+2). The sampler
    # subsequently selects [accepted-1, accepted+2) for compaction.
    tl.store(state, h1)
    tl.store(state + C, h2)
    tl.store(state + 2 * C, x0)
    if n > 1:
        x1 = tl.load(x + PITCH_X)
        tl.store(y + C, _tap4(h1, h2, x0, x1, w0, w1, w2, w3))
        tl.store(state + 3 * C, x1)
        if n > 2:
            x2 = tl.load(x + 2 * PITCH_X)
            tl.store(y + 2 * C, _tap4(h2, x0, x1, x2, w0, w1, w2, w3))
            tl.store(state + 4 * C, x2)
            if n > 3:
                x3 = tl.load(x + 3 * PITCH_X)
                tl.store(y + 3 * C, _tap4(x0, x1, x2, x3, w0, w1, w2, w3))
                tl.store(state + 5 * C, x3)


def prepare(proj, conv, convw, query_start_loc, state_indices, *, block=2048):
    """Return [T,8192]. Only conv and out are mutated. No aliases permitted."""
    width = 8192
    if proj.ndim != 2 or proj.shape[1] != 12288 or proj.stride(1) != 1 or proj.stride(0) < 12288:
        raise ValueError("expected packed QKVZ [T,12288]")
    if conv.ndim != 3 or conv.shape[1:] != (6, width) or conv.stride(1) != width or conv.stride(2) != 1:
        raise ValueError("expected cache [pages,6,8192], contiguous within each page")
    if conv.shape[0] < 1 or conv.stride(0) < 6 * width or convw.shape != (4, width) or not convw.is_contiguous():
        raise ValueError("expected disjoint cache pages and contiguous weights [4,8192]")
    tokens, rows = proj.shape[0], state_indices.numel()
    if state_indices.ndim != 1 or query_start_loc.shape != (rows + 1,) or tokens > rows * 4:
        raise ValueError("expected [N] page IDs, [N+1] offsets and at most 4N tokens")
    if block not in (1024, 2048, 4096):
        raise ValueError("block must be 1024, 2048 or 4096")
    out = proj.new_empty((tokens, width))
    if any(t.dtype != torch.bfloat16 for t in (proj, conv, convw, out)):
        raise TypeError("expected BF16 inputs and output")
    if any(t.dtype not in (torch.int32, torch.int64) for t in (state_indices, query_start_loc)):
        raise TypeError("expected INT32 or INT64 metadata")
    if proj.device.type != "npu" or any(
        t.device != proj.device for t in (conv, convw, state_indices, query_start_loc, out)
    ):
        raise ValueError("all tensors must be on the same NPU")
    if tokens:
        _packed_conv4_a5[(width // block, rows)](
            proj,
            conv,
            convw,
            query_start_loc,
            state_indices,
            out,
            tokens,
            conv.shape[0],
            proj.stride(0),
            conv.stride(0),
            query_start_loc.stride(0),
            state_indices.stride(0),
            width,
            block,
        )
    return out


# Strided Z and final padding mask adapted from vllm-ascend #27032.
@triton.jit
def _gdn_strided_norm_kernel(X, Z, W, Y, END, eps, HEADS: tl.constexpr, STRIDE: tl.constexpr, SILU: tl.constexpr):
    live = tl.load(END)
    token = tl.program_id(0)
    rows = tl.arange(0, HEADS)[:, None]
    cols = tl.arange(0, 128)
    idx = rows * 128 + cols[None, :]
    offset = token * (HEADS * 128) + idx
    x = tl.load(X + offset, mask=token < live, other=0.0).to(tl.float32)
    z = tl.load(Z + token * STRIDE + idx, mask=token < live, other=0.0).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 128 + eps)
    gate = tl.sigmoid(z)
    if SILU:
        gate = z * gate
    result = x * inv[:, None] * w[None, :] * gate
    tl.store(Y + offset, tl.where(token < live, result, 0.0))


def norm_out(x, z, norm, out, end):
    """Read Z with its projection stride and clear padded graph rows."""
    if x.ndim != 3 or x.shape[1:] != (32, 128) or z.shape != x.shape or out.shape != x.shape:
        raise ValueError("expected [T, 32, 128] values, gates and output")
    if not x.is_contiguous() or not out.is_contiguous() or z.stride()[1:] != (128, 1):
        raise ValueError("expected dense heads and contiguous input/output")
    if end.numel() != 1 or norm.weight.shape != (128,) or not norm.weight.is_contiguous():
        raise ValueError("expected one end offset and 128 contiguous norm weights")
    if not x.size(0):
        return
    _gdn_strided_norm_kernel[(x.size(0),)](
        x, z, norm.weight, out, end, norm.eps, x.size(1), z.stride(0), norm.activation in ("silu", "swish")
    )


def run_packed(kernels, proj, ba, conv, checkpoint, replay, weights, offsets, ids, a_log, dt_bias, norm, out):
    """Execute on validated tensors. Warmup and runtime use the same layout."""
    tokens = proj.shape[0]
    # Prepare returns fresh aligned contiguous QKV. Preserve pitch 8192
    # even at T=1 to reuse the registered TileLang key. Gated RMSNorm
    # initializes every padding row, so Verify can use an empty output.
    raw = torch.empty_like(out)
    b, a = ba.chunk(2, dim=-1)
    z = proj[:, 8192:].as_strided((tokens, 32, 128), (12288, 128, 1))
    # State mutation starts here. Exceptions must propagate without retry.
    filtered = prepare(proj, conv, weights, offsets, ids)
    q, k, v = filtered.split((2048, 2048, 4096), dim=-1)
    strides = (tokens * 8192, 8192, 128, 1)
    kernels.verify(
        a_log,
        a,
        b,
        dt_bias,
        q.as_strided((1, tokens, 16, 128), strides),
        k.as_strided((1, tokens, 16, 128), strides),
        v.as_strided((1, tokens, 32, 128), strides),
        checkpoint_state=checkpoint,
        replay_cache=replay,
        query_start_loc=offsets,
        state_indices=ids,
        spec_query_len=4,
        out=raw.unsqueeze(0),
    )
    norm_out(raw, z, norm, out, offsets[-1:])


# A worker executes the same kernels on independent two-page scratch storage
# before capturing graphs. No model page is ever written by warmup.
_WARMED = set()


def _layout(conv, checkpoint, replay, a_log, dt_bias):
    return (conv.device, conv.stride(), checkpoint.stride(), replay.stride(), a_log.dtype, dt_bias.dtype)


def is_ready(conv, checkpoint, replay, a_log, dt_bias):
    return _layout(conv, checkpoint, replay, a_log, dt_bias) in _WARMED


@torch.inference_mode()
def warmup(conv, checkpoint, replay, a_log, dt_bias, norm, kernels):
    """Warm both packed BA strides and the aligned / unaligned END specializations."""
    if tuple(conv.shape[1:]) != (6, 8192) or conv.stride()[1:] != (8192, 1):
        return
    if conv.dtype != torch.bfloat16 or norm.weight.dtype != torch.bfloat16 or conv.stride(0) % 16:
        return
    key = _layout(conv, checkpoint, replay, a_log, dt_bias)
    if key in _WARMED:
        return
    device = conv.device

    def scratch(t):
        buf = torch.empty_strided((2, *t.shape[1:]), t.stride(), device=device, dtype=t.dtype)
        return buf.zero_()

    hist, cp, records = map(scratch, (conv, checkpoint, replay))
    weights = conv.new_zeros((4, 8192))
    # The row count may change at replay. END is a slice of the offsets
    # array, with a different pointer alignment for different graph buckets.
    for rows, tokens in ((1, 1), (2, 4), (4, 4)):
        offsets = torch.tensor([0] + [tokens] * rows, device=device, dtype=torch.int32)
        ids = torch.ones(rows, device=device, dtype=torch.int32)
        proj = conv.new_zeros((tokens, 12288))
        ba = conv.new_zeros((tokens, 64))
        out = conv.new_empty((tokens, 32, 128))
        run_packed(kernels, proj, ba, hist, cp, records, weights, offsets, ids, a_log, dt_bias, norm, out)
    _WARMED.add(key)
