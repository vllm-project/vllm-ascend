# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Four-tap convolution on the QKV columns of a packed RecoverSSM projection."""

import torch
from vllm.triton_utils import tl, triton

try:
    from triton.language.extra.cann import extension as cann  # type: ignore[import-untyped]
except (ImportError, OSError):
    cann = None

HAS_SLICE_OPS = callable(getattr(cann, "extract_slice", None)) and callable(getattr(cann, "insert_slice", None))


def supports_strided_conv_views(qkvz, ba, core, weights, state, slots, starts, channels, heads, dim, tokens, window):
    """Check tensor metadata only, before any write or device-side read."""
    if qkvz.ndim != 2 or ba.ndim != 2 or state.ndim != 3 or slots.ndim not in (1, 2):
        return False
    rows = qkvz.size(0)
    return (
        qkvz.shape == (rows, channels + heads * dim)
        and ba.shape == (rows, 2 * heads)
        and qkvz.stride(1) == ba.stride(1) == 1
        and weights.shape == (4, channels)
        and weights.is_contiguous()
        and state.size(1) >= 2 + window
        and state.size(2) == channels
        and state.stride(2) == 1
        and state.stride(1) >= channels
        and state.stride(0) >= (state.size(1) - 1) * state.stride(1) + channels
        and core.shape == (rows, heads, dim)
        and core.is_contiguous()
        and qkvz.dtype == weights.dtype == state.dtype == core.dtype == torch.bfloat16
        and (slots.ndim == 1 or slots.size(1) > 0)
        and starts.shape == (slots.size(0) + 1,)
        and slots.dtype in (torch.int32, torch.int64)
        and starts.dtype in (torch.int32, torch.int64)
        and qkvz.device == ba.device == weights.device == state.device == core.device == slots.device == starts.device
        and 0 < tokens <= min(rows, slots.size(0) * window)
    )


@triton.jit
def _decode_conv_kernel(
    x_ptr,
    state_ptr,
    weight_ptr,
    slots_ptr,
    starts_ptr,
    out_ptr,
    verify_ptr,
    stride_x,
    stride_slot,
    stride_history,
    stride_index,
    stride_start,
    num_tokens,
    num_slots,
    C: tl.constexpr,
    V: tl.constexpr,
    BLOCK_C: tl.constexpr,
    UNIFORM_FOUR: tl.constexpr,
    SILU: tl.constexpr,
):
    req = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    rows = tl.arange(0, 4)[:, None]
    start = tl.load(starts_ptr + req * stride_start)
    length = tl.load(starts_ptr + (req + 1) * stride_start) - start
    slot = tl.load(slots_ptr + req * stride_index).to(tl.int64)

    # An empty request has no verify program that writes its unused graph rows.
    # Initialize the uncovered suffix of both outputs in this launch.
    live_end = tl.load(starts_ptr + tl.num_programs(0) * stride_start)
    tail = live_end + req * 4 + rows
    if live_end + req * 4 < num_tokens:
        tl.store(out_ptr + tail * C + cols[None, :], 0, (tail < num_tokens) & (cols[None, :] < C))
        tl.store(verify_ptr + tail * V + cols[None, :], 0, (tail < num_tokens) & (cols[None, :] < V))

    if length <= 0:
        return
    row_mask = rows < length
    if C % BLOCK_C:
        row_mask = row_mask & (cols[None, :] < C)
        col_mask = cols[None, :] < C
    else:
        col_mask = None
    out = out_ptr + (start + rows) * C + cols[None, :]
    if slot <= 0 or slot >= num_slots:
        tl.store(out, 0, mask=row_mask)
        return

    state = state_ptr + slot * stride_slot + cols[None, :]
    history_mask = rows < 3
    if C % BLOCK_C:
        history_mask = history_mask & (cols[None, :] < C)
    history = tl.load(state + rows * stride_history, mask=history_mask, other=0)
    weights = tl.load(weight_ptr + rows * C + cols[None, :], mask=col_mask).to(tl.float32)
    x = x_ptr + (start + rows) * stride_x + cols[None, :]
    # Full rows use a single unmasked 2-D transfer on aligned channel tiles.
    # Graph replay can shorten requests after a uniform batch was captured.
    if UNIFORM_FOUR and length == 4:
        inputs = tl.load(x, mask=col_mask)
    else:
        inputs = tl.load(x, mask=row_mask, other=0)
    h0 = cann.extract_slice(history, (0, 0), (1, BLOCK_C), (1, 1)).to(tl.float32)
    h1 = cann.extract_slice(history, (1, 0), (1, BLOCK_C), (1, 1)).to(tl.float32)
    h2 = cann.extract_slice(history, (2, 0), (1, BLOCK_C), (1, 1)).to(tl.float32)
    x0 = cann.extract_slice(inputs, (0, 0), (1, BLOCK_C), (1, 1)).to(tl.float32)
    x1 = cann.extract_slice(inputs, (1, 0), (1, BLOCK_C), (1, 1)).to(tl.float32)
    x2 = cann.extract_slice(inputs, (2, 0), (1, BLOCK_C), (1, 1)).to(tl.float32)
    x3 = cann.extract_slice(inputs, (3, 0), (1, BLOCK_C), (1, 1)).to(tl.float32)
    w0 = cann.extract_slice(weights, (0, 0), (1, BLOCK_C), (1, 1))
    w1 = cann.extract_slice(weights, (1, 0), (1, BLOCK_C), (1, 1))
    w2 = cann.extract_slice(weights, (2, 0), (1, BLOCK_C), (1, 1))
    w3 = cann.extract_slice(weights, (3, 0), (1, BLOCK_C), (1, 1))

    y = tl.full((4, BLOCK_C), 0, tl.float32)
    y = cann.insert_slice(y, h0 * w0 + h1 * w1 + h2 * w2 + x0 * w3, (0, 0), (1, BLOCK_C), (1, 1))
    y = cann.insert_slice(y, h1 * w0 + h2 * w1 + x0 * w2 + x1 * w3, (1, 0), (1, BLOCK_C), (1, 1))
    y = cann.insert_slice(y, h2 * w0 + x0 * w1 + x1 * w2 + x2 * w3, (2, 0), (1, BLOCK_C), (1, 1))
    y = cann.insert_slice(y, x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3, (3, 0), (1, BLOCK_C), (1, 1))
    if SILU:
        y = y * tl.sigmoid(y)

    y = y.to(tl.bfloat16)

    # compact_conv_state selects three rows starting at accept - 1.
    head = cann.extract_slice(history, (1, 0), (2, BLOCK_C), (1, 1))
    tl.store(state + tl.arange(0, 2)[:, None] * stride_history, head, mask=col_mask)
    if UNIFORM_FOUR and length == 4:
        tl.store(state + (2 + rows) * stride_history, inputs, mask=col_mask)
        tl.store(out, y, mask=col_mask)
    else:
        tl.store(state + (2 + rows) * stride_history, inputs, mask=row_mask)
        tl.store(out, y, mask=row_mask)


def fused_strided_conv1d(
    qkv: torch.Tensor,
    state: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    starts: torch.Tensor,
    verify_out: torch.Tensor,
    window: int,
    silu: bool,
) -> torch.Tensor:
    """Write speculative history and return dense QKV with row-strided head views."""
    tokens, channels = qkv.shape
    out = qkv.new_empty((tokens, channels))
    if not tokens:
        return out
    if slots.ndim == 2:
        slots = slots[:, 0]
    requests = slots.shape[0]
    block = 1024 if channels % 1024 == 0 else 512 if channels % 512 == 0 else 256
    _decode_conv_kernel[(requests, triton.cdiv(channels, block))](
        qkv,
        state,
        weights,
        slots,
        starts,
        out,
        verify_out,
        qkv.stride(0),
        state.stride(0),
        state.stride(1),
        slots.stride(0),
        starts.stride(0),
        tokens,
        state.size(0),
        C=channels,
        V=verify_out.shape[-2] * verify_out.shape[-1],
        BLOCK_C=block,
        UNIFORM_FOUR=window == 4 and tokens == 4 * requests,
        SILU=silu,
    )
    return out
