# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.gdn_leapquant_state import GDNPageLayout


@triton.jit
def _read_state(
    Codes,
    Factors,
    Pool,
    Cursor,
    base,
    History,
    history_base,
    head,
    kh,
    y,
    x,
    SM: tl.constexpr,
    SC: tl.constexpr,
    L: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
):
    # V-first. During prefill most continuations have just checkpointed
    # and have no history. A page boundary can also truncate a window.
    count = tl.minimum(16, tl.maximum(0, tl.load(Cursor + base)))
    codes = Codes + base * 4 + head * 16384 + y[:, None] * 128 + x[None, :]
    # Three value heads share a column vector, each row has two independent scales.
    state = tl.load(codes).to(tl.float32) * tl.load(Pool + SM + base + kh * 128 + x)[None, :]
    scales = Pool + SC + base + head * 256 + y
    lo = tl.load(scales)
    hi = tl.load(scales + 128)
    state = state * tl.where(x[None, :] < 64, lo[:, None], hi[:, None])
    correction = tl.full((32, 128), 0.0, tl.float32)
    # Page offsets are in INT32 words. Factors address individual FP16 elements.
    for r in tl.static_range(4):
        iy = (y // 64 * 4 + r) * 64 + y % 64
        ix = (x // 64 * 4 + r) * 64 + x % 64
        left = tl.load(Factors + (L + base) * 2 + head * 512 + iy).to(tl.float32)
        right = tl.load(Factors + (R + base) * 2 + head * 512 + ix).to(tl.float32)
        correction += left[:, None] * right[None, :]
    state += correction
    for i in range(count):
        gate = tl.load(History + G + history_base + head * 16 + i)
        delta = tl.load(History + D + history_base + head * 2048 + i * 128 + y)
        key = tl.load(History + K + history_base + kh * 2048 + i * 128 + x)
        state = state * tl.exp(gate) + delta[:, None] * key[None, :]
    return state


@triton.jit
def _restore_kernel(
    IDs,
    Valid,
    Codes,
    Factors,
    Pool,
    Cursor,
    History,
    Slots,
    Out,
    page_stride: tl.int64,
    num_pages,
    id_stride,
    valid_stride,
    ring_stride: tl.constexpr,
    num_slots: tl.constexpr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    SM: tl.constexpr,
    SC: tl.constexpr,
    L: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1) // 4
    x = tl.arange(0, 128)
    y = tl.program_id(1) % 4 * 32 + tl.arange(0, 32)
    slot = tl.load(IDs + row * id_stride).to(tl.int64)
    valid = tl.load(Valid + row * valid_stride).to(tl.int32)
    request = tl.load(Slots + row).to(tl.int64)
    valid = valid & (request >= 0) & (request < num_slots)
    history_base = request * ring_stride
    if (slot > 0) & (slot < num_pages) & (valid != 0):
        state = _read_state(
            Codes,
            Factors,
            Pool,
            Cursor,
            slot * page_stride,
            History,
            history_base,
            head,
            head // (HV // HK),
            y,
            x,
            SM,
            SC,
            L,
            R,
            D,
            K,
            G,
        )
    else:
        state = tl.full((32, 128), 0.0, tl.float32)
    offset = (row.to(tl.int64) * HV + head) * 16384
    tl.store(Out + offset + y[:, None] * 128 + x[None, :], state)


def restore_prefill(
    layout: GDNPageLayout, pool: torch.Tensor, indices: torch.Tensor, valid: torch.Tensor, *, ring
) -> torch.Tensor:
    """Materialize only live continuations into the FP32 FLA input buffer."""
    n = indices.numel()
    words = layout.checkpoint_words
    history, slots = ring
    if (
        history.shape != (history.size(0), layout.ring_words)
        or history.dtype != torch.float32
        or history.device != pool.device
        or not history.is_contiguous()
        or slots.shape != (n,)
        or slots.dtype != torch.int32
        or slots.device != pool.device
        or not slots.is_contiguous()
    ):
        raise ValueError("Invalid GDN prefill ring")
    if (
        indices.shape != (n,)
        or valid.shape != (n,)
        or valid.dtype != torch.bool
        or indices.dtype not in (torch.int32, torch.int64)
        or pool.dtype != torch.int32
        or pool.ndim != 2
        or pool.size(1) != words
        or pool.stride(1) != 1
        or pool.stride(0) < words
        or valid.device != pool.device
        or indices.device != pool.device
        or layout.value_dim != 128
        or layout.key_dim != 128
    ):
        raise ValueError("Invalid GDN prefill inputs")
    out = torch.empty((n, layout.value_heads, 128, 128), device=pool.device, dtype=torch.float32)
    if n:
        cursor, offsets = layout.offsets
        _restore_kernel[(n, layout.value_heads * 4)](
            indices,
            valid,
            pool.view(torch.int8),
            pool.view(torch.float16),
            pool.view(torch.float32),
            pool[:, cursor:],
            history,
            slots,
            out,
            pool.stride(0),
            pool.size(0),
            indices.stride(0),
            valid.stride(0),
            layout.ring_words,
            history.size(0),
            layout.key_heads,
            layout.value_heads,
            *offsets,
        )
    return out
