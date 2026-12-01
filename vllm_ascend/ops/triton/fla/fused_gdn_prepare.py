# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_BLOCK_SIZE = 1024
_MAX_FULL_ROW_WIDTH = 8192
_MIN_MULTI_ROW_TOKENS = 16
_NARROW_MULTI_ROW_TOKENS = 1024
_LONG_PREFILL_TOKENS = 8192
_LONG_PREFILL_WIDTH = 2048


@triton.jit(do_not_specialize=["num_tokens"])
def fused_gdn_prepare_kernel(
    mixed_qkv,
    b,
    a,
    core_attn_out,
    mixed_qkvz,
    mixed_ba,
    num_tokens,
    QKVZ_ROW_STRIDE: tl.constexpr,
    BA_ROW_STRIDE: tl.constexpr,
    QKV_WIDTH: tl.constexpr,
    BA_WIDTH: tl.constexpr,
    CORE_WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    BLOCK_CORE: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
):
    if BLOCK_ROWS == 1:
        row = tl.program_id(0).to(tl.int64)
        block = tl.program_id(1)
        offsets = block.to(tl.int64) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        qkv_mask = offsets < QKV_WIDTH
        qkv = tl.load(mixed_qkvz + row * QKVZ_ROW_STRIDE + offsets, mask=qkv_mask)
        tl.store(mixed_qkv + row * QKV_WIDTH + offsets, qkv, mask=qkv_mask)
        core_offsets = block.to(tl.int64) * BLOCK_COLS + tl.arange(0, BLOCK_CORE)
        core_mask = core_offsets < CORE_WIDTH
        tl.store(core_attn_out + row * CORE_WIDTH + core_offsets, 0.0, mask=core_mask)
        ba_offsets = tl.arange(0, BLOCK_HEADS)
        ba_mask = (block == 0) & (ba_offsets < BA_WIDTH)
        b_data = tl.load(mixed_ba + row * BA_ROW_STRIDE + ba_offsets, mask=ba_mask)
        a_data = tl.load(mixed_ba + row * BA_ROW_STRIDE + BA_WIDTH + ba_offsets, mask=ba_mask)
        tl.store(b + row * BA_WIDTH + ba_offsets, b_data, mask=ba_mask)
        tl.store(a + row * BA_WIDTH + ba_offsets, a_data, mask=ba_mask)
    else:
        row_start = tl.program_id(0).to(tl.int64) * BLOCK_ROWS
        local_rows = tl.arange(0, BLOCK_ROWS)
        if BLOCK_ROWS * max(QKVZ_ROW_STRIDE, BA_ROW_STRIDE, QKV_WIDTH, CORE_WIDTH, 2 * BA_WIDTH) > 2147483647:
            local_rows = local_rows.to(tl.int64)
        block = tl.program_id(1)
        cols = block * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        valid_rows = local_rows[:, None] < num_tokens - tl.program_id(0) * BLOCK_ROWS
        qkv_mask = valid_rows & (cols[None, :] < QKV_WIDTH)
        qkv = tl.load(
            mixed_qkvz + row_start * QKVZ_ROW_STRIDE + local_rows[:, None] * QKVZ_ROW_STRIDE + cols[None, :], qkv_mask
        )
        tl.store(mixed_qkv + row_start * QKV_WIDTH + local_rows[:, None] * QKV_WIDTH + cols[None, :], qkv, qkv_mask)
        core_cols = block * BLOCK_COLS + tl.arange(0, BLOCK_CORE)
        core_mask = valid_rows & (core_cols[None, :] < CORE_WIDTH)
        tl.store(
            core_attn_out + row_start * CORE_WIDTH + local_rows[:, None] * CORE_WIDTH + core_cols[None, :],
            0.0,
            core_mask,
        )
        heads = tl.arange(0, BLOCK_HEADS)
        ba_mask = valid_rows & (heads[None, :] < BA_WIDTH) & (block == 0)
        b_data = tl.load(
            mixed_ba + row_start * BA_ROW_STRIDE + local_rows[:, None] * BA_ROW_STRIDE + heads[None, :], ba_mask
        )
        tl.store(b + row_start * BA_WIDTH + local_rows[:, None] * BA_WIDTH + heads[None, :], b_data, ba_mask)
        a_data = tl.load(
            mixed_ba + row_start * BA_ROW_STRIDE + local_rows[:, None] * BA_ROW_STRIDE + BA_WIDTH + heads[None, :],
            ba_mask,
        )
        tl.store(a + row_start * BA_WIDTH + local_rows[:, None] * BA_WIDTH + heads[None, :], a_data, ba_mask)


def _prepare_config(tokens, width, core_width, dtype):
    # Full rows avoid redundant BA work and improve intermediate-batch packing.
    # Keep wide / FP32 inputs on the bounded original column tiling.
    tile_width = max(width, core_width)
    if tile_width <= _MAX_FULL_ROW_WIDTH and dtype in (torch.float16, torch.bfloat16):
        rows = (
            1
            if tokens < _MIN_MULTI_ROW_TOKENS or (tile_width <= _BLOCK_SIZE and tokens < _NARROW_MULTI_ROW_TOKENS)
            else 2
        )
        # Measured long, narrow prefills regress with two-row tiles;
        # retain four-row packing in this regime.
        if tokens >= _LONG_PREFILL_TOKENS and tile_width <= _LONG_PREFILL_WIDTH:
            rows = 4
        return rows, 1 << (tile_width - 1).bit_length()
    return 1, _BLOCK_SIZE


def supports_gdn_prepare(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
    """Accept packed, TP-local projections with unit column strides."""
    return (
        mixed_qkvz.ndim == 2
        and mixed_ba.ndim == 2
        and mixed_qkvz.shape[0] == mixed_ba.shape[0]
        and mixed_qkvz.device == mixed_ba.device
        and mixed_qkvz.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and mixed_ba.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and mixed_qkvz.stride(1) == mixed_ba.stride(1) == 1
        and qkv_width > 0
        and head_v_dim > 0
        and 0 < num_v_heads <= _BLOCK_SIZE
        and mixed_qkvz.shape[1] == qkv_width + num_v_heads * head_v_dim
        and mixed_ba.shape[1] == 2 * num_v_heads
    )


def _prepare_fake(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
    tokens = mixed_qkvz.shape[0]
    return (
        mixed_qkvz.new_empty((tokens, qkv_width)),
        mixed_ba.new_empty((tokens, num_v_heads)),
        mixed_ba.new_empty((tokens, num_v_heads)),
        mixed_qkvz.new_empty((tokens, num_v_heads, head_v_dim)),
    )


def _prepare(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    qkv_width: int,
    num_v_heads: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not supports_gdn_prepare(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
        raise ValueError("Unsupported packed GDN projection shape, dtype or stride")
    # Keep fresh allocation and writes inside one functional custom op, avoiding
    # AOT clones of empty output buffers before the Triton launch.
    mixed_qkv, b, a, core_attn_out = _prepare_fake(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim)
    tokens = mixed_qkvz.shape[0]
    core_width = num_v_heads * head_v_dim
    rows, cols = _prepare_config(tokens, qkv_width, core_width, mixed_qkvz.dtype)
    if tokens > 0:
        fused_gdn_prepare_kernel[((tokens + rows - 1) // rows, (max(qkv_width, core_width) + cols - 1) // cols)](
            mixed_qkv,
            b,
            a,
            core_attn_out,
            mixed_qkvz,
            mixed_ba,
            tokens,
            mixed_qkvz.stride(0),
            mixed_ba.stride(0),
            qkv_width,
            num_v_heads,
            core_width,
            BLOCK_ROWS=rows,
            BLOCK_COLS=cols,
            BLOCK_CORE=min(cols, 1 << (core_width - 1).bit_length()),
            BLOCK_HEADS=1 << (num_v_heads - 1).bit_length(),
        )
    return mixed_qkv, b, a, core_attn_out


direct_register_custom_op(
    op_name="ascend_fused_gdn_prepare",
    op_func=_prepare,
    fake_impl=_prepare_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def fused_gdn_prepare(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
    """Copy QKV/B/A and zero the full output in one Triton launch.

    Z remains a view. No normalization, gate activation or state update occurs.
    Callers must keep their existing path when the support predicate is false.
    """
    mixed_qkv, b, a, core = torch.ops.vllm.ascend_fused_gdn_prepare(
        mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim
    )
    z = mixed_qkvz[:, qkv_width:].reshape(mixed_qkvz.shape[0], num_v_heads, head_v_dim)
    return mixed_qkv, z, b, a, core
