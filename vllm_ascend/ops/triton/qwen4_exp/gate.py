# SPDX-License-Identifier: Apache-2.0
"""Fused QSA output-gate activation for Ascend."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_PREFILL_MIN_ROWS = 128
_FLAT_BLOCK_ELEMENTS = 4096
_MAX_TILE_ELEMENTS = 8192
_MAX_BLOCK_ROWS = 8


def _get_gate_vector_cores() -> int:
    try:
        return get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        return get_vectorcore_num()


@triton.jit(do_not_specialize=["num_actual_tokens", "rows"])
def _qsa_sigmoid_mul_kernel(
    src_ptr,
    output_ptr,
    gate_ptr,
    visible_ptr,
    src_row_stride,
    output_row_stride,
    gate_row_stride,
    visible_stride,
    width,
    rows,
    num_actual_tokens,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    FLAT: tl.constexpr,
    HAS_VISIBLE: tl.constexpr = False,
):
    if FLAT:
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_SIZE)
        zero64 = tl.full((), 0, tl.int64)
        width64 = width.to(tl.int64)
        total_els = rows.to(tl.int64) * width64
        live_els = num_actual_tokens.to(tl.int64) * width64
        num_tiles = tl.cdiv(total_els, BLOCK_SIZE)
        per_prog = tl.cdiv(num_tiles, nprog)
        t_start = pid * per_prog
        t_end = tl.minimum(t_start + per_prog, num_tiles)
        for tile in range(t_start, t_end):
            offsets = (tile + zero64) * BLOCK_SIZE + cols
            mask = offsets < total_els
            active = offsets < live_els
            values = tl.load(src_ptr + offsets, mask=mask & active, other=0.0).to(tl.float32)
            gates = tl.load(gate_ptr + offsets, mask=mask & active, other=0.0).to(tl.float32)
            tl.store(
                output_ptr + offsets,
                tl.where(active, values * tl.sigmoid(gates), 0.0),
                mask=mask,
            )
    else:
        row = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)[None, :]
        src_offsets = row * src_row_stride + cols
        output_offsets = row * output_row_stride + cols
        gate_offsets = row * gate_row_stride + cols
        mask = (cols < width) & (row < rows)
        active = row < num_actual_tokens
        if HAS_VISIBLE:
            vis = tl.load(visible_ptr + row * visible_stride, mask=active, other=False).to(tl.int1)
            active = active & vis
        values = tl.load(src_ptr + src_offsets, mask=mask & active, other=0.0).to(tl.float32)
        gates = tl.load(gate_ptr + gate_offsets, mask=mask & active, other=0.0).to(tl.float32)
        tl.store(
            output_ptr + output_offsets,
            tl.where(active, values * tl.sigmoid(gates), 0.0),
            mask=mask,
        )


def _run_qsa_sigmoid_mul(
    src: torch.Tensor,
    gate: torch.Tensor,
    output: torch.Tensor,
    num_actual_tokens: int,
    *,
    visible_mask: torch.Tensor | None = None,
    strict: bool = False,
) -> None:
    if output.shape != gate.shape:
        raise ValueError("QSA output and gate must have the same shape")
    rows, width = output.shape
    if strict:
        if output.stride(1) != 1 or gate.stride(1) != 1:
            raise ValueError("QSA output and gate must be contiguous in the last dimension")
        if width > _MAX_TILE_ELEMENTS:
            raise ValueError("QSA gate width must not exceed 8192")
    if rows == 0 or width == 0:
        return
    live_rows = num_actual_tokens if strict else min(max(int(num_actual_tokens), 0), rows)
    if not strict and (src.shape[0] < live_rows or (live_rows > 0 and src.shape[1] != width)):
        raise ValueError("QSA source rows must cover live tokens with matching width")
    flat_vis = visible_mask.view(-1) if visible_mask is not None else None
    if not strict and (
        output.device.type != "npu"
        or width > _MAX_TILE_ELEMENTS
        or output.stride(1) != 1
        or gate.stride(1) != 1
        or (live_rows > 0 and src.stride(1) != 1)
    ):
        if live_rows > 0:
            gated = (src[:live_rows].to(torch.float32) * torch.sigmoid(gate[:live_rows].to(torch.float32))).to(
                output.dtype
            )
            if flat_vis is not None:
                active = flat_vis[:live_rows].to(torch.bool).unsqueeze(1)
                torch.where(active, gated, output.new_zeros(()), out=output[:live_rows])
            else:
                output[:live_rows].copy_(gated)
        if rows > live_rows:
            output[live_rows:].zero_()
        return
    src_arg = src if (strict or live_rows > 0) else output
    flat = (
        flat_vis is None
        and rows >= _PREFILL_MIN_ROWS
        and output.is_contiguous()
        and gate.is_contiguous()
        and src_arg.is_contiguous()
    )
    block_size = _FLAT_BLOCK_ELEMENTS if flat else triton.next_power_of_2(width)
    # Amortize per-program overhead for prefill without reducing decode parallelism.
    block_rows = (
        min(_MAX_BLOCK_ROWS, max(1, _MAX_TILE_ELEMENTS // block_size))
        if (flat_vis is None and rows >= _PREFILL_MIN_ROWS and not flat)
        else 1
    )
    programs = (
        min(triton.cdiv(rows * width, block_size), _get_gate_vector_cores()) if flat else triton.cdiv(rows, block_rows)
    )
    _qsa_sigmoid_mul_kernel[(programs,)](
        src_arg,
        output,
        gate,
        flat_vis if flat_vis is not None else output,
        src_arg.stride(0),
        output.stride(0),
        gate.stride(0),
        flat_vis.stride(0) if flat_vis is not None else 1,
        width,
        rows,
        live_rows,
        BLOCK_SIZE=block_size,
        BLOCK_ROWS=block_rows,
        FLAT=flat,
        HAS_VISIBLE=flat_vis is not None,
        num_warps=1 if flat else 8,
    )


def qsa_sigmoid_mul_(output: torch.Tensor, gate: torch.Tensor, num_actual_tokens: int) -> None:
    """Gate leading live rows in place; zero the remaining rows."""
    _run_qsa_sigmoid_mul(output, gate, output, num_actual_tokens, strict=True)


def qsa_sigmoid_mul_out(
    src: torch.Tensor,
    gate: torch.Tensor,
    output: torch.Tensor,
    num_actual_tokens: int,
) -> None:
    """Gate leading live rows from ``src`` directly into ``output``; zero remaining rows."""
    _run_qsa_sigmoid_mul(src, gate, output, num_actual_tokens)


def qsa_masked_sigmoid_mul_out(
    src: torch.Tensor,
    gate: torch.Tensor,
    visible_mask: torch.Tensor,
    output: torch.Tensor,
    num_actual_tokens: int,
) -> None:
    """Fuse zero-fill, visibility masking, and output sigmoid gating in one launch."""
    total_rows = output.shape[0]
    width = output[0].numel() if total_rows > 0 else 0
    if total_rows == 0 or width == 0:
        return
    live_rows = min(max(int(num_actual_tokens), 0), total_rows, src.shape[0])
    _run_qsa_sigmoid_mul(
        src.view(src.shape[0], width),
        gate.view(total_rows, width),
        output.view(total_rows, width),
        live_rows,
        visible_mask=visible_mask,
    )


def _qsa_sigmoid_mul_fake(output: torch.Tensor, gate: torch.Tensor, num_actual_tokens: int) -> None:
    return None


direct_register_custom_op(
    op_name="qwen4_exp_ascend_qsa_sigmoid_mul_",
    op_func=qsa_sigmoid_mul_,
    fake_impl=_qsa_sigmoid_mul_fake,
    mutates_args=["output"],
    dispatch_key="PrivateUse1",
)

__all__ = ["qsa_masked_sigmoid_mul_out", "qsa_sigmoid_mul_", "qsa_sigmoid_mul_out"]
