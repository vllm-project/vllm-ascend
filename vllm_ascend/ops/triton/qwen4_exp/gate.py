# SPDX-License-Identifier: Apache-2.0
"""Fused QSA output-gate activation for Ascend."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_PREFILL_MIN_ROWS = 128
_FLAT_BLOCK_ELEMENTS = 4096
_MIN_TILE_ELEMENTS = 32
_MAX_TILE_ELEMENTS = 8192
_MAX_BLOCK_ROWS = 8


@triton.jit(
    do_not_specialize=[
        "s_src_r",
        "s_out_r",
        "s_gate_r",
        "s_src_h",
        "s_out_h",
        "s_gate_h",
        "s_src_d",
        "s_out_d",
        "s_gate_d",
        "visible_stride",
        "head_dim",
        "rows",
        "num_actual_tokens",
    ]
)
def _qsa_sigmoid_mul_kernel(
    src_ptr,
    output_ptr,
    gate_ptr,
    visible_ptr,
    s_src_r,
    s_out_r,
    s_gate_r,
    s_src_h,
    s_out_h,
    s_gate_h,
    s_src_d,
    s_out_d,
    s_gate_d,
    visible_stride,
    width,
    head_dim,
    rows,
    num_actual_tokens,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    FLAT: tl.constexpr,
    HAS_VISIBLE: tl.constexpr = False,
    NDIM_3: tl.constexpr = False,
    UNIT_INNER: tl.constexpr = True,
    MULTI_COL: tl.constexpr = False,
):
    if FLAT:
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        zero64 = tl.full((), 0, tl.int64)
        w64 = width.to(tl.int64)
        total_els = rows.to(tl.int64) * w64
        live_els = num_actual_tokens.to(tl.int64) * w64
        num_tiles = tl.cdiv(total_els, BLOCK_SIZE)
        per = tl.cdiv(num_tiles, tl.num_programs(0))
        for tile in range(pid * per, tl.minimum((pid + 1) * per, num_tiles)):
            offs = (tile + zero64) * BLOCK_SIZE + cols
            mask = offs < total_els
            active = offs < live_els
            vals = tl.load(src_ptr + offs, mask=mask & active, other=0.0).to(tl.float32)
            gates = tl.load(gate_ptr + offs, mask=mask & active, other=0.0).to(tl.float32)
            tl.store(output_ptr + offs, tl.where(active, vals * tl.sigmoid(gates), 0.0), mask=mask)
    else:
        row = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]).to(tl.int64)
        active = row < num_actual_tokens
        if HAS_VISIBLE:
            active = active & tl.load(visible_ptr + row * visible_stride, mask=active, other=False).to(tl.int1)
        if not MULTI_COL and not NDIM_3 and UNIT_INNER:
            cols = tl.arange(0, BLOCK_SIZE)[None, :]
            mask = (cols < width) & (row < rows)
            vals = tl.load(src_ptr + row * s_src_r + cols, mask=mask & active, other=0.0).to(tl.float32)
            gates = tl.load(gate_ptr + row * s_gate_r + cols, mask=mask & active, other=0.0).to(tl.float32)
            tl.store(output_ptr + row * s_out_r + cols, tl.where(active, vals * tl.sigmoid(gates), 0.0), mask=mask)
        else:
            w64 = width.to(tl.int64)
            d64 = head_dim.to(tl.int64)
            for col_base in range(0, width, BLOCK_SIZE):
                cols = (col_base + tl.arange(0, BLOCK_SIZE))[None, :].to(tl.int64)
                mask = (cols < w64) & (row < rows)
                safe_c = tl.minimum(cols, w64 - 1)
                if NDIM_3:
                    h = safe_c // d64
                    d = safe_c - h * d64
                    src_offs = row * s_src_r + h * s_src_h + d * s_src_d
                    gate_offs = row * s_gate_r + h * s_gate_h + d * s_gate_d
                    out_offs = row * s_out_r + h * s_out_h + d * s_out_d
                else:
                    src_offs = row * s_src_r + safe_c * s_src_d
                    gate_offs = row * s_gate_r + safe_c * s_gate_d
                    out_offs = row * s_out_r + safe_c * s_out_d
                vals = tl.load(src_ptr + src_offs, mask=mask & active, other=0.0).to(tl.float32)
                gates = tl.load(gate_ptr + gate_offs, mask=mask & active, other=0.0).to(tl.float32)
                tl.store(output_ptr + out_offs, tl.where(active, vals * tl.sigmoid(gates), 0.0), mask=mask)


def _launch_gate_kernel(
    src: torch.Tensor,
    gate: torch.Tensor,
    output: torch.Tensor,
    rows: int,
    width: int,
    live_rows: int,
    *,
    flat_vis: torch.Tensor | None = None,
    ndim_3: bool = False,
) -> None:
    src_arg = src if live_rows > 0 else output
    if ndim_3:
        head_dim = output.shape[2]
        s_src = src_arg.stride()
        s_out = output.stride()
        s_gate = gate.stride()
        unit_inner = False
    else:
        head_dim = width
        s_src = (src_arg.stride(0), 0, src_arg.stride(1))
        s_out = (output.stride(0), 0, output.stride(1))
        s_gate = (gate.stride(0), 0, gate.stride(1))
        unit_inner = s_src[2] == 1 and s_out[2] == 1 and s_gate[2] == 1
    flat = (
        not ndim_3
        and flat_vis is None
        and rows >= _PREFILL_MIN_ROWS
        and output.is_contiguous()
        and gate.is_contiguous()
        and src_arg.is_contiguous()
    )
    multi_col = not flat and width > _MAX_TILE_ELEMENTS
    block_size = (
        _FLAT_BLOCK_ELEMENTS
        if flat
        else (_MAX_TILE_ELEMENTS if multi_col else max(_MIN_TILE_ELEMENTS, triton.next_power_of_2(width)))
    )
    block_rows = (
        min(_MAX_BLOCK_ROWS, max(1, _MAX_TILE_ELEMENTS // block_size))
        if (flat_vis is None and rows >= _PREFILL_MIN_ROWS and not flat and not ndim_3 and unit_inner and not multi_col)
        else 1
    )
    if flat:
        try:
            vcores = get_vectorcore_num()
        except AssertionError:
            init_device_properties_triton()
            vcores = get_vectorcore_num()
        programs = min(triton.cdiv(rows * width, block_size), vcores)
    else:
        programs = triton.cdiv(rows, block_rows)
    _qsa_sigmoid_mul_kernel[(programs,)](
        src_arg,
        output,
        gate,
        flat_vis if flat_vis is not None else output,
        s_src[0],
        s_out[0],
        s_gate[0],
        s_src[1],
        s_out[1],
        s_gate[1],
        s_src[2],
        s_out[2],
        s_gate[2],
        flat_vis.stride(0) if flat_vis is not None else 1,
        width,
        head_dim,
        rows,
        live_rows,
        BLOCK_SIZE=block_size,
        BLOCK_ROWS=block_rows,
        FLAT=flat,
        HAS_VISIBLE=flat_vis is not None,
        NDIM_3=ndim_3,
        UNIT_INNER=unit_inner,
        MULTI_COL=multi_col,
        num_warps=1 if flat else 8,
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
    flat_vis = visible_mask.reshape(-1) if visible_mask is not None else None
    if flat_vis is not None and flat_vis.numel() < live_rows:
        raise ValueError("QSA visible_mask must cover all live rows")
    _launch_gate_kernel(
        src if (strict or live_rows > 0) else output,
        gate,
        output,
        rows,
        width,
        live_rows,
        flat_vis=flat_vis,
    )


def qsa_sigmoid_mul_(output: torch.Tensor, gate: torch.Tensor, num_actual_tokens: int) -> None:
    """Gate leading live rows in place; zero the remaining rows."""
    _run_qsa_sigmoid_mul(output, gate, output, num_actual_tokens, strict=True)


def qsa_sigmoid_mul_out(src: torch.Tensor, gate: torch.Tensor, output: torch.Tensor, num_actual_tokens: int) -> None:
    """Gate leading live rows from ``src`` directly into ``output``; zero remaining rows."""
    _run_qsa_sigmoid_mul(src, gate, output, num_actual_tokens)


def qsa_masked_sigmoid_mul_out(
    src: torch.Tensor, gate: torch.Tensor, visible_mask: torch.Tensor, output: torch.Tensor, num_actual_tokens: int
) -> None:
    """Fuse zero-fill, visibility masking, and output sigmoid gating in one launch."""
    rows = output.shape[0]
    width = output[0].numel() if rows > 0 else 0
    if gate.shape[0] != rows or (rows > 0 and gate[0].numel() != width):
        raise ValueError("QSA output and gate must have matching row count and row width")
    if rows == 0 or width == 0:
        return
    live = min(max(int(num_actual_tokens), 0), rows)
    if src.shape[0] < live or (src.shape[0] > 0 and src[0].numel() != width):
        raise ValueError("QSA source rows must cover live tokens with matching width")
    flat_vis = visible_mask.reshape(-1)
    if flat_vis.numel() < live:
        raise ValueError("QSA visible_mask must cover all live rows")
    try:
        out_2d = output.view(rows, width)
    except RuntimeError:
        if output.ndim != 3:
            raise ValueError("Non-flattenable QSA output views must be 3D [rows, heads, head_dim]") from None
        _, heads, head_dim = output.shape
        src_3d = src[:live].reshape(live, heads, head_dim) if live > 0 else output
        _launch_gate_kernel(
            src_3d, gate.reshape(rows, heads, head_dim), output, rows, width, live, flat_vis=flat_vis, ndim_3=True
        )
        return
    _launch_gate_kernel(
        src[:live].reshape(live, width) if live > 0 else out_2d,
        gate.reshape(rows, width),
        out_2d,
        rows,
        width,
        live,
        flat_vis=flat_vis,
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
