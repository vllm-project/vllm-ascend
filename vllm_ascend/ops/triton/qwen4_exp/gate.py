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


def _vector_cores() -> int:
    try:
        return get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        return get_vectorcore_num()


def _is_dense_row_3d(t: torch.Tensor) -> bool:
    return t.stride(2) == 1 and (t.shape[1] == 1 or t.stride(1) == t.shape[2])


def _as_3d_rows(t: torch.Tensor, rows: int, heads: int, head_dim: int) -> torch.Tensor:
    if t.ndim == 2 and heads == 1 and t.shape == (rows, head_dim):
        return t.unsqueeze(1)
    if t.ndim == 3 and t.shape == (rows, heads, head_dim):
        return t
    return t.reshape(rows, heads, head_dim)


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
    UNIT_2D: tl.constexpr = True,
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
    elif UNIT_2D:
        row = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)[None, :]
        mask = (cols < width) & (row < rows)
        active = row < num_actual_tokens
        if HAS_VISIBLE:
            active = active & tl.load(visible_ptr + row * visible_stride, mask=active, other=False).to(tl.int1)
        vals = tl.load(src_ptr + row * s_src_r + cols, mask=mask & active, other=0.0).to(tl.float32)
        gates = tl.load(gate_ptr + row * s_gate_r + cols, mask=mask & active, other=0.0).to(tl.float32)
        tl.store(output_ptr + row * s_out_r + cols, tl.where(active, vals * tl.sigmoid(gates), 0.0), mask=mask)
    else:
        row = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]).to(tl.int64)
        active = row < num_actual_tokens
        if HAS_VISIBLE:
            active = active & tl.load(visible_ptr + row * visible_stride, mask=active, other=False).to(tl.int1)
        w64 = width.to(tl.int64)
        d64 = head_dim.to(tl.int64)
        for col_base in range(0, width, BLOCK_SIZE):
            cols = (col_base + tl.arange(0, BLOCK_SIZE))[None, :].to(tl.int64)
            mask = (cols < w64) & (row < rows)
            safe_c = tl.minimum(cols, w64 - 1)
            h = safe_c // d64
            d = safe_c - h * d64
            src_offs = row * s_src_r + h * s_src_h + d * s_src_d
            gate_offs = row * s_gate_r + h * s_gate_h + d * s_gate_d
            out_offs = row * s_out_r + h * s_out_h + d * s_out_d
            vals = tl.load(src_ptr + src_offs, mask=mask & active, other=0.0).to(tl.float32)
            gates = tl.load(gate_ptr + gate_offs, mask=mask & active, other=0.0).to(tl.float32)
            tl.store(output_ptr + out_offs, tl.where(active, vals * tl.sigmoid(gates), 0.0), mask=mask)


def _launch_gate_kernel(
    src_3d: torch.Tensor,
    gate_3d: torch.Tensor,
    out_3d: torch.Tensor,
    live_rows: int,
    *,
    flat_vis: torch.Tensor | None = None,
) -> None:
    rows, heads, head_dim = out_3d.shape
    width = heads * head_dim
    src_arg = src_3d if live_rows > 0 else out_3d
    dense_rows = _is_dense_row_3d(out_3d) and _is_dense_row_3d(gate_3d) and _is_dense_row_3d(src_arg)
    flat = (
        flat_vis is None
        and rows >= _PREFILL_MIN_ROWS
        and dense_rows
        and out_3d.stride(0) == width
        and gate_3d.stride(0) == width
        and src_arg.stride(0) == width
    )
    unit_2d = not flat and dense_rows and width <= _MAX_TILE_ELEMENTS
    block_size = (
        _FLAT_BLOCK_ELEMENTS
        if flat
        else (min(_MAX_TILE_ELEMENTS, max(_MIN_TILE_ELEMENTS, triton.next_power_of_2(width))))
    )
    block_rows = (
        min(_MAX_BLOCK_ROWS, max(1, _MAX_TILE_ELEMENTS // block_size))
        if (flat_vis is None and rows >= _PREFILL_MIN_ROWS and unit_2d)
        else 1
    )
    programs = min(triton.cdiv(rows * width, block_size), _vector_cores()) if flat else triton.cdiv(rows, block_rows)
    _qsa_sigmoid_mul_kernel[(programs,)](
        src_arg,
        out_3d,
        gate_3d,
        flat_vis if flat_vis is not None else out_3d,
        *src_arg.stride()[:1],
        *out_3d.stride()[:1],
        *gate_3d.stride()[:1],
        src_arg.stride(1),
        out_3d.stride(1),
        gate_3d.stride(1),
        src_arg.stride(2),
        out_3d.stride(2),
        gate_3d.stride(2),
        flat_vis.stride(0) if flat_vis is not None else 1,
        width,
        head_dim,
        rows,
        live_rows,
        BLOCK_SIZE=block_size,
        BLOCK_ROWS=block_rows,
        FLAT=flat,
        HAS_VISIBLE=flat_vis is not None,
        UNIT_2D=unit_2d,
        num_warps=1 if flat else 8,
    )


def qsa_sigmoid_mul_(output: torch.Tensor, gate: torch.Tensor, num_actual_tokens: int) -> None:
    """Gate leading live rows in place; zero the remaining rows."""
    if output.shape != gate.shape:
        raise ValueError("QSA output and gate must have the same shape")
    rows, width = output.shape
    if output.stride(1) != 1 or gate.stride(1) != 1:
        raise ValueError("QSA output and gate must be contiguous in the last dimension")
    if width > _MAX_TILE_ELEMENTS:
        raise ValueError("QSA gate width must not exceed 8192")
    if rows == 0 or width == 0:
        return
    _launch_gate_kernel(output.unsqueeze(1), gate.unsqueeze(1), output.unsqueeze(1), num_actual_tokens)


def qsa_sigmoid_mul_out(src: torch.Tensor, gate: torch.Tensor, output: torch.Tensor, num_actual_tokens: int) -> None:
    """Gate leading live rows from ``src`` directly into ``output``; zero remaining rows."""
    if output.shape != gate.shape:
        raise ValueError("QSA output and gate must have the same shape")
    rows, width = output.shape
    if rows == 0 or width == 0:
        return
    live = min(max(int(num_actual_tokens), 0), rows)
    if src.shape[0] < live or (live > 0 and src.shape[1] != width):
        raise ValueError("QSA source rows must cover live tokens with matching width")
    src_3d = src[:live].unsqueeze(1) if live > 0 else output.unsqueeze(1)
    _launch_gate_kernel(src_3d, gate.unsqueeze(1), output.unsqueeze(1), live)


def qsa_masked_sigmoid_mul_out(
    src: torch.Tensor, gate: torch.Tensor, visible_mask: torch.Tensor, output: torch.Tensor, num_actual_tokens: int
) -> None:
    """Fuse zero-fill, visibility masking, and output sigmoid gating in one launch."""
    if output.ndim not in (2, 3):
        raise ValueError("QSA output must be 2D [rows, width] or 3D [rows, heads, head_dim]")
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
    out_3d = output.unsqueeze(1) if output.ndim == 2 else output
    _, heads, head_dim = out_3d.shape
    src_3d = _as_3d_rows(src[:live], live, heads, head_dim) if live > 0 else out_3d
    _launch_gate_kernel(src_3d, _as_3d_rows(gate, rows, heads, head_dim), out_3d, live, flat_vis=flat_vis)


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
