# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Inkling 2 softcapped SwiGLU activation with optional INT8 quantization.

Computes, per token row ``r`` and output column ``c in [0, N)`` in FP32::

    gate = x[r, c]
    up = x[r, N + c]
    y[r, c] = gate_cap * tanh(gate / gate_cap) * sigmoid(gate) * up_cap * tanh(up / up_cap) * gamma[r]

When ``need_quant=True``, fuses symmetric per-token INT8 quantization
(``scale[r] = max(max_c |y[r, c]| / 127, 1e-12)``, ``q[r, c] = round(y[r, c] / scale[r])``
clamped to ``[-127, 127]``) in the same unified-buffer pass without writing an
intermediate floating-point activation tensor to HBM.

Launch pattern: persistent 1D grid of size ``min(num_rows, num_vectorcore)``
with ``multibuffer=True``, partitioning rows into contiguous per-core blocks
(matching ``swiglu_quant.py`` and ``swiglustep.py``).
"""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_MAX_SINGLE_PASS_QUANT_COLS = 2048
_QUANT_SCALE_MIN = 1e-12
# In FP32, sigmoid(+-40) saturates identically to 1.0 / 0.0 (exp(-40) < 2^-57),
# preventing intermediate exp overflow on extreme inputs without changing values.
_TANH_SIGMOID_CLAMP = 40.0

if HAS_TRITON:

    @triton.jit
    def _eval_softcapped_swiglu(
        gate,
        up,
        gamma,
        GATE_CAP: tl.constexpr,
        UP_CAP: tl.constexpr,
        CLAMP_VAL: tl.constexpr,
    ):
        inv_gate_cap: tl.constexpr = 1.0 / GATE_CAP
        inv_up_cap: tl.constexpr = 1.0 / UP_CAP
        zg = tl.maximum(tl.minimum(2.0 * (gate * inv_gate_cap), CLAMP_VAL), -CLAMP_VAL)
        zu = tl.maximum(tl.minimum(2.0 * (up * inv_up_cap), CLAMP_VAL), -CLAMP_VAL)
        gate_clamped = tl.maximum(tl.minimum(gate, CLAMP_VAL), -CLAMP_VAL)
        tanh_g = 2.0 * tl.sigmoid(zg) - 1.0
        tanh_u = 2.0 * tl.sigmoid(zu) - 1.0
        return (GATE_CAP * tanh_g * tl.sigmoid(gate_clamped)) * (UP_CAP * tanh_u) * gamma

    @triton.jit(do_not_specialize=["num_rows", "intermediate_size", "stride_in", "stride_out"])
    def _inkling2_softcapped_swiglu_kernel(
        input_ptr,
        gamma_ptr,
        output_ptr,
        num_rows,
        intermediate_size,
        stride_in,
        stride_out,
        GATE_CAP: tl.constexpr,
        UP_CAP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        CLAMP_VAL: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        rows_per_prog = tl.cdiv(num_rows, num_progs)
        row_begin = pid * rows_per_prog
        if row_begin >= num_rows:
            return
        row_end = tl.minimum(row_begin + rows_per_prog, num_rows)

        si = tl.cast(stride_in, tl.int64)
        so = tl.cast(stride_out, tl.int64)
        col_split = tl.cast(intermediate_size, tl.int64)
        cols_local = tl.arange(0, BLOCK_N)

        for r in range(row_begin, row_end):
            r64 = tl.cast(r, tl.int64)
            gamma = tl.load(gamma_ptr + r64).to(tl.float32)
            in_gate_base = input_ptr + r64 * si
            in_up_base = in_gate_base + col_split
            out_base = output_ptr + r64 * so
            for c0 in range(0, intermediate_size, BLOCK_N):
                c = c0 + cols_local
                mask = c < intermediate_size
                gate = tl.load(in_gate_base + c, mask=mask, other=0.0).to(tl.float32)
                up = tl.load(in_up_base + c, mask=mask, other=0.0).to(tl.float32)
                val = _eval_softcapped_swiglu(gate, up, gamma, GATE_CAP, UP_CAP, CLAMP_VAL)
                tl.store(out_base + c, val.to(output_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["num_rows", "intermediate_size", "stride_in", "stride_out"])
    def _inkling2_softcapped_swiglu_quant_kernel(
        input_ptr,
        gamma_ptr,
        output_ptr,
        scale_ptr,
        num_rows,
        intermediate_size,
        stride_in,
        stride_out,
        GATE_CAP: tl.constexpr,
        UP_CAP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        CLAMP_VAL: tl.constexpr,
        SCALE_MIN: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        rows_per_prog = tl.cdiv(num_rows, num_progs)
        row_begin = pid * rows_per_prog
        if row_begin >= num_rows:
            return
        row_end = tl.minimum(row_begin + rows_per_prog, num_rows)

        si = tl.cast(stride_in, tl.int64)
        so = tl.cast(stride_out, tl.int64)
        col_split = tl.cast(intermediate_size, tl.int64)
        c = tl.arange(0, BLOCK_N)
        mask = c < intermediate_size

        for r in range(row_begin, row_end):
            r64 = tl.cast(r, tl.int64)
            gamma = tl.load(gamma_ptr + r64).to(tl.float32)
            in_gate_base = input_ptr + r64 * si
            in_up_base = in_gate_base + col_split
            gate = tl.load(in_gate_base + c, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(in_up_base + c, mask=mask, other=0.0).to(tl.float32)
            val = _eval_softcapped_swiglu(gate, up, gamma, GATE_CAP, UP_CAP, CLAMP_VAL)
            val = tl.where(mask, val, 0.0)

            row_max = tl.max(tl.abs(val), axis=0).to(tl.float32)
            scale = tl.maximum(row_max / 127.0, SCALE_MIN)
            tl.store(scale_ptr + r64, scale)

            q_f = val / scale
            q_rnd = tl.where(q_f >= 0.0, tl.floor(q_f + 0.5), -tl.floor(-q_f + 0.5))
            q_i8 = tl.maximum(tl.minimum(q_rnd, 127.0), -127.0).to(tl.int8)
            tl.store(output_ptr + r64 * so + c, q_i8, mask=mask)


def _inkling2_softcapped_swiglu_torch(
    x: torch.Tensor,
    gamma: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    *,
    need_quant: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    gate, up = x.float().chunk(2, dim=-1)
    value = gate_cap * (gate / gate_cap).tanh() * gate.sigmoid()
    value = value * up_cap * (up / up_cap).tanh() * gamma.float().unsqueeze(-1)
    if not need_quant:
        return value.to(x.dtype), None
    scale = (value.abs().amax(dim=-1) / 127.0).clamp(min=_QUANT_SCALE_MIN)
    q_f = value / scale.unsqueeze(-1)
    q_rnd = torch.where(q_f >= 0.0, torch.floor(q_f + 0.5), -torch.floor(-q_f + 0.5))
    return q_rnd.clamp(-127.0, 127.0).to(torch.int8), scale


def inkling2_softcapped_swiglu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    *,
    need_quant: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused Inkling 2 softcapped SwiGLU activation with optional INT8 quantization.

    Args:
        x: Concatenated gate/up activations of shape ``[num_rows, 2 * N]``.
        gamma: Per-row routing weights of shape ``[num_rows]``.
        gate_cap: Positive softcap bound for the gate projection.
        up_cap: Positive softcap bound for the up projection.
        need_quant: If ``True``, fuse symmetric per-token INT8 quantization and
            return ``(int8_output, fp32_scale)``; otherwise return ``(output, None)``.

    Returns:
        Tuple ``(output, scale)`` where ``output`` has shape ``[num_rows, N]``
        (``torch.int8`` if ``need_quant`` else ``x.dtype``) and ``scale`` is
        ``torch.float32`` of shape ``[num_rows]`` if ``need_quant`` else ``None``.
    """
    if x.ndim != 2 or x.shape[1] % 2 != 0:
        raise ValueError(f"inkling2_softcapped_swiglu: expected 2D x with even last dim, got {tuple(x.shape)}")
    if gamma.ndim != 1 or gamma.shape[0] != x.shape[0]:
        raise ValueError(
            f"inkling2_softcapped_swiglu: expected 1D gamma of length {x.shape[0]}, got {tuple(gamma.shape)}"
        )
    if gamma.device != x.device:
        raise ValueError(
            f"inkling2_softcapped_swiglu: x and gamma must be on the same device, got {x.device} and {gamma.device}"
        )
    if gate_cap <= 0.0 or up_cap <= 0.0:
        raise ValueError(f"inkling2_softcapped_swiglu: caps must be positive, got gate_cap={gate_cap}, up_cap={up_cap}")

    num_rows, total_cols = x.shape
    intermediate_size = total_cols // 2
    if num_rows == 0 or intermediate_size == 0:
        out_dtype = torch.int8 if need_quant else x.dtype
        out = torch.empty((num_rows, intermediate_size), dtype=out_dtype, device=x.device)
        scale = torch.full((num_rows,), _QUANT_SCALE_MIN, dtype=torch.float32, device=x.device) if need_quant else None
        return out, scale

    use_triton = (
        HAS_TRITON
        and x.device.type == "npu"
        and x.dtype in (torch.bfloat16, torch.float16)
        and gamma.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and (not need_quant or intermediate_size <= _MAX_SINGLE_PASS_QUANT_COLS)
    )
    if not use_triton:
        return _inkling2_softcapped_swiglu_torch(x, gamma, gate_cap, up_cap, need_quant=need_quant)

    x_c = x.contiguous()
    gamma_c = gamma.contiguous()
    init_device_properties_triton()
    num_vectorcore = get_vectorcore_num()
    grid_size = min(num_rows, num_vectorcore)

    if need_quant:
        block_n = max(32, 1 << (intermediate_size - 1).bit_length())
        i_pad = ((intermediate_size + 31) // 32) * 32 if num_rows > 1 else intermediate_size
        out_buf = torch.empty((num_rows, i_pad), dtype=torch.int8, device=x.device)
        scale_buf = torch.empty((num_rows,), dtype=torch.float32, device=x.device)
        _inkling2_softcapped_swiglu_quant_kernel[(grid_size,)](
            x_c,
            gamma_c,
            out_buf,
            scale_buf,
            num_rows,
            intermediate_size,
            x_c.stride(0),
            out_buf.stride(0),
            GATE_CAP=float(gate_cap),
            UP_CAP=float(up_cap),
            BLOCK_N=block_n,
            CLAMP_VAL=_TANH_SIGMOID_CLAMP,
            SCALE_MIN=_QUANT_SCALE_MIN,
            multibuffer=True,
        )
        out = out_buf[:, :intermediate_size].contiguous() if i_pad != intermediate_size else out_buf
        return out, scale_buf

    block_n = min(_MAX_SINGLE_PASS_QUANT_COLS, max(32, 1 << (intermediate_size - 1).bit_length()))
    align_elems = 32 // x_c.element_size()
    i_pad = ((intermediate_size + align_elems - 1) // align_elems) * align_elems if num_rows > 1 else intermediate_size
    out_buf = torch.empty((num_rows, i_pad), dtype=x_c.dtype, device=x.device)
    _inkling2_softcapped_swiglu_kernel[(grid_size,)](
        x_c,
        gamma_c,
        out_buf,
        num_rows,
        intermediate_size,
        x_c.stride(0),
        out_buf.stride(0),
        GATE_CAP=float(gate_cap),
        UP_CAP=float(up_cap),
        BLOCK_N=block_n,
        CLAMP_VAL=_TANH_SIGMOID_CLAMP,
        multibuffer=True,
    )
    out = out_buf[:, :intermediate_size].contiguous() if i_pad != intermediate_size else out_buf
    return out, None
