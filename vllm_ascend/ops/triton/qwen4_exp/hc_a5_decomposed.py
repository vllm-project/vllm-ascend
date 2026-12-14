# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Atlas A5 decomposed HyperConnection (TextGatedResidual) Triton operators.

Replaces the 16-AIC/32-AIV-limited CANN TextGatedResidual call on Atlas A5
(28 AIC / 56 AIV) with two full-core ND MatMulV3 projections plus four 1D-DMA
Triton glue kernels:
1. UB-resident-gamma GroupedGemmaRMSNorm (each AIV core owns one HC stream and
   loads its FP32 norm affine once outside the token loop).
2. Fused CombineFinal + UB-resident-gamma GroupedGemmaRMSNorm (eliminates the
   separate combine_final launch on every combine_and_mix boundary).
3. Fused low-rank SiLU(x / HC) and final injection weight 2 * sigmoid(inj / HC).
4. Adaptive 1D-DMA GateMix (BLOCK=512 for small decode batches M <= 16,
   BLOCK=2048 for prefill M > 16).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import vllm.envs as envs
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_MIN_HIDDEN_SIZE = 512
_MAX_HIDDEN_SIZE = 4096
_MAX_LOWRANK = 1024
_MAX_GATE_BLOCK = 2048
_SMALL_BATCH_THRESHOLD = 16


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def supports_a5_decomposed_textgr() -> bool:
    """Return True when the active hardware profile supports decomposed TextGR."""
    return not envs.VLLM_BATCH_INVARIANT and get_current_hardware_profile().supports(
        HardwareCapability.QWEN4EXP_HC_DECOMPOSED_TEXTGR
    )


def supports_a5_decomposed_textgr_dims(
    hc_count: int,
    hidden_size: int,
    lowrank: int,
) -> bool:
    """Return True when static HC dimensions satisfy A5 decomposed kernel bounds."""
    return (
        hc_count > 0
        and _is_power_of_two(hc_count)
        and _MIN_HIDDEN_SIZE <= hidden_size <= _MAX_HIDDEN_SIZE
        and _is_power_of_two(hidden_size)
        and 0 < lowrank <= _MAX_LOWRANK
        and _is_power_of_two(lowrank)
    )


def can_use_a5_decomposed_textgr(
    hidden_states: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
) -> bool:
    """Return True when the A5 full-core decomposed TextGR path is eligible."""
    return (
        supports_a5_decomposed_textgr()
        and supports_a5_decomposed_textgr_dims(hc_count, hidden_size, lowrank)
        and hidden_states.device.type == "npu"
        and hidden_states.ndim == 2
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and hidden_states.shape[-1] == hc_count * hidden_size
    )


def _grid_for_hc(rows: int, hc_count: int) -> tuple[int]:
    init_device_properties_triton()
    num_aiv = max(hc_count, get_vectorcore_num())
    max_per_stream = max(1, num_aiv // hc_count)
    progs_per_stream = min(max_per_stream, max(1, rows))
    return (progs_per_stream * hc_count,)


@triton.jit(do_not_specialize=["M", "stride_x", "stride_y"])
def _grouped_gemma_rmsnorm_ubgamma_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    M,
    EPS: tl.constexpr,
    H: tl.constexpr,
    HC: tl.constexpr,
) -> None:
    """UB-resident gamma 1D-DMA GroupedGemmaRMSNorm."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    stream = pid % HC
    row_start = pid // HC
    row_step = n_progs // HC

    offs = tl.arange(0, H)
    col_offs = stream * H + offs
    w = tl.load(w_ptr + col_offs).to(tl.float32)

    for row in range(row_start, M, row_step):
        r64 = tl.cast(row, tl.int64)
        x = tl.load(x_ptr + r64 * stride_x + col_offs).to(tl.float32)
        rrms = tl.rsqrt(tl.sum(x * x, axis=0) / H + EPS)
        y = x * rrms
        y = y + y * w
        tl.store(y_ptr + r64 * stride_y + col_offs, y.to(y_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["M", "stride_res", "stride_blk", "stride_inj", "stride_out", "stride_xn"])
def _hc_combine_final_norm_ubgamma_kernel(
    res_ptr,
    blk_ptr,
    inj_ptr,
    w_ptr,
    res_out_ptr,
    xn_ptr,
    stride_res,
    stride_blk,
    stride_inj,
    stride_out,
    stride_xn,
    M,
    EPS: tl.constexpr,
    H: tl.constexpr,
    HC: tl.constexpr,
    HAS_INJ: tl.constexpr,
) -> None:
    """Fused combine_final + UB-resident-gamma GroupedGemmaRMSNorm."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    stream = pid % HC
    row_start = pid // HC
    row_step = n_progs // HC

    offs = tl.arange(0, H)
    col_offs = stream * H + offs
    w = tl.load(w_ptr + col_offs).to(tl.float32)

    for row in range(row_start, M, row_step):
        r64 = tl.cast(row, tl.int64)
        res = tl.load(res_ptr + r64 * stride_res + col_offs).to(tl.float32)
        blk = tl.load(blk_ptr + r64 * stride_blk + offs).to(tl.float32)
        if HAS_INJ:
            inj = tl.load(inj_ptr + r64 * stride_inj + stream).to(tl.float32)
            upd = res + inj * blk
        else:
            upd = res + blk
        upd_cast = upd.to(res_out_ptr.dtype.element_ty)
        tl.store(res_out_ptr + r64 * stride_out + col_offs, upd_cast)

        x = upd_cast.to(tl.float32)
        rrms = tl.rsqrt(tl.sum(x * x, axis=0) / H + EPS)
        y = x * rrms
        y = y + y * w
        tl.store(xn_ptr + r64 * stride_xn + col_offs, y.to(xn_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["M", "stride_in", "stride_low", "stride_inj"])
def _hc_silu_and_inj_1d_kernel(
    in_ptr,
    low_out_ptr,
    inj_out_ptr,
    stride_in,
    stride_low,
    stride_inj,
    M,
    R: tl.constexpr,
    HC: tl.constexpr,
    HAS_INJ: tl.constexpr,
) -> None:
    """Fused low-rank SiLU(x / HC) and final injection 2 * sigmoid(inj / HC)."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    r_offs = tl.arange(0, R)
    h_offs = tl.arange(0, HC)
    inv_hc = 1.0 / HC
    for row in range(pid, M, n_progs):
        r64 = tl.cast(row, tl.int64)
        x = tl.load(in_ptr + r64 * stride_in + r_offs).to(tl.float32) * inv_hc
        y = x * tl.sigmoid(x)
        tl.store(low_out_ptr + r64 * stride_low + r_offs, y.to(low_out_ptr.dtype.element_ty))
        if HAS_INJ:
            inj = tl.load(in_ptr + r64 * stride_in + R + h_offs).to(tl.float32) * inv_hc
            inj_w = 2.0 * tl.sigmoid(inj)
            tl.store(inj_out_ptr + r64 * stride_inj + h_offs, inj_w.to(inj_out_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["M", "stride_x", "stride_g", "stride_o"])
def _hc_gate_mix_1d_kernel(
    xn_ptr,
    gate_ptr,
    out_ptr,
    stride_x,
    stride_g,
    stride_o,
    M,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    """1D-DMA gated residual stream reduction across HC streams."""
    tiles_per_row = H // BLOCK
    total_tiles = M * tiles_per_row
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    offs_b = tl.arange(0, BLOCK)
    inv_hc = 1.0 / HC
    for t_id in range(pid, total_tiles, n_progs):
        row = (t_id // tiles_per_row).to(tl.int64)
        tile = t_id % tiles_per_row
        h_offs = tile * BLOCK + offs_b
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for s in tl.static_range(HC):
            col = s * H + h_offs
            g = tl.load(gate_ptr + row * stride_g + col).to(tl.float32)
            x = tl.load(xn_ptr + row * stride_x + col).to(tl.float32)
            acc += tl.sigmoid(g) * x
        acc = acc * inv_hc
        tl.store(out_ptr + row * stride_o + h_offs, acc.to(out_ptr.dtype.element_ty))


def _validate_hc_hidden_dims(tensor: torch.Tensor, hc_count: int, name: str) -> tuple[int, int, int]:
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be a 2D tensor, got ndim={tensor.ndim}")
    if hc_count <= 0 or not _is_power_of_two(hc_count):
        raise ValueError(f"hc_count must be a positive power of two, got {hc_count}")
    rows, dim = tensor.shape
    if dim % hc_count != 0:
        raise ValueError(f"{name} width {dim} must be divisible by hc_count={hc_count}")
    h = dim // hc_count
    if not (_MIN_HIDDEN_SIZE <= h <= _MAX_HIDDEN_SIZE and _is_power_of_two(h)):
        raise ValueError(
            f"{name} per-stream hidden size must be a power of two in [{_MIN_HIDDEN_SIZE}, {_MAX_HIDDEN_SIZE}], got {h}"
        )
    return rows, dim, h


def _a5_grouped_gemma_rmsnorm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int,
) -> torch.Tensor:
    rows, dim, h = _validate_hc_hidden_dims(x, hc_count, "x")
    if gamma.ndim != 1 or gamma.numel() != dim:
        raise ValueError(f"gamma must be 1D with {dim} elements, got shape {tuple(gamma.shape)}")
    if x.stride(1) != 1:
        x = x.contiguous()
    if gamma.stride(0) != 1:
        gamma = gamma.contiguous()
    xn = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if rows == 0:
        return xn
    _grouped_gemma_rmsnorm_ubgamma_kernel[_grid_for_hc(rows, hc_count)](
        x,
        gamma,
        xn,
        x.stride(0),
        xn.stride(0),
        rows,
        EPS=eps,
        H=h,
        HC=hc_count,
    )
    return xn


def _a5_grouped_gemma_rmsnorm_fake(
    x: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int,
) -> torch.Tensor:
    del gamma, eps, hc_count
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


def _a5_combine_final_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    prev_injection: torch.Tensor | None,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, dim, h = _validate_hc_hidden_dims(residual, hc_count, "residual")
    if block_output.ndim != 2 or block_output.shape != (rows, h):
        raise ValueError(f"block_output must have shape {(rows, h)}, got {tuple(block_output.shape)}")
    if prev_injection is not None and (prev_injection.ndim != 2 or prev_injection.shape != (rows, hc_count)):
        raise ValueError(f"prev_injection must have shape {(rows, hc_count)}, got {tuple(prev_injection.shape)}")
    if gamma.ndim != 1 or gamma.numel() != dim:
        raise ValueError(f"gamma must be 1D with {dim} elements, got shape {tuple(gamma.shape)}")
    if residual.stride(1) != 1:
        residual = residual.contiguous()
    if block_output.stride(1) != 1:
        block_output = block_output.contiguous()
    if prev_injection is not None and prev_injection.stride(1) != 1:
        prev_injection = prev_injection.contiguous()
    if gamma.stride(0) != 1:
        gamma = gamma.contiguous()
    res_out = torch.empty(residual.shape, dtype=residual.dtype, device=residual.device)
    xn = torch.empty(residual.shape, dtype=residual.dtype, device=residual.device)
    if rows == 0:
        return res_out, xn
    has_inj = prev_injection is not None
    inj_arg = prev_injection if prev_injection is not None else residual
    inj_stride = prev_injection.stride(0) if prev_injection is not None else residual.stride(0)
    _hc_combine_final_norm_ubgamma_kernel[_grid_for_hc(rows, hc_count)](
        residual,
        block_output,
        inj_arg,
        gamma,
        res_out,
        xn,
        residual.stride(0),
        block_output.stride(0),
        inj_stride,
        res_out.stride(0),
        xn.stride(0),
        rows,
        EPS=eps,
        H=h,
        HC=hc_count,
        HAS_INJ=has_inj,
    )
    return res_out, xn


def _a5_combine_final_norm_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    prev_injection: torch.Tensor | None,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del block_output, prev_injection, gamma, eps, hc_count
    return (
        torch.empty(residual.shape, dtype=residual.dtype, device=residual.device),
        torch.empty(residual.shape, dtype=residual.dtype, device=residual.device),
    )


def _a5_silu_and_inj(
    down_out: torch.Tensor,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if down_out.ndim != 2:
        raise ValueError(f"down_out must be a 2D tensor, got ndim={down_out.ndim}")
    if hc_count <= 0 or not _is_power_of_two(hc_count):
        raise ValueError(f"hc_count must be a positive power of two, got {hc_count}")
    if not (0 < lowrank <= _MAX_LOWRANK and _is_power_of_two(lowrank)):
        raise ValueError(f"lowrank must be a power of two in (0, {_MAX_LOWRANK}], got {lowrank}")
    min_width = lowrank + hc_count if use_combine else lowrank
    if down_out.shape[1] < min_width:
        raise ValueError(f"down_out width {down_out.shape[1]} must be at least {min_width}")
    if down_out.stride(1) != 1:
        down_out = down_out.contiguous()
    rows = down_out.shape[0]
    low = torch.empty((rows, lowrank), dtype=down_out.dtype, device=down_out.device)
    inj_rows = rows if use_combine else 0
    inj = torch.empty((inj_rows, hc_count), dtype=down_out.dtype, device=down_out.device)
    if rows == 0:
        return low, inj
    init_device_properties_triton()
    num_aiv = max(1, get_vectorcore_num())
    inj_arg = inj if use_combine else low
    inj_stride = inj.stride(0) if use_combine else low.stride(0)
    _hc_silu_and_inj_1d_kernel[(min(num_aiv, rows),)](
        down_out,
        low,
        inj_arg,
        down_out.stride(0),
        low.stride(0),
        inj_stride,
        rows,
        R=lowrank,
        HC=hc_count,
        HAS_INJ=use_combine,
    )
    return low, inj


def _a5_silu_and_inj_fake(
    down_out: torch.Tensor,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = down_out.shape[0]
    inj_rows = rows if use_combine else 0
    return (
        torch.empty((rows, lowrank), dtype=down_out.dtype, device=down_out.device),
        torch.empty((inj_rows, hc_count), dtype=down_out.dtype, device=down_out.device),
    )


def _a5_gate_mix(
    xn: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    rows, _dim, h = _validate_hc_hidden_dims(xn, hc_count, "xn")
    if gate.shape != xn.shape:
        raise ValueError(f"gate shape {tuple(gate.shape)} must match xn shape {tuple(xn.shape)}")
    if xn.stride(1) != 1:
        xn = xn.contiguous()
    if gate.stride(1) != 1:
        gate = gate.contiguous()
    out = torch.empty((rows, h), dtype=xn.dtype, device=xn.device)
    if rows == 0:
        return out
    init_device_properties_triton()
    num_aiv = max(1, get_vectorcore_num())
    block = 512 if rows <= _SMALL_BATCH_THRESHOLD else min(h, _MAX_GATE_BLOCK)
    tiles = rows * (h // block)
    _hc_gate_mix_1d_kernel[(min(num_aiv, tiles),)](
        xn,
        gate,
        out,
        xn.stride(0),
        gate.stride(0),
        out.stride(0),
        rows,
        H=h,
        HC=hc_count,
        BLOCK=block,
    )
    return out


def _a5_gate_mix_fake(
    xn: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    del gate
    return torch.empty((xn.shape[0], xn.shape[1] // hc_count), dtype=xn.dtype, device=xn.device)


direct_register_custom_op(
    op_name="qwen4_exp_a5_grouped_gemma_rmsnorm",
    op_func=_a5_grouped_gemma_rmsnorm,
    mutates_args=[],
    fake_impl=_a5_grouped_gemma_rmsnorm_fake,
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="qwen4_exp_a5_combine_final_norm",
    op_func=_a5_combine_final_norm,
    mutates_args=[],
    fake_impl=_a5_combine_final_norm_fake,
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="qwen4_exp_a5_silu_and_inj",
    op_func=_a5_silu_and_inj,
    mutates_args=[],
    fake_impl=_a5_silu_and_inj_fake,
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="qwen4_exp_a5_gate_mix",
    op_func=_a5_gate_mix,
    mutates_args=[],
    fake_impl=_a5_gate_mix_fake,
    dispatch_key="PrivateUse1",
)


def _run_decomposed_projections(
    xn: torch.Tensor,
    w_down_merged: torch.Tensor,
    w_up: torch.Tensor,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    down_out = F.linear(xn, w_down_merged)
    low, inj = torch.ops.vllm.qwen4_exp_a5_silu_and_inj(down_out, lowrank, hc_count, use_combine)
    gate = F.linear(low, w_up)
    mixed = torch.ops.vllm.qwen4_exp_a5_gate_mix(xn, gate, hc_count)
    return mixed, (inj if use_combine else None)


def a5_decomposed_hc_mix(
    hidden_states: torch.Tensor,
    w_down_merged: torch.Tensor,
    w_up: torch.Tensor,
    gamma: torch.Tensor,
    lowrank: int,
    hc_count: int,
    eps: float,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run full-28-AIC MatMulV3 + 1D-DMA Triton HyperConnection mix on Atlas A5."""
    xn = torch.ops.vllm.qwen4_exp_a5_grouped_gemma_rmsnorm(hidden_states, gamma, eps, hc_count)
    mixed, injection = _run_decomposed_projections(xn, w_down_merged, w_up, lowrank, hc_count, use_combine)
    return hidden_states, mixed, injection


def a5_decomposed_hc_combine_and_mix(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor | None,
    w_down_merged: torch.Tensor,
    w_up: torch.Tensor,
    gamma: torch.Tensor,
    lowrank: int,
    hc_count: int,
    eps: float,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run fused combine_final + norm + full-28-AIC MatMulV3 + 1D-DMA GateMix on Atlas A5."""
    updated_hidden, xn = torch.ops.vllm.qwen4_exp_a5_combine_final_norm(
        hidden_states,
        prev_block_output,
        prev_injection,
        gamma,
        eps,
        hc_count,
    )
    mixed, injection = _run_decomposed_projections(xn, w_down_merged, w_up, lowrank, hc_count, use_combine)
    return updated_hidden, mixed, injection
