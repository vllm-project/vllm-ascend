# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Persistent contiguous-slice Triton-Ascend kernels for Qwen4Exp TextGatedResidual.

Pinning per-stream RMSNorm gamma weights once in AIV Unified Buffer per persistent
core program and scanning contiguous row slices eliminates redundant HBM weight
reloads across large prefill chunks (N >= 2048) and medium/large ACLGraph decode
batches (N >= 16) while preserving bitwise FP32/BF16 equivalence with stock hc.py.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

_HC_PERSISTENT_MIN_ROWS = 16
_HC_PERSISTENT_MAX_GROUP_DIM = 2048
_HC_PERSISTENT_DOWN_ROWS_STEP = 16


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _persistent_progs(rows: int) -> int:
    try:
        vcn = int(get_vectorcore_num())
    except AssertionError:
        vcn = 48
    return max(1, min(vcn, int(rows)))


def can_use_hc_persistent_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    hc_count: int,
    injection: torch.Tensor | None = None,
    block_output: torch.Tensor | None = None,
) -> bool:
    if x.device.type != "npu" or x.ndim != 2 or x.stride(1) != 1 or not weight.is_contiguous():
        return False
    rows, dim = int(x.shape[0]), int(x.shape[1])
    if rows < _HC_PERSISTENT_MIN_ROWS or hc_count != 4 or dim % 4 != 0:
        return False
    group_dim = dim // 4
    if group_dim > _HC_PERSISTENT_MAX_GROUP_DIM or not _is_power_of_two(group_dim):
        return False
    if int(weight.numel()) not in (group_dim, dim):
        return False
    if block_output is not None and (
        block_output.device != x.device
        or block_output.ndim != 2
        or tuple(block_output.shape) != (rows, group_dim)
        or block_output.stride(1) != 1
    ):
        return False
    return injection is None or (
        injection.device == x.device
        and injection.ndim == 2
        and tuple(injection.shape) == (rows, 4)
        and injection.stride(1) == 1
    )


def can_use_hc_persistent_down_silu(down: torch.Tensor, lowrank: int, hc_count: int) -> bool:
    if down.device.type != "npu" or down.ndim != 2 or down.stride(1) != 1:
        return False
    return (
        int(down.shape[0]) >= _HC_PERSISTENT_MIN_ROWS
        and _is_power_of_two(lowrank)
        and lowrank <= 512
        and 0 < hc_count <= 16
        and int(down.shape[1]) >= lowrank + hc_count
    )


def can_use_hc_persistent_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> bool:
    if x.device.type != "npu" or x.ndim != 2 or x.shape != gate.shape:
        return False
    if x.stride(1) != 1 or gate.stride(1) != 1:
        return False
    rows, dim = int(x.shape[0]), int(x.shape[1])
    if rows < _HC_PERSISTENT_MIN_ROWS or hc_count != 4 or dim % 4 != 0:
        return False
    group_dim = dim // 4
    return group_dim <= _HC_PERSISTENT_MAX_GROUP_DIM and _is_power_of_two(group_dim)


@triton.jit
def _hc_combine_final_norm_persistent_kernel(
    res_ptr,
    blk_ptr,
    inj_ptr,
    w_ptr,
    comb_ptr,
    norm_ptr,
    rows,
    s_res,
    s_blk,
    s_inj,
    s_comb,
    s_norm,
    GROUP_DIM: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    HAS_INJECTION: tl.constexpr,
    WEIGHT_SHARED: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    per = (rows + NUM_PROGS - 1) // NUM_PROGS
    r_start = pid * per
    r_end = tl.minimum(r_start + per, rows)
    if r_start >= r_end:
        return
    s_idx = tl.arange(0, 4)[:, None]
    c_idx = tl.arange(0, GROUP_DIM)[None, :]
    off2d = s_idx * GROUP_DIM + c_idx
    if WEIGHT_SHARED:
        g2d = 1.0 + tl.load(w_ptr + c_idx).to(tl.float32)
    else:
        g2d = 1.0 + tl.load(w_ptr + off2d).to(tl.float32)
    r = r_start
    while r < r_end:
        blk = tl.load(blk_ptr + r * s_blk + c_idx).to(tl.float32)
        res = tl.load(res_ptr + r * s_res + off2d).to(tl.float32)
        if HAS_INJECTION:
            sc = tl.load(inj_ptr + r * s_inj + s_idx).to(tl.float32)
            merged = (res + blk * sc).to(comb_ptr.dtype.element_ty)
        else:
            merged = (res + blk).to(comb_ptr.dtype.element_ty)
        tl.store(comb_ptr + r * s_comb + off2d, merged)
        vals = merged.to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(vals * vals, axis=1)[:, None] / GROUP_DIM + EPS)
        tl.store(norm_ptr + r * s_norm + off2d, vals * inv_rms * g2d)
        r += 1


@triton.jit
def _grouped_gemma_rmsnorm_persistent_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    rows,
    s_x,
    s_out,
    GROUP_DIM: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    WEIGHT_SHARED: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    per = (rows + NUM_PROGS - 1) // NUM_PROGS
    r_start = pid * per
    r_end = tl.minimum(r_start + per, rows)
    if r_start >= r_end:
        return
    s_idx = tl.arange(0, 4)[:, None]
    c_idx = tl.arange(0, GROUP_DIM)[None, :]
    off2d = s_idx * GROUP_DIM + c_idx
    if WEIGHT_SHARED:
        g2d = 1.0 + tl.load(w_ptr + c_idx).to(tl.float32)
    else:
        g2d = 1.0 + tl.load(w_ptr + off2d).to(tl.float32)
    r = r_start
    while r < r_end:
        vals = tl.load(x_ptr + r * s_x + off2d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(vals * vals, axis=1)[:, None] / GROUP_DIM + EPS)
        tl.store(out_ptr + r * s_out + off2d, vals * inv_rms * g2d)
        r += 1


@triton.jit
def _hc_down_silu_inject_persistent_kernel(
    down_ptr,
    act_ptr,
    inj_ptr,
    rows,
    s_d,
    LOWRANK: tl.constexpr,
    HC_COUNT: tl.constexpr,
    ROWS_STEP: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    HC_BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    total_tiles = (rows + ROWS_STEP - 1) // ROWS_STEP
    t_per = (total_tiles + NUM_PROGS - 1) // NUM_PROGS
    t_start = pid * t_per
    t_end = tl.minimum(t_start + t_per, total_tiles)
    c_lr = tl.arange(0, LOWRANK)
    c_hc = tl.arange(0, HC_BLOCK)
    t = t_start
    while t < t_end:
        r = t * ROWS_STEP + tl.arange(0, ROWS_STEP)
        rmask = r < rows
        d_lr = tl.load(down_ptr + r[:, None] * s_d + c_lr[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        d_lr = d_lr / HC_COUNT
        tl.store(act_ptr + r[:, None] * LOWRANK + c_lr[None, :], d_lr * tl.sigmoid(d_lr), mask=rmask[:, None])
        hmask = rmask[:, None] & (c_hc[None, :] < HC_COUNT)
        d_hc = tl.load(down_ptr + r[:, None] * s_d + (LOWRANK + c_hc[None, :]), mask=hmask, other=0.0).to(tl.float32)
        d_hc = d_hc / HC_COUNT
        tl.store(inj_ptr + r[:, None] * HC_COUNT + c_hc[None, :], 2.0 * tl.sigmoid(d_hc), mask=hmask)
        t += 1


@triton.jit
def _hc_gate_mix_persistent_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    rows,
    s_x,
    s_g,
    s_o,
    GROUP_DIM: tl.constexpr,
    NUM_PROGS: tl.constexpr,
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    per = (rows + NUM_PROGS - 1) // NUM_PROGS
    r_start = pid * per
    r_end = tl.minimum(r_start + per, rows)
    if r_start >= r_end:
        return
    inner = tl.arange(0, GROUP_DIM)
    r = r_start
    while r < r_end:
        acc = tl.zeros([GROUP_DIM], dtype=tl.float32)
        for s in tl.static_range(4):
            off = s * GROUP_DIM + inner
            g = tl.load(gate_ptr + r * s_g + off).to(tl.float32)
            v = tl.load(x_ptr + r * s_x + off).to(tl.float32)
            acc += tl.sigmoid(g) * v
        tl.store(out_ptr + r * s_o + inner, acc / 4.0)
        r += 1


def hc_combine_final_norm_persistent(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, dim = int(residual.shape[0]), int(residual.shape[1])
    group_dim = dim // hc_count
    npg = _persistent_progs(rows)
    combined = residual.new_empty(residual.shape)
    normalized = residual.new_empty(residual.shape)
    _hc_combine_final_norm_persistent_kernel[(npg,)](
        residual,
        block_output,
        residual if injection is None else injection,
        norm_weight,
        combined,
        normalized,
        rows,
        residual.stride(0),
        block_output.stride(0),
        0 if injection is None else injection.stride(0),
        combined.stride(0),
        normalized.stride(0),
        GROUP_DIM=group_dim,
        NUM_PROGS=npg,
        HAS_INJECTION=injection is not None,
        WEIGHT_SHARED=int(norm_weight.numel()) == group_dim,
        EPS=float(eps),
        enable_fp_fusion=False,
    )
    return combined, normalized


def grouped_gemma_rmsnorm_persistent(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    rows, dim = int(x.shape[0]), int(x.shape[1])
    group_dim = dim // num_groups
    npg = _persistent_progs(rows)
    out = x.new_empty(x.shape)
    _grouped_gemma_rmsnorm_persistent_kernel[(npg,)](
        x,
        weight,
        out,
        rows,
        x.stride(0),
        out.stride(0),
        GROUP_DIM=group_dim,
        NUM_PROGS=npg,
        WEIGHT_SHARED=int(weight.numel()) == group_dim,
        EPS=float(eps),
        enable_fp_fusion=False,
    )
    return out


def hc_down_silu_inject_persistent(
    down: torch.Tensor, lowrank: int, hc_count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = int(down.shape[0])
    step = _HC_PERSISTENT_DOWN_ROWS_STEP
    total_tiles = (rows + step - 1) // step
    npg = _persistent_progs(total_tiles)
    act = down.new_empty((rows, lowrank))
    inj = down.new_empty((rows, hc_count))
    _hc_down_silu_inject_persistent_kernel[(npg,)](
        down,
        act,
        inj,
        rows,
        down.stride(0),
        LOWRANK=lowrank,
        HC_COUNT=hc_count,
        ROWS_STEP=step,
        NUM_PROGS=npg,
        HC_BLOCK=max(4, triton.next_power_of_2(hc_count)),
    )
    return act, inj


def hc_gate_mix_persistent(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    rows, dim = int(x.shape[0]), int(x.shape[1])
    group_dim = dim // hc_count
    npg = _persistent_progs(rows)
    out = x.new_empty((rows, group_dim))
    _hc_gate_mix_persistent_kernel[(npg,)](
        x,
        gate,
        out,
        rows,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        GROUP_DIM=group_dim,
        NUM_PROGS=npg,
    )
    return out
