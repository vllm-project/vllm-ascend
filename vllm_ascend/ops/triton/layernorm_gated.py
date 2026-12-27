# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/layernorm_gated.py
# Copyright (c) 2024, Tri Dao.
# Based on the Triton LayerNorm tutorial: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
# Forward inference only; output statistics remain group-major.
# mypy: ignore-errors

from typing import Literal, NamedTuple

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import (
    get_ub_size_bytes,
    get_vectorcore_num,
    init_device_properties_triton,
)


class LaunchSpec(NamedTuple):
    impl: Literal["FT_BASE", "FT_PERSIST_HOIST"]
    block_m: int


# Empirical performance caps, independent of the resource estimate below.
# Short workloads favor smaller BASE tiles; HOIST reuses parameters across row tiles.
GROUPED_BASE_BM_CAP = 16
BASE_BM_CAP = 32
HOIST_BM_CAP = 32

# Resource estimates are calibrated against B3 evidence, independently of P.
# P comes from the initialized runtime; it controls workload selection and grid.
# The existing UB getter may supply its compatibility default, not SoC identity.
# Larger reported capacities do not expand the calibrated budget or mode scope.
CALIBRATED_UB_BYTES = 192 * 1024
# Each route's width feasibility follows its estimate; no separate BN whitelist.
# At BN16384 even the lightest BM1 exceeds the budget: BASE 264 / HOIST 328 KiB.

# Effective working-set model in bytes, not exact compiler allocation or a bound:
# F = 4*BM*BN (FP32 matrix), V = 4*BN (parameter vector). Charge C = 2*BM*BN
# if any of X, Z or output uses FP16/BF16, otherwise C = 0.
# Parameter vectors compute in FP32 regardless of their storage dtype; an FP32
# weight must not turn a BF16 activation tile into an FP32-input estimate.
# BASE  = (3+z)*F + (1+z*(1-p))*C + (1+b)*V + R
# HOIST = (5+2*z+b)*F + (1+int(z or b))*C + R
# z/b/p mean gate/bias/normalize-before-gate. Coefficients summarize live stages
# and backend reuse assumptions, calibrated against compile/device evidence.
# HOIST's broadcast parameters are included in F; do not count them again as V.
# R covers unmodeled statistics, alignment and scratch. 8 KiB is an empirical
# reserve, not a measured fixed compiler overhead or a uniquely fitted value.
UB_RESERVE_BYTES = 8 * 1024

# Empirical B3 tuning. Scale BASE tiles with K = ceil(P/4): BM8 improves
# short workloads, BM32 amortizes per-tile overhead. UB may require BM < 8.
BASE_CORE_DIVISOR = 4
_MAX_I32_OFFSET = (1 << 31) - 1


class DispatchConfigError(ValueError):
    """Raised when a selector input is invalid."""


def _is_positive_exact_int(value) -> bool:
    return type(value) is int and value > 0


def _validate_inputs(M, N_group, ngroups, runtime_p, ub_bytes) -> None:
    for name, value in (("M", M), ("N_group", N_group), ("ngroups", ngroups)):
        if not _is_positive_exact_int(value):
            raise DispatchConfigError(f"{name} must be a positive exact int")
    if runtime_p is not None and not _is_positive_exact_int(runtime_p):
        raise DispatchConfigError("runtime_p must be None or a positive exact int")
    if ub_bytes is not None and not _is_positive_exact_int(ub_bytes):
        raise DispatchConfigError("ub_bytes must be None or a positive exact int")


def _ub_cost(bn, element_size, has_gate, has_bias, norm_before_gate, *, hoist):
    """Return fixed and per-row bytes for the linear working-set model."""
    conversion = 0 if element_size == 4 else 2
    gate, bias = int(has_gate), int(has_bias)
    if hoist:
        per_element = 4 * (5 + 2 * gate + bias) + (1 + int(has_gate or has_bias)) * conversion
        return UB_RESERVE_BYTES, bn * per_element
    per_element = 4 * (3 + gate) + (1 + int(has_gate and not norm_before_gate)) * conversion
    return UB_RESERVE_BYTES + (1 + bias) * 4 * bn, bn * per_element


def _select_block_m(bn, element_size, has_gate, has_bias, norm_before_gate, *, hoist):
    """Choose the largest power-of-two BM within the calibrated UB budget.

    Args:
        bn: Column tile, rounded up from the per-group width to a power of two.
        element_size: Modeled activation width (4 only for all-FP32 X/Z/out, else 2).
        has_gate: Whether a gate tensor is present.
        has_bias: Whether a bias tensor is present.
        norm_before_gate: True for normalization followed by gating.
        hoist: Use the HOIST estimate and BM cap if true; otherwise use BASE.

    Returns:
        The largest fitting BM up to the selected cap, or None if even BM1 fails.
    """
    fixed, per_row = _ub_cost(bn, element_size, has_gate, has_bias, norm_before_gate, hoist=hoist)
    rows = (CALIBRATED_UB_BYTES - fixed) // per_row
    if rows < 1:
        return None
    cap = HOIST_BM_CAP if hoist else BASE_BM_CAP
    return min(cap, 1 << (rows.bit_length() - 1))


# With gate before normalization, bias and conversion, both estimates are
# maximal. At BN=1 the cost above the reserve is the cost per column.
# Derive the common full-cap width once (BN <= 128 for this budget).
def _cap_width(hoist, cap):
    fixed, per_row = _ub_cost(1, 2, True, True, False, hoist=hoist)
    return (CALIBRATED_UB_BYTES - UB_RESERVE_BYTES) // (fixed - UB_RESERVE_BYTES + cap * per_row)


_FULL_CAP_WIDTH_LIMIT = min(_cap_width(False, BASE_BM_CAP), _cap_width(True, HOIST_BM_CAP))
_FULL_CAP_BN = 1 << (_FULL_CAP_WIDTH_LIMIT.bit_length() - 1)
# Last padded row <= (M - 1) + (largest tile - 1).
_MAX_PADDED_ROW_EXTRA = max(BASE_BM_CAP, HOIST_BM_CAP) - 2
_BASE8 = LaunchSpec("FT_BASE", 8)
_BASE16 = LaunchSpec("FT_BASE", 16)
_BASE_MAX = LaunchSpec("FT_BASE", BASE_BM_CAP)
_HOIST_MAX = LaunchSpec("FT_PERSIST_HOIST", HOIST_BM_CAP)


def _base_work(M, p):
    scale = (p + BASE_CORE_DIVISOR - 1) // BASE_CORE_DIVISOR
    return _BASE8 if M <= 8 * scale else _BASE16 if M <= 16 * scale else _BASE_MAX  # noqa: SIM300 - M is the row count.


def _exceeds_wave(M, p, base_bm):
    # On B3, packed N128 BASE32 eager submission cost rose above P programs.
    # Compare ceil(M / BASE_BM) to P even when HOIST needs a smaller tile.
    return M > p * base_bm  # noqa: SIM300 - M is the row count.


def _row_limit(M, bn, strides, group_size, ngroups):
    """Largest padded row allowed by statistics and every operand."""
    largest = 0
    for stride in strides:
        if type(stride) is not int or stride < 0:
            return -1
        if stride > largest:
            largest = stride
    room = _MAX_I32_OFFSET - (ngroups - 1) * group_size - (bn - 1)
    if room < 0:
        return -1
    stats = _MAX_I32_OFFSET - (ngroups - 1) * M
    return min(stats, room // largest) if largest else stats


def _last_row(M, bm):
    return ((M + bm - 1) // bm) * bm - 1


def _select_layernorm_launch(
    M,
    N_group,
    ngroups,
    runtime_p,
    *,
    ub_bytes: int | None = None,
    adaptive_eligible: bool = False,
    element_size: int = 2,
    has_gate: bool = True,
    has_bias: bool = False,
    norm_before_gate: bool = True,
    row_strides: tuple[int, ...] | None = None,
) -> LaunchSpec:
    """Qualify modes, estimate each tile independently, then apply one workload rule."""
    _validate_inputs(M, N_group, ngroups, runtime_p, ub_bytes)
    fallback = LaunchSpec("FT_BASE", 64)
    if runtime_p is None or ub_bytes is None or ub_bytes < CALIBRATED_UB_BYTES:
        return fallback
    if type(element_size) is not int or element_size not in (2, 4):
        return fallback

    bn = 1 << (N_group - 1).bit_length()
    if not adaptive_eligible:
        return fallback
    strides = (ngroups * N_group,) * (3 if has_gate else 2) if row_strides is None else row_strides
    if len(strides) != (3 if has_gate else 2):
        raise DispatchConfigError("row strides must describe x, out and the optional gate")

    base_bm = _select_block_m(bn, element_size, has_gate, has_bias, norm_before_gate, hoist=False)
    if base_bm is None:
        return fallback
    # Preserve the original padded-offset eligibility, including for grouped BASE.
    legacy_bm = min(base_bm, GROUPED_BASE_BM_CAP)
    limit = _row_limit(M, bn, strides, N_group, ngroups)
    if _last_row(M, legacy_bm) > limit:
        return fallback
    if ngroups > 1:
        return LaunchSpec("FT_BASE", legacy_bm)

    work_bm = _base_work(M, runtime_p).block_m
    base_bm = min(base_bm, work_bm)
    # A larger tile can overflow int32 in masked rows even when BM16 fits.
    if base_bm > legacy_bm and _last_row(M, base_bm) > limit:
        base_bm = legacy_bm
    if _exceeds_wave(M, runtime_p, base_bm):
        hoist_bm = _select_block_m(bn, element_size, has_gate, has_bias, norm_before_gate, hoist=True)
        if hoist_bm is not None and _last_row(M, hoist_bm) <= limit:
            return LaunchSpec("FT_PERSIST_HOIST", hoist_bm)
    return LaunchSpec("FT_BASE", base_bm)


FLOATS = (torch.float16, torch.bfloat16, torch.float32)
_ACTIVATION_SWISH = 0
_ACTIVATION_SIGMOID = 1


def _activation_id(activation: str) -> int:
    if activation in ("swish", "silu"):
        return _ACTIVATION_SWISH
    if activation == "sigmoid":
        return _ACTIVATION_SIGMOID
    raise ValueError(f"Unsupported activation: {activation}")


@triton.jit
def _layer_norm_fwd_tile(
    x,
    z,
    w,
    b,
    rows,
    row_mask,
    col_mask,
    mean_ptr,
    rstd_ptr,
    group_size,
    eps,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    """Transform one FP32 tile and store statistics at group-adjusted pointers.

    Callers own tensor addressing, parameter loading and tile scheduling. The
    optional gate tile and bias vector are None when their constexpr flag is false.
    """
    if HAS_Z:
        if not NORM_BEFORE_GATE:
            if ACTIVATION == 0:
                x *= z * tl.sigmoid(z)
            else:
                x *= tl.sigmoid(z)

    if not IS_RMS_NORM:
        # Pre-gating may poison padded columns; exclude them from the reduction.
        mean = tl.sum(tl.where(col_mask[None, :], x, 0.0), axis=1) / group_size
        xbar = tl.where(col_mask[None, :], x - mean[:, None], 0.0)
        var = tl.sum(xbar * xbar, axis=1) / group_size
        tl.store(mean_ptr + rows, mean, mask=row_mask)
    else:
        xbar = tl.where(col_mask[None, :], x, 0.0)
        var = tl.sum(xbar * xbar, axis=1) / group_size

    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(rstd_ptr + rows, rstd, mask=row_mask)
    if not IS_RMS_NORM:
        x_hat = (x - mean[:, None]) * rstd[:, None]
    else:
        x_hat = x * rstd[:, None]

    y = x_hat * w[None, :]
    if HAS_BIAS:
        y += b[None, :]
    if HAS_Z and NORM_BEFORE_GATE:
        if ACTIVATION == 0:
            y *= z * tl.sigmoid(z)
        else:
            y *= tl.sigmoid(z)
    return y


@triton.jit
def _gate_row_offsets(rows, tile_id, stride_z_row, stride_z_token, Z_HEADS: tl.constexpr, BLOCK_M: tl.constexpr):
    if Z_HEADS == BLOCK_M:
        return tile_id * stride_z_token + tl.arange(0, BLOCK_M) * stride_z_row
    if Z_HEADS:
        return (rows // Z_HEADS) * stride_z_token + (rows % Z_HEADS) * stride_z_row
    else:
        return rows * stride_z_row


@triton.heuristics({"HAS_BIAS": lambda args: args["B"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["Z"] is not None})
@triton.jit(do_not_specialize=["stride_x_row", "stride_y_row", "stride_z_row", "stride_z_token", "M", "N", "eps"])
def _layer_norm_fwd_1pass_kernel_npu(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Z,  # pointer to the other branch
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    stride_x_row: tl.int64,  # how much to increase the pointer when moving by 1 row
    stride_y_row: tl.int64,
    stride_z_row: tl.int64,
    stride_z_token: tl.int64,
    M,  # number of rows in X
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    ACTIVATION: tl.constexpr,
    Z_HEADS: tl.constexpr,
):
    # Map the program id to the row of X and Y it should compute.
    pid_m = tl.program_id(0)
    group = tl.program_id(1)
    if not IS_RMS_NORM:
        Mean += group * M
    Rstd += group * M
    W += group * N
    if HAS_BIAS:
        B += group * N

    # Compute row indices for this program
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)

    # Mask for valid rows and cols
    row_mask = rows < M
    col_mask = cols < N

    # Load weight once (broadcasted over rows)
    w = tl.load(W + cols, mask=col_mask).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(B + cols, mask=col_mask).to(tl.float32)
    else:
        b = None

    # Load X: shape [BLOCK_M, BLOCK_N]
    x_ptrs = X + rows[:, None] * stride_x_row + cols[None, :] + group * N
    x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)

    # Load Z if needed
    if HAS_Z:
        z_offsets = _gate_row_offsets(rows, pid_m, stride_z_row, stride_z_token, Z_HEADS, BLOCK_M)
        z_ptrs = Z + z_offsets[:, None] + cols[None, :] + group * N
        z = tl.load(z_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)
    else:
        z = None

    y = _layer_norm_fwd_tile(
        x,
        z,
        w,
        b,
        rows,
        row_mask,
        col_mask,
        Mean,
        Rstd,
        N,
        eps,
        HAS_BIAS,
        HAS_Z,
        NORM_BEFORE_GATE,
        IS_RMS_NORM,
        ACTIVATION,
    )

    # Store output
    y_ptrs = Y + rows[:, None] * stride_y_row + cols[None, :] + group * N
    tl.store(y_ptrs, y, mask=row_mask[:, None] & col_mask[None, :])


@triton.heuristics({"HAS_BIAS": lambda args: args["bias_ptr"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["gate_ptr"] is not None})
@triton.jit(
    do_not_specialize=[
        "stride_x_row",
        "stride_y_row",
        "stride_z_row",
        "stride_z_token",
        "num_rows",
        "group_size",
        "eps",
        "num_m_blocks",
    ]
)
def _layer_norm_fwd_persistent_hoist_kernel_npu(
    input_ptr,
    output_ptr,
    weight_ptr,
    bias_ptr,
    gate_ptr,
    mean_ptr,
    rstd_ptr,
    stride_x_row,
    stride_y_row,
    stride_z_row: tl.int64,
    stride_z_token: tl.int64,
    num_rows,
    group_size,
    eps,
    num_m_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    ACTIVATION: tl.constexpr,
    Z_HEADS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < group_size
    w = tl.load(weight_ptr + cols, mask=col_mask).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(bias_ptr + cols, mask=col_mask).to(tl.float32)
    else:
        b = None

    for tile_id in range(pid, num_m_blocks, num_programs):
        rows = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < num_rows
        x_ptrs = input_ptr + rows[:, None] * stride_x_row + cols[None, :]
        x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)
        if HAS_Z:
            z_offsets = _gate_row_offsets(rows, tile_id, stride_z_row, stride_z_token, Z_HEADS, BLOCK_M)
            z_ptrs = gate_ptr + z_offsets[:, None] + cols[None, :]
            z = tl.load(z_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)
        else:
            z = None

        y = _layer_norm_fwd_tile(
            x,
            z,
            w,
            b,
            rows,
            row_mask,
            col_mask,
            mean_ptr,
            rstd_ptr,
            group_size,
            eps,
            HAS_BIAS,
            HAS_Z,
            NORM_BEFORE_GATE,
            IS_RMS_NORM,
            ACTIVATION,
        )
        y_ptrs = output_ptr + rows[:, None] * stride_y_row + cols[None, :]
        tl.store(y_ptrs, y, mask=row_mask[:, None] & col_mask[None, :])


def layer_norm_fwd_npu(
    x,
    weight,
    bias,
    eps,
    z=None,
    out=None,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation: str = "swish",
):
    shape = x.shape
    M, N = shape
    if group_size is None:
        group_size = N
    assert N % group_size == 0
    ngroups = N // group_size

    stride_x, x_last = x.stride()
    assert x_last == 1
    z_heads = stride_z_row = stride_z_token = 0
    if z is not None:
        zs = z.shape
        if len(zs) == 3:
            tokens, z_heads, width = zs
            assert tokens * z_heads == M and width == N
            stride_z_token, stride_z_row, z_last = z.stride()
        else:
            assert zs == shape
            stride_z_row, z_last = z.stride()
        assert z_last == 1
    assert weight.shape == (N,)
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == (N,)
    activation_id = _activation_id(activation)
    runtime_p = None
    ub_bytes = None
    adaptive_eligible = False
    device = x.device
    if device.type == "npu":
        # The shared initializer queries once; initialized workers reuse its cache.
        init_device_properties_triton()
        runtime_p = get_vectorcore_num()
        ub_bytes = get_ub_size_bytes()
        adaptive_eligible = (
            x.dtype in FLOATS
            and (z is None or z.dtype in FLOATS)
            and (out is None or out.dtype in FLOATS)
            and weight.dtype in FLOATS
            and (bias is None or bias.dtype in FLOATS)
        )

    if out is not None:
        assert out.shape == shape
    else:
        out = torch.empty_like(x)
    stride_y, y_last = out.stride()
    assert y_last == 1
    # Skip per-mode sizing when both caps fit. Use the full token stride
    # as a cheap upper bound and retry with the tighter bound below if needed.
    # At this width the BASE feature limit cannot bind for supported dtypes.
    if (
        adaptive_eligible
        and ngroups == 1
        and 0 < N <= _FULL_CAP_BN
        and type(runtime_p) is int
        and runtime_p > 0
        and type(ub_bytes) is int
        and ub_bytes >= CALIBRATED_UB_BYTES
        and type(M) is int
        and M > 0
        and type(group_size) is int
        and min(stride_x, stride_y, stride_z_row, stride_z_token) >= 0
        and (M + _MAX_PADDED_ROW_EXTRA) * max(1, stride_x, stride_y, stride_z_row, stride_z_token)
        <= _MAX_I32_OFFSET - (_FULL_CAP_BN - 1)
    ):
        block_n = triton.next_power_of_2(group_size)
        spec = _base_work(M, runtime_p)
        if _exceeds_wave(M, runtime_p, spec.block_m):
            spec = _HOIST_MAX
    else:
        block_n = min(65536 // x.element_size(), triton.next_power_of_2(group_size))
        row_strides = (stride_x, stride_y)
        if z is not None:
            bound = stride_z_row
            if z_heads:
                # Row t*H+h must cover t*token_stride + h*head_stride.
                bound = max(stride_z_row, triton.cdiv(stride_z_token, z_heads))
                adaptive_eligible = adaptive_eligible and min(stride_z_row, stride_z_token) >= 0
            row_strides += (bound,)
        all_fp32 = x.dtype == torch.float32 and (z is None or z.dtype == torch.float32) and out.dtype == torch.float32
        spec = _select_layernorm_launch(
            M,
            group_size,
            ngroups,
            runtime_p,
            ub_bytes=ub_bytes,
            adaptive_eligible=adaptive_eligible,
            element_size=4 if all_fp32 else 2,
            has_gate=z is not None,
            has_bias=bias is not None,
            norm_before_gate=norm_before_gate,
            row_strides=row_strides,
        )

    mean = torch.empty((ngroups * M,), dtype=torch.float32, device=device) if not is_rms_norm else None
    rstd = torch.empty((ngroups * M,), dtype=torch.float32, device=device)

    # BASE selections retain the upstream feature-dimension guard.
    if spec.impl == "FT_BASE":
        if group_size > block_n:
            raise RuntimeError(
                f"layer_norm_fwd_npu: Feature dim too large, got {group_size}, max supported is {block_n}."
            )
        grid = (triton.cdiv(M, spec.block_m), ngroups)
        _layer_norm_fwd_1pass_kernel_npu[grid](
            x,
            out,
            weight,
            bias,
            z,
            mean,
            rstd,
            stride_x,
            stride_y,
            stride_z_row,
            stride_z_token,
            M,
            group_size,
            eps,
            Z_HEADS=z_heads,
            BLOCK_M=spec.block_m,
            BLOCK_N=block_n,
            NORM_BEFORE_GATE=norm_before_gate,
            IS_RMS_NORM=is_rms_norm,
            ACTIVATION=activation_id,
        )
        return out, mean, rstd

    if spec.impl == "FT_PERSIST_HOIST":
        if ngroups != 1:
            raise DispatchConfigError("FT_PERSIST_HOIST requires ngroups == 1")
        num_m_blocks = triton.cdiv(M, spec.block_m)
        grid = (min(runtime_p, num_m_blocks),)
        _layer_norm_fwd_persistent_hoist_kernel_npu[grid](
            x,
            out,
            weight,
            bias,
            z,
            mean,
            rstd,
            stride_x,
            stride_y,
            stride_z_row,
            stride_z_token,
            M,
            group_size,
            eps,
            num_m_blocks,
            Z_HEADS=z_heads,
            BLOCK_M=spec.block_m,
            BLOCK_N=block_n,
            NORM_BEFORE_GATE=norm_before_gate,
            IS_RMS_NORM=is_rms_norm,
            ACTIVATION=activation_id,
        )
        return out, mean, rstd

    raise DispatchConfigError(f"impl {spec.impl} is unsupported or unmaterialized")
