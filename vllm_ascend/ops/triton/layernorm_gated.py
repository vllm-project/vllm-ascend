# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/layernorm_gated.py
# Copyright (c) 2024, Tri Dao.
# Based on the Triton LayerNorm tutorial: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
# Forward inference only; output statistics remain group-major.
# mypy: ignore-errors

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.layernorm_gated_dispatch import (
    WIDE_FT_MAX_N_GROUP,
    DispatchConfigError,
    WideRmsMode,
    _select_layernorm_launch,
)
from vllm_ascend.ops.triton.triton_utils import get_ub_size_bytes, get_vectorcore_num

_ACTIVATION_SWISH = 0
_ACTIVATION_SIGMOID = 1


def _activation_id(activation: str) -> int:
    if activation in ("swish", "silu"):
        return _ACTIVATION_SWISH
    if activation == "sigmoid":
        return _ACTIVATION_SIGMOID
    raise ValueError(f"Unsupported activation: {activation}")


@triton.heuristics({"HAS_BIAS": lambda args: args["B"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["Z"] is not None})
@triton.jit(do_not_specialize=["stride_x_row", "stride_y_row", "stride_z_row", "M", "N", "eps"])
def _layer_norm_fwd_1pass_kernel_npu(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Z,  # pointer to the other branch
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    stride_x_row,  # how much to increase the pointer when moving by 1 row
    stride_y_row,
    stride_z_row,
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

    # Load X: shape [BLOCK_M, BLOCK_N]
    x_ptrs = X + rows[:, None] * stride_x_row + cols[None, :] + group * N
    x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)

    # Load Z if needed
    if HAS_Z:
        z_ptrs = Z + rows[:, None] * stride_z_row + cols[None, :] + group * N
        z = tl.load(z_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)
        if not NORM_BEFORE_GATE:
            if ACTIVATION == 0:
                x *= z * tl.sigmoid(z)
            else:
                x *= tl.sigmoid(z)

    # Compute statistics per row
    if not IS_RMS_NORM:
        # Masked loads leave invalid columns undefined; exclude them from the mean.
        mean = tl.sum(tl.where(col_mask[None, :], x, 0.0), axis=1) / N  # [BLOCK_M]
        xbar = tl.where(col_mask[None, :], x - mean[:, None], 0.0)
        var = tl.sum(xbar * xbar, axis=1) / N
        tl.store(Mean + rows, mean, mask=row_mask)
    else:
        xbar = tl.where(col_mask[None, :], x, 0.0)
        var = tl.sum(xbar * xbar, axis=1) / N

    rstd = 1.0 / tl.sqrt(var + eps)  # [BLOCK_M]
    tl.store(Rstd + rows, rstd, mask=row_mask)

    # Normalize
    if not IS_RMS_NORM:
        x_hat = (x - mean[:, None]) * rstd[:, None]
    else:
        x_hat = x * rstd[:, None]

    y = x_hat * w[None, :]
    if HAS_BIAS:
        y += b[None, :]

    # Post-gate
    if HAS_Z and NORM_BEFORE_GATE:
        if ACTIVATION == 0:
            y *= z * tl.sigmoid(z)
        else:
            y *= tl.sigmoid(z)

    # Store output
    y_ptrs = Y + rows[:, None] * stride_y_row + cols[None, :] + group * N
    tl.store(y_ptrs, y, mask=row_mask[:, None] & col_mask[None, :])


@triton.heuristics({"HAS_BIAS": lambda args: args["B"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["Z"] is not None})
@triton.jit(
    do_not_specialize=[
        "stride_x_row",
        "stride_y_row",
        "stride_z_row",
        "M",
        "N",
        "eps",
        "num_m_blocks",
    ]
)
def _layer_norm_fwd_persistent_hoist_kernel_npu(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    num_m_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < N
    w = tl.load(W + cols, mask=col_mask).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(B + cols, mask=col_mask).to(tl.float32)

    for tile_id in range(pid, num_m_blocks, num_programs):
        rows = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        x_ptrs = X + rows[:, None] * stride_x_row + cols[None, :]
        x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)
        if HAS_Z:
            z_ptrs = Z + rows[:, None] * stride_z_row + cols[None, :]
            z = tl.load(z_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)
            if not NORM_BEFORE_GATE:
                if ACTIVATION == 0:
                    x *= z * tl.sigmoid(z)
                else:
                    x *= tl.sigmoid(z)

        if not IS_RMS_NORM:
            # Mask after pre-gating so invalid columns cannot affect the mean.
            mean = tl.sum(tl.where(col_mask[None, :], x, 0.0), axis=1) / N
            xbar = tl.where(col_mask[None, :], x - mean[:, None], 0.0)
            var = tl.sum(xbar * xbar, axis=1) / N
            tl.store(Mean + rows, mean, mask=row_mask)
        else:
            xbar = tl.where(col_mask[None, :], x, 0.0)
            var = tl.sum(xbar * xbar, axis=1) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        tl.store(Rstd + rows, rstd, mask=row_mask)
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
        y_ptrs = Y + rows[:, None] * stride_y_row + cols[None, :]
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
    M, N = x.shape
    if group_size is None:
        group_size = N
    assert N % group_size == 0
    ngroups = N // group_size

    assert x.stride(-1) == 1
    if z is not None:
        assert z.stride(-1) == 1
        assert z.shape == (M, N)
    assert weight.shape == (N,)
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == (N,)
    activation_id = _activation_id(activation)
    runtime_p = None
    ub_bytes = None
    wide_rms_mode: WideRmsMode | None = None
    base_eligible = False
    hoist_eligible = False
    caller_out = out is not None
    if ngroups == 1 and getattr(getattr(x, "device", None), "type", None) == "npu":
        # Reuse the worker's existing property initialization contract.
        runtime_p = get_vectorcore_num()
        ub_bytes = get_ub_size_bytes()
        activations_eligible = (
            x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and (z is None or z.dtype == x.dtype)
            and (out is None or out.dtype == x.dtype)
        )
        native_parameters = weight.dtype == x.dtype and (bias is None or bias.dtype == x.dtype)
        fp32_parameters = weight.dtype == torch.float32 and (bias is None or bias.dtype == torch.float32)
        # BASE preserves its existing FP32 scale/bias support independently of
        # activation precision. Keep X/Z/out native; do not cast caller tensors.
        base_eligible = (
            activations_eligible
            and weight.dtype in (x.dtype, torch.float32)
            and (bias is None or bias.dtype in (x.dtype, torch.float32))
        )
        # HOIST has separate qualification: BF16 with FP32 parameters has its
        # own BN128 compile evidence. FP16 mixed parameters and split W/B
        # precisions stay BASE-only pending independent HOIST qualification.
        hoist_eligible = activations_eligible and (native_parameters or (x.dtype == torch.bfloat16 and fp32_parameters))
        if (
            activations_eligible
            and native_parameters
            and group_size <= WIDE_FT_MAX_N_GROUP
            and is_rms_norm
            and activation_id == _ACTIVATION_SWISH
            and bias is None
            and not caller_out
            and z is not None
            and x.stride(0) == z.stride(0) == N
        ):
            if x.dtype == torch.bfloat16 and norm_before_gate:
                wide_rms_mode = "bf16_post_gate"
            elif x.dtype == torch.float16 and not norm_before_gate:
                wide_rms_mode = "fp16_pre_gate"

    if out is not None:
        assert out.shape == x.shape
    else:
        out = torch.empty_like(x)
    assert out.stride(-1) == 1
    # Pass real row strides after output allocation; absent gates have no address.
    row_strides = (x.stride(0), out.stride(0))
    if z is not None:
        row_strides += (z.stride(0),)
    spec = _select_layernorm_launch(
        M,
        group_size,
        ngroups,
        runtime_p,
        ub_bytes=ub_bytes,
        wide_rms_mode=wide_rms_mode,
        base_eligible=base_eligible,
        hoist_eligible=hoist_eligible,
        element_size=x.element_size(),
        has_gate=z is not None,
        has_bias=bias is not None,
        norm_before_gate=norm_before_gate,
        row_strides=row_strides,
    )

    mean = torch.empty((ngroups * M,), dtype=torch.float32, device=x.device) if not is_rms_norm else None
    rstd = torch.empty((ngroups * M,), dtype=torch.float32, device=x.device)

    # BASE selections reuse the upstream kernel and feature-dimension guard.
    if spec.impl == "FT_BASE":
        max_fused_size = 65536 // x.element_size()
        block_n = min(max_fused_size, triton.next_power_of_2(group_size))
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
            x.stride(0),
            out.stride(0),
            z.stride(0) if z is not None else 0,
            M,
            group_size,
            eps,
            BLOCK_M=spec.block_m,
            BLOCK_N=block_n,
            NORM_BEFORE_GATE=norm_before_gate,
            IS_RMS_NORM=is_rms_norm,
            ACTIVATION=activation_id,
        )
        return out, mean, rstd

    block_n = min(65536 // x.element_size(), triton.next_power_of_2(group_size))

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
            x.stride(0),
            out.stride(0),
            z.stride(0) if z is not None else 0,
            M,
            group_size,
            eps,
            num_m_blocks,
            BLOCK_M=spec.block_m,
            BLOCK_N=block_n,
            NORM_BEFORE_GATE=norm_before_gate,
            IS_RMS_NORM=is_rms_norm,
            ACTIVATION=activation_id,
        )
        return out, mean, rstd

    raise DispatchConfigError(f"impl {spec.impl} is unsupported or unmaterialized")
