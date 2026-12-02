# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/layernorm_gated.py
# Copyright (c) 2024, Tri Dao.
# Based on the Triton LayerNorm tutorial: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
# For the backward pass, we keep weight_grad and bias_grad in registers and accumulate.
# This backward pass is faster for dimensions up to 8k, but after that it's much slower due to register spilling.
# The models we train have hidden dim up to 8k anyway (e.g. Llama 70B), so this is fine.
# mypy: ignore-errors

import torch
from vllm.triton_utils import tl, triton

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
@triton.jit(do_not_specialize=["stride_x_row", "stride_y_row", "stride_z_row", "stride_z_token", "M", "N", "eps"])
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
    stride_z_token,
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

    # Load X: shape [BLOCK_M, BLOCK_N]
    x_ptrs = X + rows[:, None] * stride_x_row + cols[None, :] + group * N
    x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)

    # Load Z if needed
    if HAS_Z:
        if Z_HEADS:
            z_offsets = (rows // Z_HEADS) * stride_z_token + (rows % Z_HEADS) * stride_z_row
        else:
            z_offsets = rows * stride_z_row
        z_ptrs = Z + z_offsets[:, None] + cols[None, :] + group * N
        z = tl.load(z_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)
        if not NORM_BEFORE_GATE:
            if ACTIVATION == 0:
                x *= z * tl.sigmoid(z)
            else:
                x *= tl.sigmoid(z)

    # Compute statistics per row
    if not IS_RMS_NORM:
        mean = tl.sum(x, axis=1) / N  # [BLOCK_M]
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


@triton.jit(
    do_not_specialize=[
        "stride_x_token",
        "stride_x_head",
        "stride_z_token",
        "stride_z_head",
        "stride_y_token",
        "stride_y_head",
        "output_tokens",
        "eps",
    ]
)
def _gdn_layer_norm_scatter_kernel(
    X,
    Y,
    W,
    Z,
    indices,
    valid,
    stride_x_token,
    stride_x_head,
    stride_z_token,
    stride_z_head,
    stride_y_token,
    stride_y_head,
    output_tokens,
    eps,
    HEADS: tl.constexpr,
    N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    """Apply gated RMSNorm while writing PCP scatter-ordered token rows."""
    # One program owns one destination token and all of its value heads. This
    # loads the permutation metadata once and keeps all source reads within one
    # contiguous token instead of mixing unrelated scattered rows in a tile.
    dst_token = tl.program_id(0)
    head = tl.arange(0, BLOCK_H)
    cols = tl.arange(0, BLOCK_N)
    token_in_range = dst_token < output_tokens
    token_valid = tl.load(valid + dst_token, mask=token_in_range, other=0).to(tl.int1)
    src_token = tl.load(indices + dst_token, mask=token_in_range, other=0)
    value_mask = token_valid & (head[:, None] < HEADS) & (cols[None, :] < N)

    x_ptrs = X + src_token[:, None] * stride_x_token + head[:, None] * stride_x_head + cols[None, :]
    z_ptrs = Z + src_token[:, None] * stride_z_token + head[:, None] * stride_z_head + cols[None, :]
    x = tl.load(x_ptrs, mask=value_mask, other=0.0).to(tl.float32)
    z = tl.load(z_ptrs, mask=value_mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)

    xbar = tl.where(cols[None, :] < N, x, 0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(xbar * xbar, axis=1) / N + eps)
    y = x * rstd[:, None] * w[None, :]
    if ACTIVATION == 0:
        y *= z * tl.sigmoid(z)
    else:
        y *= tl.sigmoid(z)
    y = tl.where(token_valid, y, 0.0)

    y_ptrs = Y + dst_token[:, None] * stride_y_token + head[:, None] * stride_y_head + cols[None, :]
    tl.store(y_ptrs, y, mask=token_in_range & (head[:, None] < HEADS) & (cols[None, :] < N))


def gdn_layer_norm_scatter_npu(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    indices: torch.Tensor,
    valid: torch.Tensor,
    *,
    activation: str = "swish",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused GDN gated RMSNorm and logical-to-PCP row permutation."""
    if x.ndim != 3 or z.ndim != 3:
        raise ValueError("GDN norm-scatter expects [tokens, heads, dim] inputs")
    if x.shape[1:] != z.shape[1:]:
        raise ValueError("GDN norm-scatter input and gate head shapes must match")
    if indices.ndim != 1 or valid.ndim != 1 or indices.shape != valid.shape:
        raise ValueError("GDN norm-scatter metadata must be equal-length vectors")
    if x.stride(-1) != 1 or z.stride(-1) != 1:
        raise ValueError("GDN norm-scatter feature dimensions must be contiguous")
    if weight.shape != (x.shape[-1],) or weight.stride(-1) != 1:
        raise ValueError("GDN norm-scatter weight must match the head dimension")
    output_shape = (indices.numel(), x.shape[1], x.shape[2])
    if out is None:
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    elif out.shape != output_shape or out.dtype != x.dtype or out.device != x.device or not out.is_contiguous():
        raise ValueError("GDN norm-scatter output must be contiguous and match the physical scatter shape")
    if out.numel() == 0:
        return out

    block_h = triton.next_power_of_2(x.shape[1])
    block_n = triton.next_power_of_2(x.shape[-1])
    grid = (indices.numel(),)
    _gdn_layer_norm_scatter_kernel[grid](
        x,
        out,
        weight,
        z,
        indices,
        valid,
        x.stride(0),
        x.stride(1),
        z.stride(0),
        z.stride(1),
        out.stride(0),
        out.stride(1),
        indices.numel(),
        eps,
        HEADS=x.shape[1],
        N=x.shape[2],
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        ACTIVATION=_activation_id(activation),
    )
    return out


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
        assert z.shape == (M, N) or (z.ndim == 3 and z.shape[0] * z.shape[1] == M and z.shape[2] == N)
    assert weight.shape == (N,)
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == (N,)
    # allocate output
    if out is not None:
        assert out.shape == x.shape
    else:
        out = torch.empty_like(x)
    assert out.stride(-1) == 1
    mean = torch.empty((ngroups * M,), dtype=torch.float32, device=x.device) if not is_rms_norm else None
    rstd = torch.empty((ngroups * M,), dtype=torch.float32, device=x.device)

    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(group_size))
    if group_size > BLOCK_N:
        raise RuntimeError(f"layer_norm_fwd_npu: Feature dim too large, got {group_size}, max supported is {BLOCK_N}.")

    # Choose BLOCK_M: e.g., 16, 32, 64 — depends on NPU vector core capacity
    BLOCK_M = 64  # Tune this based on your NPU's register/shared memory

    # Now grid is (num blocks over M, num groups)
    grid = (triton.cdiv(M, BLOCK_M), ngroups)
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
        z.stride(-2) if z is not None else 0,
        z.stride(0) if z is not None and z.ndim == 3 else 0,
        M,
        group_size,
        eps,
        Z_HEADS=z.shape[1] if z is not None and z.ndim == 3 else 0,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        NORM_BEFORE_GATE=norm_before_gate,
        IS_RMS_NORM=is_rms_norm,
        ACTIVATION=_activation_id(activation),
        # Remove multibuffer if not needed
    )
    return out, mean, rstd
