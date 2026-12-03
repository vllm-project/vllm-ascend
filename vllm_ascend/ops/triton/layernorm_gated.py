# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/layernorm_gated.py
# Copyright (c) 2024, Tri Dao.
# Based on the Triton LayerNorm tutorial: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
# For the backward pass, we keep weight_grad and bias_grad in registers and accumulate.
# This backward pass is faster for dimensions up to 8k, but after that it's much slower due to register spilling.
# The models we train have hidden dim up to 8k anyway (e.g. Llama 70B), so this is fine.
# mypy: ignore-errors

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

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
@triton.jit(
    do_not_specialize=["stride_x_row", "stride_y_row", "stride_z_row", "M", "N", "eps", "x_token_stride"],
    do_not_specialize_on_alignment=["x_token_stride"],
)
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
    GDN_HEADS: tl.constexpr = 0,
    X_STRIDED_TOKENS: tl.constexpr = False,
    Z_HEAD_OFFSET: tl.constexpr = 0,
    x_token_stride=0,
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

    x_row = rows * stride_x_row
    if GDN_HEADS:
        # X and packed QKVZ share the token and local head indices.
        token_idx = rows // GDN_HEADS
        head_idx = rows % GDN_HEADS
        if X_STRIDED_TOKENS:
            x_row = token_idx * x_token_stride + head_idx * stride_x_row

    # Load X: shape [BLOCK_M, BLOCK_N]
    x_ptrs = X + x_row[:, None] + cols[None, :] + group * N
    x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)

    # Load Z if needed
    if HAS_Z:
        z_row = rows * stride_z_row
        if GDN_HEADS:
            z_row = token_idx * stride_z_row + (head_idx + Z_HEAD_OFFSET) * N
        z_ptrs = Z + z_row[:, None] + cols[None, :] + group * N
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
        z.stride(0) if z is not None else 0,
        M,
        group_size,
        eps,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        NORM_BEFORE_GATE=norm_before_gate,
        IS_RMS_NORM=is_rms_norm,
        ACTIVATION=_activation_id(activation),
        # Remove multibuffer if not needed
    )
    return out, mean, rstd


def _gdn_rms_norm_packed_z_impl(
    x: torch.Tensor,
    qkvz: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    z_head_offset: int,
    activation: str,
) -> torch.Tensor:
    num_tokens, num_heads, head_size = x.shape
    assert x.dtype == qkvz.dtype == torch.bfloat16
    assert z_head_offset >= 0
    assert qkvz.shape == (num_tokens, (z_head_offset + num_heads) * head_size)
    assert weight.shape == (head_size,)
    assert x.stride(0) == num_heads * x.stride(1)
    assert x.stride(-1) == qkvz.stride(-1) == weight.stride(-1) == 1
    out = x.new_empty((num_tokens, num_heads * head_size))
    if num_tokens == 0:
        return out
    num_rows = num_tokens * num_heads
    rstd = torch.empty((num_rows,), dtype=torch.float32, device=x.device)
    block_m = 64
    token_stride, head_stride, _ = x.stride()
    _layer_norm_fwd_1pass_kernel_npu[(triton.cdiv(num_rows, block_m), 1)](
        x,
        out,
        weight,
        None,
        qkvz,
        None,
        rstd,
        head_stride,
        head_size,
        qkvz.stride(0),
        num_rows,
        head_size,
        eps,
        BLOCK_M=block_m,
        BLOCK_N=triton.next_power_of_2(head_size),
        NORM_BEFORE_GATE=True,
        IS_RMS_NORM=True,
        ACTIVATION=_activation_id(activation),
        GDN_HEADS=num_heads,
        X_STRIDED_TOKENS=token_stride != num_heads * head_stride,
        Z_HEAD_OFFSET=z_head_offset,
        x_token_stride=token_stride,
    )
    return out


def _gdn_rms_norm_packed_z_fake(
    x: torch.Tensor,
    qkvz: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    z_head_offset: int,
    activation: str,
) -> torch.Tensor:
    return x.new_empty((x.size(0), x.size(1) * x.size(2)))


direct_register_custom_op(
    op_name="ascend_gdn_rms_norm_packed_z",
    op_func=_gdn_rms_norm_packed_z_impl,
    fake_impl=_gdn_rms_norm_packed_z_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def gdn_rms_norm_packed_z(
    x: torch.Tensor,
    qkvz: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    z_head_offset: int,
    activation: str,
) -> torch.Tensor:
    """Normalize [token, head, feature] X and read Z from packed QKVZ.

    X and QKVZ must have unit feature stride, but token strides may be
    padded. The returned [token, head * feature] tensor is dense for GEMM.
    Allocations and writes stay inside the functional op during graph capture.
    """
    return torch.ops.vllm.ascend_gdn_rms_norm_packed_z(x, qkvz, weight, eps, z_head_offset, activation)
