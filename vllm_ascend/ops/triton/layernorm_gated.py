# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/layernorm_gated.py
# Copyright (c) 2024, Tri Dao.
# Based on the Triton LayerNorm tutorial: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
# For the backward pass, we keep weight_grad and bias_grad in registers and accumulate.
# This backward pass is faster for dimensions up to 8k, but after that it's much slower due to register spilling.
# The models we train have hidden dim up to 8k anyway (e.g. Llama 70B), so this is fine.
# mypy: ignore-errors

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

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
    do_not_specialize=[
        "stride_x_row",
        "stride_y_row",
        "stride_z_row",
        "stride_z_head",
        "M",
        "N",
        "eps",
        "ROW_ITER",
    ]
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
    stride_z_head,
    M,  # number of rows in X
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    ROW_ITER,
    H_Z: tl.constexpr,
    STRIDED_3D_Z: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    pid_p = tl.program_id(0)
    num_progs = tl.num_programs(0)
    group = tl.program_id(1)
    if not IS_RMS_NORM:
        Mean += group * M
    Rstd += group * M
    W += group * N
    if HAS_BIAS:
        B += group * N

    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < N

    # Load weight and bias once across all row tiles handled by this core.
    w = tl.load(W + cols, mask=col_mask).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(B + cols, mask=col_mask).to(tl.float32)

    for it in range(ROW_ITER):
        rows = (it * num_progs + pid_p) * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M

        x_ptrs = X + rows[:, None] * stride_x_row + cols[None, :] + group * N
        x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0).to(tl.float32)

        if HAS_Z:
            if STRIDED_3D_Z:
                tok = rows // H_Z
                head = rows % H_Z
                z_ptrs = Z + tok[:, None] * stride_z_row + head[:, None] * stride_z_head + cols[None, :] + group * N
            else:
                z_ptrs = Z + rows[:, None] * stride_z_row + cols[None, :] + group * N
            z = tl.load(z_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0).to(tl.float32)
            if not NORM_BEFORE_GATE:
                if ACTIVATION == 0:
                    x *= z * tl.sigmoid(z)
                else:
                    x *= tl.sigmoid(z)

        if not IS_RMS_NORM:
            mean = tl.sum(x, axis=1) / N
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
    """Forward gated LayerNorm / RMSNorm Triton kernel on Ascend NPU.

    Normalizes along the last axis of 2-D ``x`` with shape ``(M, N)`` in groups
    of ``group_size`` (defaults to ``N``, i.e. ``ngroups = N // group_size``).
    Optional gate ``z`` must have ``z.stride(-1) == 1`` and may be either:
    - 2-D ``(M, N)`` with arbitrary ``z.stride(0)``, or
    - 3-D ``(T, H, N)`` with ``T * H == M``, ``z.stride(0) >= 0``, and
      ``z.stride(1) >= 0`` (consumed zero-copy via ``stride_z_row`` and
      ``stride_z_head``).

    See ``vllm_ascend/ops/triton/docs/layernorm_gated.md`` for full contract.
    """
    M, N = x.shape
    if group_size is None:
        group_size = N
    assert N % group_size == 0
    ngroups = N // group_size

    assert x.stride(-1) == 1
    strided_3d_z = False
    h_z = 1
    stride_z_row = 0
    stride_z_head = 0
    if z is not None:
        assert z.stride(-1) == 1
        if z.ndim == 3:
            assert z.shape[0] * z.shape[1] == M and z.shape[2] == N and z.stride(0) >= 0 and z.stride(1) >= 0
            strided_3d_z = True
            h_z = z.shape[1]
            stride_z_row = z.stride(0)
            stride_z_head = z.stride(1)
        else:
            assert z.shape == (M, N)
            stride_z_row = z.stride(0)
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
    if M == 0:
        return out, mean, rstd

    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(group_size))
    if group_size > BLOCK_N:
        raise RuntimeError(f"layer_norm_fwd_npu: Feature dim too large, got {group_size}, max supported is {BLOCK_N}.")

    # 8192 elements = 32 KiB per FP32 tile on 192 KiB VectorCore UB (Atlas A2/A3);
    # 16384 overflows UB for BLOCK_N >= 256, while 4096 increases loop iterations.
    max_ub_rows = max(1, min(64, 8192 // BLOCK_N))
    init_device_properties_triton()
    num_cores = get_vectorcore_num()

    if ngroups == 1 and BLOCK_N <= 256:
        if x.shape[0] < num_cores * 4:
            BLOCK_M = min(8, max_ub_rows)
        elif z is not None:
            BLOCK_M = min(32, max_ub_rows)
        else:
            BLOCK_M = max_ub_rows
    elif ngroups > 1 and x.shape[0] <= 32:
        BLOCK_M = min(32, max_ub_rows)
    else:
        BLOCK_M = max_ub_rows

    num_m_blocks = triton.cdiv(M, BLOCK_M)
    # Use a persistent vector-core grid only when ngroups == 1 and there are at
    # least two full waves of row tiles; otherwise a single-chunk tiled grid avoids
    # wave tail imbalance (and grouped norms already expose ngroups parallelism).
    if ngroups == 1 and num_m_blocks >= 2 * num_cores:
        progs = num_cores
        row_iter = triton.cdiv(num_m_blocks, progs)
    else:
        progs = num_m_blocks
        row_iter = 1
    grid = (progs, ngroups)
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
        stride_z_row,
        stride_z_head,
        M,
        group_size,
        eps,
        row_iter,
        H_Z=h_z,
        STRIDED_3D_Z=strided_3d_z,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        NORM_BEFORE_GATE=norm_before_gate,
        IS_RMS_NORM=is_rms_norm,
        ACTIVATION=_activation_id(activation),
    )
    return out, mean, rstd
