# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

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


@triton.jit(do_not_specialize=["stride_x_token", "stride_x_head"])
def _gdn_layer_norm_scatter_kernel(
    X,
    Y,
    W,
    Z,
    indices,
    valid,
    restore_idx,
    stride_x_token,
    stride_x_head,
    stride_z_token,
    stride_z_head,
    stride_y_token,
    stride_y_head,
    eps,
    HEADS: tl.constexpr,
    N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    """Apply gated RMSNorm in logical or PCP scatter order."""
    # The gate aliases packed QKVZ, so its row offset can exceed int32 before X or Y does.
    dst_token = tl.program_id(0).to(tl.int64)
    head = tl.arange(0, BLOCK_H)
    cols = tl.arange(0, BLOCK_N)
    element_mask = (head[:, None] < HEADS) & (cols[None, :] < N)
    if indices is None:
        # Logical output reads gates from the original rank-ordered projection.
        src_token = dst_token
        z_token = tl.load(restore_idx + dst_token)
        value_mask = element_mask
    else:
        token_valid = tl.load(valid + dst_token).to(tl.int1)
        src_token = tl.load(indices + dst_token).to(tl.int64)
        z_token = dst_token if restore_idx is not None else src_token
        value_mask = token_valid & element_mask
    x_ptrs = X + src_token[:, None] * stride_x_token + head[:, None] * stride_x_head + cols[None, :]
    z_ptrs = Z + z_token[:, None] * stride_z_token + head[:, None] * stride_z_head + cols[None, :]
    x = tl.load(x_ptrs, mask=value_mask, other=0.0).to(tl.float32)
    z = tl.load(z_ptrs, mask=value_mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)

    xbar = tl.where(cols[None, :] < N, x, 0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(xbar * xbar, axis=1) / N + eps)
    y = x * rstd[:, None] * w[None, :]
    # Keep the comparison literal inside JIT code. Newer Triton rejects
    # ordinary Python globals even when the launch argument is constexpr.
    if ACTIVATION == 0:
        y *= z * tl.sigmoid(z)
    else:
        y *= tl.sigmoid(z)
    if indices is not None:
        y = tl.where(token_valid, y, 0.0)

    y_ptrs = Y + dst_token[:, None] * stride_y_token + head[:, None] * stride_y_head + cols[None, :]
    tl.store(y_ptrs, y, mask=element_mask)


def gdn_layer_norm_scatter_npu(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    indices: torch.Tensor | None,
    valid: torch.Tensor | None,
    *,
    activation: str = "swish",
    out: torch.Tensor | None = None,
    restore_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gate logical X with rank-ordered Z when restore_idx is supplied. Omit both scatter vectors for logical output."""
    if x.ndim != 3 or z.ndim != 3:
        raise ValueError("GDN norm-scatter expects [tokens, heads, dim] inputs")
    if x.shape[1:] != z.shape[1:]:
        raise ValueError("GDN norm-scatter input and gate head shapes must match")
    if indices is None:
        if valid is not None or restore_idx is None:
            raise ValueError("Logical GDN output requires restore indices and no scatter mask")
    elif valid is None or indices.ndim != 1 or valid.shape != indices.shape:
        raise ValueError("GDN norm-scatter metadata must be equal-length vectors")
    rows = x.shape[0] if indices is None else indices.numel()
    if restore_idx is not None and (
        x.shape[0] != rows
        or z.shape[0] != rows
        or restore_idx.shape != (rows,)
        or restore_idx.dtype != torch.int64
        or restore_idx.device != x.device
        or not restore_idx.is_contiguous()
    ):
        raise ValueError("Rank-ordered gates require one contiguous int64 restore index per unpadded GDN row")
    if x.stride(-1) != 1 or z.stride(-1) != 1:
        raise ValueError("GDN norm-scatter feature dimensions must be contiguous")
    if weight.shape != (x.shape[-1],) or weight.stride(-1) != 1:
        raise ValueError("GDN norm-scatter weight must match the head dimension")
    output_shape = (rows, x.shape[1], x.shape[2])
    if out is None:
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    elif out.shape != output_shape or out.dtype != x.dtype or out.device != x.device or not out.is_contiguous():
        raise ValueError("GDN norm-scatter output must be contiguous and match the requested output shape")
    if out.numel() == 0:
        return out

    grid = (rows,)
    _gdn_layer_norm_scatter_kernel[grid](
        x,
        out,
        weight,
        z,
        indices,
        valid,
        restore_idx,
        x.stride(0),
        x.stride(1),
        z.stride(0),
        z.stride(1),
        out.stride(0),
        out.stride(1),
        eps,
        HEADS=x.shape[1],
        N=x.shape[2],
        BLOCK_H=triton.next_power_of_2(x.shape[1]),
        BLOCK_N=triton.next_power_of_2(x.shape[-1]),
        ACTIVATION=_activation_id(activation),
    )
    return out
