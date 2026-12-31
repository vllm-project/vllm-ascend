# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, field
from functools import partial
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.fla.fused_gdn_prepare import GdnPrepareWarmupDescriptor
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_ACTIVATION_SWISH = 0
_ACTIVATION_SIGMOID = 1
# Both gate layouts use the same FP32 temporaries. Eight rows of 16 x 128
# features overflow the A5 unified buffer, so cap that shape at two rows.
_PCP_NORM_TILE_ELEMENTS = 4096
_MULTI_ROW_THRESHOLD = 512


def _activation_id(activation: str) -> int:
    if activation in ("swish", "silu"):
        return _ACTIVATION_SWISH
    if activation == "sigmoid":
        return _ACTIVATION_SIGMOID
    raise ValueError(f"Unsupported activation: {activation}")


@triton.jit(
    do_not_specialize=[
        "output_rows",
        "stride_x_token",
        "stride_x_head",
        "stride_z_token",
        "stride_z_head",
        "stride_y_token",
        "stride_y_head",
    ]
)
def _gdn_layer_norm_scatter_kernel(
    X,
    Y,
    W,
    Z,
    indices,
    valid,
    restore_idx,
    output_rows,
    stride_x_token,
    stride_x_head,
    stride_z_token,
    stride_z_head,
    stride_y_token,
    stride_y_head,
    eps,
    HEADS: tl.constexpr,
    N: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ACTIVATION: tl.constexpr,
    DENSE_SCATTER: tl.constexpr,
):
    """Apply gated RMSNorm in logical or PCP scatter order across vector cores."""
    program = tl.program_id(0)
    programs = tl.num_programs(0)
    # One task per row tile and head group. Padded or full-width tiles have one group.
    HEAD_GROUPS: tl.constexpr = (HEADS + BLOCK_H - 1) // BLOCK_H
    total_blocks = tl.cdiv(output_rows, BLOCK_T) * HEAD_GROUPS
    blocks_per_program = total_blocks // programs
    remainder = total_blocks % programs
    first_block = program * blocks_per_program + tl.minimum(program, remainder)
    last_block = first_block + blocks_per_program + (program < remainder)

    t_offs = tl.arange(0, BLOCK_T)
    head = tl.arange(0, BLOCK_H)
    cols = tl.arange(0, BLOCK_N)
    w = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)

    for block in tl.range(first_block, last_block):
        # The gate aliases packed QKVZ, so its row offset can exceed int32 before X or Y does.
        dst_token = (block // HEAD_GROUPS * BLOCK_T + t_offs).to(tl.int64)
        in_bounds = dst_token < output_rows
        if indices is None:
            # Logical output reads gates from the original rank-ordered projection.
            src_token = dst_token
            z_token = tl.load(restore_idx + dst_token, mask=in_bounds, other=0).to(tl.int64)
            token_valid = in_bounds
        else:
            token_valid = in_bounds & tl.load(valid + dst_token, mask=in_bounds, other=0).to(tl.int1)
            src_token = tl.load(indices + dst_token, mask=in_bounds, other=0).to(tl.int64)
            if DENSE_SCATTER:
                # Padding may point outside X. Logical gates use the same safe source.
                src_token = tl.where(token_valid, src_token, 0)
            z_token = dst_token if restore_idx is not None else src_token

        if DENSE_SCATTER:
            start = (block % HEAD_GROUPS) * (BLOCK_H * BLOCK_N)
            features = start + tl.arange(0, BLOCK_H * BLOCK_N)
            x_ptrs = X + src_token[:, None] * stride_x_token + features[None, :]
            z_ptrs = Z + z_token[:, None] * stride_z_token + features[None, :]
            x = tl.reshape(tl.load(x_ptrs), (BLOCK_T, BLOCK_H, BLOCK_N)).to(tl.float32)
            gates = tl.load(z_ptrs, mask=in_bounds[:, None], other=0.0)
            z = tl.reshape(gates, (BLOCK_T, BLOCK_H, BLOCK_N)).to(tl.float32)
        else:
            feature_mask = (head[None, :, None] < HEADS) & (cols[None, None, :] < N)
            value_mask = token_valid[:, None, None] & feature_mask
            x_ptrs = X + src_token[:, None, None] * stride_x_token
            x_ptrs = x_ptrs + head[None, :, None] * stride_x_head + cols[None, None, :]
            z_ptrs = Z + z_token[:, None, None] * stride_z_token
            z_ptrs = z_ptrs + head[None, :, None] * stride_z_head + cols[None, None, :]
            x = tl.load(x_ptrs, mask=value_mask, other=0.0).to(tl.float32)
            z = tl.load(z_ptrs, mask=value_mask, other=0.0).to(tl.float32)

        xbar = tl.where(cols[None, None, :] < N, x, 0.0)
        rstd = 1.0 / tl.sqrt(tl.sum(xbar * xbar, axis=2) / N + eps)
        y = x * rstd[:, :, None] * w[None, None, :]
        # Keep the comparison literal inside JIT code. Newer Triton rejects
        # ordinary Python globals even when the launch argument is constexpr.
        if ACTIVATION == 0:
            y *= z * tl.sigmoid(z)
        else:
            y *= tl.sigmoid(z)
        if DENSE_SCATTER:
            values = tl.where(token_valid[:, None], tl.reshape(y, (BLOCK_T, BLOCK_H * BLOCK_N)), 0.0)
            y_ptrs = Y + dst_token[:, None] * stride_y_token + features[None, :]
            tl.store(y_ptrs, values, mask=in_bounds[:, None])
        else:
            if indices is not None:
                y = tl.where(token_valid[:, None, None], y, 0.0)
            y_ptrs = Y + dst_token[:, None, None] * stride_y_token
            y_ptrs = y_ptrs + head[None, :, None] * stride_y_head + cols[None, None, :]
            tl.store(y_ptrs, y, mask=in_bounds[:, None, None] & feature_mask)


def _norm_config(
    rows: int, heads: int, dim: int, *, contiguous_scatter: bool, rank_ordered_z: bool
) -> tuple[int, int, int, bool]:
    block_n = triton.next_power_of_2(dim)
    max_rows = 8 if rows >= _MULTI_ROW_THRESHOLD else 1
    dense_heads = max_rows > 1 and contiguous_scatter and dim == block_n
    # Three groups of 4 or 8 complete heads fit 8 or 4 rows per tile respectively.
    grouped = dense_heads and dim == 128 and heads in (12, 24)
    block_h = heads // 3 if grouped else triton.next_power_of_2(heads)
    block_t = min(max_rows, max(1, _PCP_NORM_TILE_ELEMENTS // (block_h * block_n)))
    dense_scatter = grouped or (dense_heads and rank_ordered_z and heads == block_h and block_t > 1)
    return block_t, block_h, block_n, dense_scatter


class GdnNormScatterKernel(AscendTritonJitKernel["GdnNormScatterKernel.CompileKey"]):
    kernel = _gdn_layer_norm_scatter_kernel

    @dataclass(frozen=True)
    class CompileKey:
        heads: int
        dim: int
        dtype: torch.dtype
        weight_dtype: torch.dtype
        activation: int
        scatter: bool
        rows: int
        # Runtime arguments used to reproduce the layer's launch.
        z_stride: int = field(compare=False)
        eps: float = field(compare=False)

    def get_warmup_keys(
        self,
        descriptor: GdnPrepareWarmupDescriptor,
        *,
        max_logical_rows: int,
        weight_dtype: torch.dtype,
        activation: str,
        eps: float,
    ) -> list["GdnNormScatterKernel.CompileKey"]:
        heads, dim = descriptor.heads, descriptor.dim
        if min(descriptor.width, heads, dim, descriptor.max_tokens) <= 0:
            return []
        # TP1 keeps Z in rank order for both layouts. Only scatter includes padded rows.
        keys = []
        for scatter, limit in ((False, max_logical_rows), (True, descriptor.max_tokens)):
            seen = set()
            for rows in (1, _MULTI_ROW_THRESHOLD):
                if rows > limit:
                    continue
                tile = _norm_config(rows, heads, dim, contiguous_scatter=scatter, rank_ordered_z=True)
                if tile in seen:
                    continue
                seen.add(tile)
                keys.append(
                    self.CompileKey(
                        heads=heads,
                        dim=dim,
                        dtype=descriptor.dtype,
                        weight_dtype=weight_dtype,
                        activation=_activation_id(activation),
                        scatter=scatter,
                        rows=rows,
                        z_stride=descriptor.width + heads * dim,
                        eps=eps,
                    )
                )
        return keys

    def warmup_inputs(self, key: "GdnNormScatterKernel.CompileKey") -> dict[str, Any]:
        shape = (key.rows, key.heads, key.dim)
        return dict(
            x=TritonWarmupTensor(key.dtype, shape=shape),
            out=TritonWarmupTensor(key.dtype, shape=shape),
            weight=TritonWarmupTensor(key.weight_dtype, shape=(key.dim,)),
            z=TritonWarmupTensor(key.dtype, shape=shape, strides=(key.z_stride, key.dim, 1)),
            indices=TritonWarmupTensor(torch.int64, shape=(key.rows,)) if key.scatter else None,
            valid=TritonWarmupTensor(torch.bool, shape=(key.rows,)) if key.scatter else None,
            restore_idx=TritonWarmupTensor(torch.int64, shape=(key.rows,)),
            eps=key.eps,
            activation=key.activation,
        )

    def __call__(self, x, out, weight, z, indices, valid, restore_idx, eps, activation) -> None:
        rows, heads, dim = out.shape
        contiguous_scatter = (
            indices is not None
            and x.shape[0] > 0
            and (restore_idx is not None or z.shape[0] >= x.shape[0])
            and x.stride(1) == z.stride(1) == dim
        )
        block_t, block_h, block_n, dense_scatter = _norm_config(
            rows, heads, dim, contiguous_scatter=contiguous_scatter, rank_ordered_z=restore_idx is not None
        )
        init_device_properties_triton()
        tasks = triton.cdiv(rows, block_t) * triton.cdiv(heads, block_h)
        grid = (min(get_vectorcore_num(), tasks),)
        # Keep the same positional launch as packed Prepare on the per-layer path.
        launch = partial(self.kernel.warmup, grid=grid) if self._warming else self.kernel[grid]
        launch(
            x,
            out,
            weight,
            z,
            indices,
            valid,
            restore_idx,
            rows,
            x.stride(0),
            x.stride(1),
            z.stride(0),
            z.stride(1),
            out.stride(0),
            out.stride(1),
            eps,
            HEADS=heads,
            N=dim,
            BLOCK_T=block_t,
            BLOCK_H=block_h,
            BLOCK_N=block_n,
            ACTIVATION=activation,
            DENSE_SCATTER=dense_scatter,
        )


GDN_NORM_SCATTER_KERNEL = GdnNormScatterKernel()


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
    """Apply gated RMSNorm with optional PCP scatter and rank-ordered gate indexing.

    When ``indices`` and ``valid`` are provided, logical rows of ``x`` are scattered
    into PCP rank-major order with invalid padding slots zeroed; if ``restore_idx``
    is also supplied, ``z`` is read directly in rank-major order at each scatter
    destination and must span the padded output. When ``indices`` and ``valid``
    are ``None``, logical output rows read rank-ordered ``z`` via the required
    ``restore_idx`` vector.
    """
    if x.ndim != 3 or z.ndim != 3:
        raise ValueError("GDN norm-scatter expects [tokens, heads, dim] inputs")
    if x.shape[1:] != z.shape[1:]:
        raise ValueError("GDN norm-scatter input and gate head shapes must match")
    if (indices is None) != (valid is None):
        raise ValueError("GDN norm-scatter indices and validity mask must be provided together")
    if restore_idx is not None and (
        restore_idx.ndim != 1
        or restore_idx.dtype != torch.int64
        or restore_idx.device != x.device
        or not restore_idx.is_contiguous()
    ):
        raise ValueError("GDN norm-scatter restore_idx must be a contiguous int64 vector on the input device")
    if indices is None:
        if restore_idx is None or restore_idx.shape != (x.shape[0],):
            raise ValueError("GDN norm-scatter without scatter metadata requires restore_idx matching x rows")
        output_rows = x.shape[0]
    else:
        assert valid is not None
        if indices.ndim != 1 or valid.ndim != 1 or indices.shape != valid.shape:
            raise ValueError("GDN norm-scatter metadata must be equal-length vectors")
        output_rows = indices.numel()
        if restore_idx is not None and z.shape[0] < output_rows:
            raise ValueError("Rank-ordered GDN gate tensor must cover every physical scatter row")
    if x.stride(-1) != 1 or z.stride(-1) != 1:
        raise ValueError("GDN norm-scatter feature dimensions must be contiguous")
    if weight.shape != (x.shape[-1],) or weight.stride(-1) != 1:
        raise ValueError("GDN norm-scatter weight must match the head dimension")
    output_shape = (output_rows, x.shape[1], x.shape[2])
    if out is None:
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    elif out.shape != output_shape or out.dtype != x.dtype or out.device != x.device or not out.is_contiguous():
        raise ValueError("GDN norm-scatter output must be contiguous and match the physical scatter shape")
    if out.numel() == 0:
        return out

    GDN_NORM_SCATTER_KERNEL(x, out, weight, z, indices, valid, restore_idx, eps, _activation_id(activation))
    return out
