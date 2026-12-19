# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.fla.fused_gdn_prepare import GdnPrepareWarmupDescriptor

_ACTIVATION_SWISH = 0
_ACTIVATION_SIGMOID = 1


def _activation_id(activation: str) -> int:
    if activation in ("swish", "silu"):
        return _ACTIVATION_SWISH
    if activation == "sigmoid":
        return _ACTIVATION_SIGMOID
    raise ValueError(f"Unsupported activation: {activation}")


@triton.jit
def fused_gdn_projection_prepare_kernel(
    mixed_qkv,
    b,
    a,
    core_attn_out,
    mixed_qkvz,
    mixed_ba,
    QKVZ_ROW_STRIDE: tl.constexpr,
    BA_ROW_STRIDE: tl.constexpr,
    QKV_WIDTH: tl.constexpr,
    BA_WIDTH: tl.constexpr,
    CORE_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Materialize packed GDN projections and initialize the result buffer."""
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    qkv_mask = offsets < QKV_WIDTH
    qkv = tl.load(mixed_qkvz + row * QKVZ_ROW_STRIDE + offsets, mask=qkv_mask)
    tl.store(mixed_qkv + row * QKV_WIDTH + offsets, qkv, mask=qkv_mask)

    core_mask = offsets < CORE_WIDTH
    tl.store(core_attn_out + row * CORE_WIDTH + offsets, 0.0, mask=core_mask)

    ba_offsets = tl.arange(0, BLOCK_SIZE)
    ba_mask = (block == 0) & (ba_offsets < BA_WIDTH)
    b_data = tl.load(mixed_ba + row * BA_ROW_STRIDE + ba_offsets, mask=ba_mask)
    a_data = tl.load(mixed_ba + row * BA_ROW_STRIDE + BA_WIDTH + ba_offsets, mask=ba_mask)
    tl.store(b + row * BA_WIDTH + ba_offsets, b_data, mask=ba_mask)
    tl.store(a + row * BA_WIDTH + ba_offsets, a_data, mask=ba_mask)


@triton.jit(do_not_specialize=["tokens"])
def _fused_gdn_projection_prepare_rows_kernel(
    qkv,
    b,
    a,
    core,
    packed,
    ba,
    tokens,
    PACK_STRIDE: tl.constexpr,
    BA_STRIDE: tl.constexpr,
    QKV_WIDTH: tl.constexpr,
    V_HEADS: tl.constexpr,
    CORE_WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    feature = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_row = row[:, None] < tokens
    qkv_mask = valid_row & (feature[None, :] < QKV_WIDTH)
    values = tl.load(packed + row[:, None] * PACK_STRIDE + feature[None, :], qkv_mask, 0)
    tl.store(qkv + row[:, None] * QKV_WIDTH + feature[None, :], values, qkv_mask)
    # Initialize all rows, including padding, just as the original kernel does.
    tl.store(core + row[:, None] * CORE_WIDTH + feature[None, :], 0.0, valid_row & (feature[None, :] < CORE_WIDTH))
    head = tl.arange(0, triton.next_power_of_2(V_HEADS))
    ba_mask = valid_row & (head[None, :] < V_HEADS) & (tl.program_id(1) == 0)
    b_values = tl.load(ba + row[:, None] * BA_STRIDE + head[None, :], ba_mask, 0)
    a_values = tl.load(ba + row[:, None] * BA_STRIDE + V_HEADS + head[None, :], ba_mask, 0)
    tl.store(b + row[:, None] * V_HEADS + head[None, :], b_values, ba_mask)
    tl.store(a + row[:, None] * V_HEADS + head[None, :], a_values, ba_mask)


class PackedGdnPrepareKernel(AscendTritonJitKernel["PackedGdnPrepareKernel.CompileKey"]):
    kernel = fused_gdn_projection_prepare_kernel

    @dataclass(frozen=True)
    class CompileKey:
        width: int
        heads: int
        dim: int
        dtype: torch.dtype
        ba_dtype: torch.dtype
        tokens: int

    @staticmethod
    def _uses_row_tile(tokens: int, width: int, heads: int, dim: int) -> bool:
        return tokens >= 32 and (width, heads) in ((5120, 24), (10240, 48)) and dim == 128

    def get_warmup_keys(self, descriptor: GdnPrepareWarmupDescriptor) -> list["PackedGdnPrepareKernel.CompileKey"]:
        if min(descriptor.width, descriptor.heads, descriptor.dim, descriptor.max_tokens) <= 0:
            return []
        representatives = [1]
        if self._uses_row_tile(descriptor.max_tokens, descriptor.width, descriptor.heads, descriptor.dim):
            representatives.append(32)
        return [
            self.CompileKey(
                descriptor.width, descriptor.heads, descriptor.dim, descriptor.dtype, descriptor.ba_dtype, t
            )
            for t in representatives
        ]

    def warmup_inputs(self, key: "PackedGdnPrepareKernel.CompileKey") -> dict[str, TritonWarmupTensor]:
        return dict(
            qkv=TritonWarmupTensor(key.dtype, shape=(key.tokens, key.width)),
            b=TritonWarmupTensor(key.ba_dtype, shape=(key.tokens, key.heads)),
            a=TritonWarmupTensor(key.ba_dtype, shape=(key.tokens, key.heads)),
            core=TritonWarmupTensor(key.dtype, shape=(key.tokens, key.heads, key.dim)),
            packed=TritonWarmupTensor(key.dtype, shape=(key.tokens, key.width + key.heads * key.dim)),
            ba=TritonWarmupTensor(key.ba_dtype, shape=(key.tokens, 2 * key.heads)),
        )

    def __call__(self, qkv, b, a, core, packed, ba) -> None:
        tokens, width = qkv.shape
        _, heads, dim = core.shape
        core_width = heads * dim
        args: tuple[int, ...]
        if self._uses_row_tile(tokens, width, heads, dim):
            kernel = _fused_gdn_projection_prepare_rows_kernel
            grid = (triton.cdiv(tokens, 8), triton.cdiv(width, 1024))
            args = (tokens, packed.stride(0), ba.stride(0), width, heads, core_width, 8, 1024)
        else:
            kernel = self.kernel
            grid = (tokens, triton.cdiv(max(width, core_width), 1024))
            args = (packed.stride(0), ba.stride(0), width, heads, core_width, 1024)
        if self._warming:
            kernel.warmup(qkv, b, a, core, packed, ba, *args, grid=grid)
        else:
            kernel[grid](qkv, b, a, core, packed, ba, *args)


_PACKED_GDN_PREPARE_KERNEL = PackedGdnPrepareKernel()


def register_packed_gdn_prepare_warmup(descriptor: GdnPrepareWarmupDescriptor) -> None:
    _PACKED_GDN_PREPARE_KERNEL.register_warmup(descriptor)


def fused_gdn_prepare(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    qkv_width: int,
    num_v_heads: int,
    head_v_dim: int,
    core_attn_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split packed QKVZ/BA projections and zero the padded GDN output.

    QKV, B, and A are materialized because their consumers require dense rows.
    Z remains a view over the packed projection. The output buffer is fully
    initialized so graph-padding rows remain deterministic when the GDN core
    only writes ``num_actual_tokens`` rows.
    """
    if mixed_qkvz.ndim != 2 or mixed_ba.ndim != 2:
        raise ValueError("GDN projections must be rank-2 tensors")
    if mixed_qkvz.shape[0] != mixed_ba.shape[0]:
        raise ValueError("QKVZ and BA projections must have the same token count")
    if mixed_ba.shape[1] != 2 * num_v_heads:
        raise ValueError("BA projection width must be twice the local V-head count")
    if mixed_qkvz.shape[1] != qkv_width + num_v_heads * head_v_dim:
        raise ValueError("QKVZ projection width is inconsistent with the GDN dimensions")

    num_tokens = mixed_qkvz.shape[0]
    mixed_qkv = torch.empty(
        (num_tokens, qkv_width),
        dtype=mixed_qkvz.dtype,
        device=mixed_qkvz.device,
    )
    b = torch.empty(
        (num_tokens, num_v_heads),
        dtype=mixed_ba.dtype,
        device=mixed_ba.device,
    )
    a = torch.empty_like(b)
    expected_core_shape = (num_tokens, num_v_heads, head_v_dim)
    if core_attn_out is None:
        core_attn_out = torch.empty(
            expected_core_shape,
            dtype=mixed_qkvz.dtype,
            device=mixed_qkvz.device,
        )
    elif (
        core_attn_out.shape != expected_core_shape
        or core_attn_out.dtype != mixed_qkvz.dtype
        or core_attn_out.device != mixed_qkvz.device
        or not core_attn_out.is_contiguous()
    ):
        raise ValueError("core_attn_out must be contiguous and match the expected shape, dtype, and device")

    if num_tokens > 0:
        _PACKED_GDN_PREPARE_KERNEL(mixed_qkv, b, a, core_attn_out, mixed_qkvz, mixed_ba)

    z = mixed_qkvz[:, qkv_width:].reshape(num_tokens, num_v_heads, head_v_dim)
    return mixed_qkv, z, b, a, core_attn_out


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
    # Keep the comparison literal inside JIT code. Newer Triton rejects
    # ordinary Python globals even when the launch argument is constexpr.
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
        BLOCK_H=triton.next_power_of_2(x.shape[1]),
        BLOCK_N=triton.next_power_of_2(x.shape[-1]),
        ACTIVATION=_activation_id(activation),
    )
    return out
