# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in this directory for the full text of the license.

"""Fused Step5 sparse-indexer normalization, NeoX RoPE and Z copy."""

from functools import lru_cache
from threading import Lock

import torch
import torch_npu  # noqa: F401
from cannbotdsl import (
    Dim,
    MemLoc,
    Tensor,
    TensorSpec,
    const_expr,
    dtypes,
    get_platform_info,
    jit,
    make_layout,
    simt,
)
from cannbotdsl import compile as dsl_compile
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import range_constexpr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ops.memcpy import mem_copy

__all__ = ["fused_indexer_qkz_norm_rope"]

_WARP_SIZE = 32
_WARPS_PER_BLOCK = 8
_COMPILE_LOCK = Lock()
_DSL_DTYPES = {
    torch.bfloat16: dtypes.bfloat16,
    torch.float16: dtypes.float16,
    torch.float32: dtypes.float32,
    torch.int32: dtypes.int32,
    torch.int64: dtypes.int64,
}


@jit
def _warp_sum(value):
    value = value + simt.shfl_xor(value, 16)
    value = value + simt.shfl_xor(value, 8)
    value = value + simt.shfl_xor(value, 4)
    value = value + simt.shfl_xor(value, 2)
    return value + simt.shfl_xor(value, 1)


@jit
def _round_shift_even(value, shift):
    halfway = dtypes.int32(1) << (shift - 1)
    return (value + halfway - 1 + ((value >> shift) & 1)) >> shift


@jit
def _encode_e4m3fn(value):
    # Scalar SIMT has no FP8 cast in DSL 0.8.2. Encode the rounded Q value
    # with ties to even, signed zero, and the E4M3FN overflow/NaN code.
    bits = dtypes.int32(simt.bitcast(value, dtype=dtypes.uint32))
    sign = (bits >> 24) & 0x80
    magnitude = bits & 0x7FFFFFFF
    code = dtypes.int32(0)
    if magnitude >= 0x3C800000:  # 2^-6, the smallest normal
        if magnitude <= 0x43E80000:  # 464, the tie that rounds to 448
            code = _round_shift_even(magnitude - 0x3C800000, 20) + 8
        else:
            code = 0x7F
    elif magnitude >= 0x3A800000:  # 2^-10, half of one subnormal step
        significand = (magnitude & 0x7FFFFF) | 0x800000
        code = _round_shift_even(significand, 141 - (magnitude >> 23))
    return dtypes.uint8(sign | code)


@jit
def _affine(x, weight, bias, base, dim, mean, rstd, weight_bias, layer_norm):
    centered = dtypes.float32(x[base + dim]) - mean
    value = centered * rstd * (dtypes.float32(weight[dim]) + weight_bias)
    if const_expr(layer_norm):
        value = value + dtypes.float32(bias[dim])
    # The original path materializes the normalized tensor in the input dtype.
    return dtypes.float32(x.dtype(value))


@jit
def _norm_rope_head(
    x,
    out,
    weight,
    bias,
    cache,
    positions,
    z,
    out_z,
    x_base,
    out_base,
    z_base,
    token,
    lane,
    cache_stride,
    head_dim,
    rotary_dim,
    eps,
    weight_bias,
    layer_norm,
):
    mean = dtypes.float32(0.0)
    if const_expr(layer_norm):
        subtotal = dtypes.float32(0.0)
        for dim in range(lane, head_dim, _WARP_SIZE):
            subtotal = subtotal + dtypes.float32(x[x_base + dim])
        mean = _warp_sum(subtotal) / head_dim

    subtotal = dtypes.float32(0.0)
    for dim in range(lane, head_dim, _WARP_SIZE):
        centered = dtypes.float32(x[x_base + dim]) - mean
        subtotal = subtotal + centered * centered
    rstd = simt.rsqrt(_warp_sum(subtotal) / head_dim + eps)

    cache_base = dtypes.int64(0)
    if const_expr(rotary_dim > 0):
        cache_base = dtypes.int64(positions[token]) * cache_stride

    half = rotary_dim // 2
    for dim in range(lane, head_dim, _WARP_SIZE):
        value = _affine(x, weight, bias, x_base, dim, mean, rstd, weight_bias, layer_norm)
        if const_expr(rotary_dim > 0):
            if dim < half:
                imag = _affine(
                    x,
                    weight,
                    bias,
                    x_base,
                    dim + half,
                    mean,
                    rstd,
                    weight_bias,
                    layer_norm,
                )
                cos = dtypes.float32(cache[cache_base + dim])
                sin = dtypes.float32(cache[cache_base + dim + half])
                value = value * cos - imag * sin
            elif dim < rotary_dim:
                real = _affine(
                    x,
                    weight,
                    bias,
                    x_base,
                    dim - half,
                    mean,
                    rstd,
                    weight_bias,
                    layer_norm,
                )
                cos = dtypes.float32(cache[cache_base + dim - half])
                sin = dtypes.float32(cache[cache_base + dim])
                value = real * sin + value * cos

        if const_expr(layer_norm):
            out[out_base + dim] = x.dtype(value)
            out_z[out_base + dim] = z[z_base + dim]
        else:
            out[out_base + dim] = _encode_e4m3fn(dtypes.float32(x.dtype(value)))


@kernel
class _IndexerQKZ:
    def __init__(self, head_dim, rotary_dim):
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim

    def __call__(
        self,
        q: Tensor,
        k: Tensor,
        z: Tensor,
        q_weight: Tensor,
        k_weight: Tensor,
        k_bias: Tensor,
        cache: Tensor,
        positions: Tensor,
        out_q: Tensor,
        out_k: Tensor,
        out_z: Tensor,
        q_stride: dtypes.int64,
        k_stride: dtypes.int64,
        z_stride: dtypes.int64,
        cache_stride: dtypes.int64,
        q_heads: dtypes.int32,
        k_heads: dtypes.int32,
        eps: dtypes.float32,
        q_weight_bias: dtypes.float32,
        blocks: dtypes.int32,
    ):
        tokens = dtypes.int32(positions.shape[0])
        with vf(mode="simt", thread=_WARP_SIZE * _WARPS_PER_BLOCK):
            thread = dtypes.int32(simt.thread_idx()[0])
            lane = thread % _WARP_SIZE
            warp = dtypes.int32(simt.block_idx()[0]) * _WARPS_PER_BLOCK + thread // _WARP_SIZE
            heads = q_heads + k_heads
            for job in range(warp, tokens * heads, blocks * _WARPS_PER_BLOCK):
                token = dtypes.int64(job // heads)
                head = job % heads
                if head < q_heads:
                    _norm_rope_head(
                        q,
                        out_q,
                        q_weight,
                        k_bias,
                        cache,
                        positions,
                        z,
                        out_z,
                        token * q_stride + head * self.head_dim,
                        (token * q_heads + head) * self.head_dim,
                        0,
                        token,
                        lane,
                        cache_stride,
                        self.head_dim,
                        self.rotary_dim,
                        eps,
                        q_weight_bias,
                        False,
                    )
                else:
                    k_head = head - q_heads
                    _norm_rope_head(
                        k,
                        out_k,
                        k_weight,
                        k_bias,
                        cache,
                        positions,
                        z,
                        out_z,
                        token * k_stride + k_head * self.head_dim,
                        (token * k_heads + k_head) * self.head_dim,
                        token * z_stride + k_head * self.head_dim,
                        token,
                        lane,
                        cache_stride,
                        self.head_dim,
                        self.rotary_dim,
                        eps,
                        0.0,
                        True,
                    )


class _IndexerLaunch:
    def __init__(self, head_dim, rotary_dim):
        self.kernel = _IndexerQKZ(head_dim, rotary_dim)

    @host
    def run(
        self,
        q,
        k,
        z,
        q_weight,
        k_weight,
        k_bias,
        cache,
        positions,
        out_q,
        out_k,
        out_z,
        q_stride,
        k_stride,
        z_stride,
        cache_stride,
        q_heads,
        k_heads,
        eps,
        q_weight_bias,
        blocks,
    ):
        self.kernel[blocks](
            q,
            k,
            z,
            q_weight,
            k_weight,
            k_bias,
            cache,
            positions,
            out_q,
            out_k,
            out_z,
            q_stride,
            k_stride,
            z_stride,
            cache_stride,
            q_heads,
            k_heads,
            eps,
            q_weight_bias,
            blocks,
        )


@lru_cache(maxsize=32)
def _compile(head_dim, rotary_dim, tensor_dtypes):
    names = (
        "Q",
        "K",
        "Z",
        "Q_WEIGHT",
        "K_WEIGHT",
        "K_BIAS",
        "CACHE",
        "TOKENS",
        "OUT_Q",
        "OUT_K",
        "OUT_Z",
    )
    specs = [TensorSpec((Dim(name, min=1),), dtype) for name, dtype in zip(names, tensor_dtypes)]
    return dsl_compile(
        _IndexerLaunch(head_dim, rotary_dim).run,
        *specs,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int32,
        dtypes.int32,
        dtypes.float32,
        dtypes.float32,
        dtypes.int32,
    )


_VECTOR_TILE = 8
_VECTOR_LANES = 64
_FAST_HEAD_DIM = 256
_MAX_VECTOR_Q_HEADS = 16
_FAST_ROTARY_DIM = 32


@jit
def _vector_load_bf16(tensor, offset, mask):
    packed = rr.vload_unpack(tensor, offset, unpack_mode=rr.UnpackMode.B16_TO_B32)
    return rr.vcast(packed, dtypes.float32, mask=mask)


@jit
def _vector_sum4(a, b, c, d, mask):
    return rr.vadd(rr.vadd(a, b, mask=mask), rr.vadd(c, d, mask=mask), mask=mask)


@jit
def _vector_indexer_head(src, dst, source, output, gamma, beta, rope, eps, weight_bias, layer_norm):
    mask = rr.full_mask()
    lane0 = rr.update_mask(1, elem_bits=32)[0]
    lanes = rr.varange(0, dtypes.uint32)
    first_half = rr.vlts(lanes, 16, mask=mask)
    rotated_lanes = rr.vlts(lanes, _FAST_ROTARY_DIM, mask=mask)

    x0 = _vector_load_bf16(src, source, mask)
    x1 = _vector_load_bf16(src, source + _VECTOR_LANES, mask)
    x2 = _vector_load_bf16(src, source + 2 * _VECTOR_LANES, mask)
    x3 = _vector_load_bf16(src, source + 3 * _VECTOR_LANES, mask)
    if const_expr(layer_norm):
        mean0 = rr.vmuls(
            rr.vreduce_sum(_vector_sum4(x0, x1, x2, x3, mask), mask=mask),
            1.0 / _FAST_HEAD_DIM,
            mask=lane0,
        )
        mean = rr.vdup(mean0, mask=mask)
        x0 = rr.vsub(x0, mean, mask=mask)
        x1 = rr.vsub(x1, mean, mask=mask)
        x2 = rr.vsub(x2, mean, mask=mask)
        x3 = rr.vsub(x3, mean, mask=mask)
    centered = (x0, x1, x2, x3)
    squares = _vector_sum4(
        rr.vmul(x0, x0, mask=mask),
        rr.vmul(x1, x1, mask=mask),
        rr.vmul(x2, x2, mask=mask),
        rr.vmul(x3, x3, mask=mask),
        mask,
    )
    variance = rr.vadds(
        rr.vmuls(rr.vreduce_sum(squares, mask=mask), 1.0 / _FAST_HEAD_DIM, mask=lane0),
        eps,
        mask=lane0,
    )
    inverse = rr.vdiv(
        rr.vdups(1.0, dtypes.float32, mask=lane0),
        rr.vsqrt(variance, mask=lane0),
        mask=lane0,
    )
    scale = rr.vdup(inverse, mask=mask)

    for group in range_constexpr(4):
        dim = group * _VECTOR_LANES
        weight = _vector_load_bf16(gamma, dim, mask)
        if const_expr(not layer_norm):
            weight = rr.vadds(weight, weight_bias, mask=mask)
        result = rr.vmul(rr.vmul(centered[group], scale, mask=mask), weight, mask=mask)
        if const_expr(layer_norm):
            result = rr.vadd(result, _vector_load_bf16(beta, dim, mask), mask=mask)
        rounded = rr.vcast(result, dtypes.bfloat16, mask=mask)
        if const_expr(group == 0):
            # Pair lanes 0..15 with 16..31 within the first register.
            cos_indices = rr.vbitwise_and(lanes, rr.vdups(15, dtypes.uint32), mask=mask)
            cos = rr.vgather_reg(rope, cos_indices)
            sin = rr.vgather_reg(rope, rr.vadds(cos_indices, 16, mask=mask))
            sin = rr.vselect(rr.vmuls(sin, -1.0, mask=mask), sin, cond_mask=first_half)
            value = rr.vcast(rounded, dtypes.float32, mask=mask)
            peer_indices = rr.vbitwise_xor(lanes, rr.vdups(16, dtypes.uint32), mask=mask)
            peer = rr.vgather_reg(value, peer_indices)
            rotated = rr.vadd(rr.vmul(value, cos, mask=mask), rr.vmul(peer, sin, mask=mask), mask=mask)
            rounded = rr.vcast(
                rr.vselect(rotated, value, cond_mask=rotated_lanes),
                dtypes.bfloat16,
                mask=mask,
            )
        if const_expr(layer_norm):
            rr.vstore_pack(dst, output + dim, rounded, mask, pack_mode=rr.PackMode.B32_TO_B16)
        else:
            fp32 = rr.vcast(rounded, dtypes.float32, mask=mask)
            packed = rr.vcast(fp32, dtypes.float8_e4m3fn, mask=mask, rounding=rr.RoundingMode.RN)
            # The native cast canonicalizes NaN to positive. Preserve the
            # original sign bit to match the scalar encoder on negative overflow.
            bits = rr.vreinterpret(fp32, dtypes.uint32)
            sign = rr.vbitwise_and(rr.vshr(bits, 24, mask=mask), rr.vdups(128, dtypes.uint32), mask=mask)
            sign = rr.vcast(sign, dtypes.uint8, mask=mask)
            packed_bits = rr.vbitwise_or(rr.vreinterpret(packed, dtypes.uint8), sign, mask=rr.full_mask(8))
            packed = rr.vreinterpret(packed_bits, dtypes.float8_e4m3fn)
            rr.vstore_pack(dst, output + dim, packed, mask, pack_mode=rr.PackMode.B32_TO_B8)


@kernel
class _IndexerVectorKernel:
    def __init__(self, q_heads):
        self.q_heads = q_heads
        self.q_width = q_heads * _FAST_HEAD_DIM

    def __call__(
        self,
        q: Tensor,
        k: Tensor,
        z: Tensor,
        qw: Tensor,
        kw: Tensor,
        kb: Tensor,
        cache: Tensor,
        positions: Tensor,
        out_q: Tensor,
        out_k: Tensor,
        out_z: Tensor,
        eps: dtypes.float32,
        weight_bias: dtypes.float32,
    ):
        bf16 = dtypes.bfloat16
        q_tile = Buffer(MemLoc.UB, bf16, make_layout((_VECTOR_TILE, self.q_width)))
        k_tile = Buffer(MemLoc.UB, bf16, make_layout((_VECTOR_TILE, _FAST_HEAD_DIM)))
        z_tile = Buffer(MemLoc.UB, bf16, make_layout((_VECTOR_TILE, _FAST_HEAD_DIM)))
        q_output = Buffer(MemLoc.UB, dtypes.float8_e4m3fn, make_layout((_VECTOR_TILE, self.q_width)))
        rope_tile = Buffer(MemLoc.UB, bf16, make_layout((_VECTOR_TILE, _VECTOR_LANES)))
        qw_ub = Buffer(MemLoc.UB, bf16, make_layout((_FAST_HEAD_DIM,)))
        kw_ub = Buffer(MemLoc.UB, bf16, make_layout((_FAST_HEAD_DIM,)))
        kb_ub = Buffer(MemLoc.UB, bf16, make_layout((_FAST_HEAD_DIM,)))
        mem_copy(qw_ub, qw)
        mem_copy(kw_ub, kw)
        mem_copy(kb_ub, kb)
        tokens = positions.shape[0]
        for start in range(get_block_idx() * _VECTOR_TILE, tokens, get_block_num() * _VECTOR_TILE):
            rows = min(_VECTOR_TILE, tokens - start)
            mem_copy(q_tile[:rows, None], q[start : start + rows, None])
            mem_copy(k_tile[:rows, None], k[start : start + rows, None])
            mem_copy(z_tile[:rows, None], z[start : start + rows, None])
            for row in range(rows):
                position = positions[start + row]
                mem_copy(
                    rope_tile[row : row + 1, :_FAST_ROTARY_DIM],
                    cache[position : position + 1, None],
                )
            with vf(mode="simd"):
                mask = rr.full_mask()
                for row in range(rows):
                    rope = _vector_load_bf16(rope_tile, row * _VECTOR_LANES, mask)
                    for head in range(self.q_heads):
                        offset = row * self.q_width + head * _FAST_HEAD_DIM
                        _vector_indexer_head(
                            q_tile,
                            q_output,
                            offset,
                            offset,
                            qw_ub,
                            kb_ub,
                            rope,
                            eps,
                            weight_bias,
                            False,
                        )
                    offset = row * _FAST_HEAD_DIM
                    _vector_indexer_head(k_tile, k_tile, offset, offset, kw_ub, kb_ub, rope, eps, 0.0, True)
            mem_copy(out_q[start : start + rows, None], q_output[:rows, None])
            mem_copy(out_k[start : start + rows, None], k_tile[:rows, None])
            mem_copy(out_z[start : start + rows, None], z_tile[:rows, None])


class _VectorLaunch:
    def __init__(self, q_heads):
        self.kernel = _IndexerVectorKernel(q_heads)

    @host
    def run(self, q, k, z, qw, kw, kb, cache, positions, out_q, out_k, out_z, eps, weight_bias, blocks):
        self.kernel[blocks](q, k, z, qw, kw, kb, cache, positions, out_q, out_k, out_z, eps, weight_bias)


@lru_cache(maxsize=32)
def _compile_vector(position_dtype, q_heads):
    q_width = q_heads * _FAST_HEAD_DIM
    tokens = Dim("T", min=1)
    cache_rows = Dim("CACHE", min=1)
    bf16 = dtypes.bfloat16
    return dsl_compile(
        _VectorLaunch(q_heads).run,
        TensorSpec(
            (tokens, q_width),
            bf16,
            stride=(Dim("Q_STRIDE", min=q_width, multiple_of=16), 1),
        ),
        TensorSpec(
            (tokens, _FAST_HEAD_DIM),
            bf16,
            stride=(Dim("K_STRIDE", min=_FAST_HEAD_DIM, multiple_of=16), 1),
        ),
        TensorSpec(
            (tokens, _FAST_HEAD_DIM),
            bf16,
            stride=(Dim("Z_STRIDE", min=_FAST_HEAD_DIM, multiple_of=16), 1),
        ),
        *(TensorSpec((_FAST_HEAD_DIM,), bf16) for _ in range(3)),
        TensorSpec(
            (cache_rows, _FAST_ROTARY_DIM),
            bf16,
            stride=(Dim("CACHE_STRIDE", min=_FAST_ROTARY_DIM, multiple_of=16), 1),
        ),
        TensorSpec((tokens,), position_dtype),
        TensorSpec((tokens, q_width), dtypes.float8_e4m3fn),
        TensorSpec((tokens, _FAST_HEAD_DIM), bf16),
        TensorSpec((tokens, _FAST_HEAD_DIM), bf16),
        dtypes.float32,
        dtypes.float32,
        dtypes.int32,
    )


def _flat_storage(tensor):
    """Expose the row padding and retain the split view's storage offset."""
    span = (tensor.shape[0] - 1) * tensor.stride(0) + tensor.shape[1]
    return tensor.as_strided((span,), (1,))


def fused_indexer_qkz_norm_rope(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    k_norm_bias: torch.Tensor,
    *,
    head_dim: int,
    num_q_heads: int,
    num_k_heads: int,
    rotary_dim: int,
    eps: float = 1e-6,
    q_norm_weight_bias: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return contiguous FP8 Q, normalized/rotated K, and a bit-exact Z copy.

    The Q/K/Z tensors accept packed split views with contiguous columns.
    Cache positions are in-range indices into a two-dimensional [cos | sin]
    table. K and Z retain their input dtypes.
    """
    if head_dim <= 0 or num_q_heads <= 0 or num_k_heads <= 0:
        raise ValueError("head_dim and head counts must be positive")
    if rotary_dim < 0 or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError("rotary_dim must be even and between 0 and head_dim")
    if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != rotary_dim:
        raise ValueError("cos_sin_cache must be a [cos | sin] table with rotary_dim columns")
    tokens = index_q.shape[0]
    for tensor, heads in (
        (index_q, num_q_heads),
        (index_k, num_k_heads),
        (index_z, num_k_heads),
    ):
        if tensor.shape != (tokens, heads * head_dim):
            raise ValueError("Q/K/Z shapes must match the token count, head counts and head_dim")
    out_q = index_q.new_empty(index_q.shape, dtype=torch.float8_e4m3fn)
    out_k = index_k.new_empty(index_k.shape)
    out_z = index_z.new_empty(index_z.shape)
    if tokens == 0:
        return out_q, out_k, out_z

    # The compiled DLPack ABI expects Tensor providers, including for model parameters.
    if isinstance(q_norm_weight, torch.nn.Parameter):
        q_norm_weight = q_norm_weight.detach()
    if isinstance(k_norm_weight, torch.nn.Parameter):
        k_norm_weight = k_norm_weight.detach()
    if isinstance(k_norm_bias, torch.nn.Parameter):
        k_norm_bias = k_norm_bias.detach()
    matrices = (index_q, index_k, index_z, cos_sin_cache)
    vectors = (q_norm_weight, k_norm_weight, k_norm_bias, positions)
    if any(tensor.device != index_q.device for tensor in matrices + vectors) or index_q.device.type != "npu":
        raise ValueError("all inputs must be on the same NPU")
    if any(tensor.stride(1) != 1 for tensor in matrices if tensor.shape[1]):
        raise ValueError("Q/K/Z and the RoPE cache must have contiguous columns")
    if any(tensor.shape != (head_dim,) or tensor.stride(0) != 1 for tensor in vectors[:3]):
        raise ValueError("norm weights and bias must be contiguous vectors of length head_dim")
    if positions.shape != (tokens,) or positions.stride(0) != 1 or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("positions must be a contiguous int32 or int64 vector with one entry per token")
    if rotary_dim and not cos_sin_cache.shape[0]:
        raise ValueError("the RoPE cache must contain at least one row")
    if any(tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32) for tensor in matrices + vectors[:3]):
        raise TypeError("Q/K/Z, norm parameters and RoPE cache must use FP16, BF16 or FP32")

    if (
        tokens >= 256
        and (head_dim, num_k_heads, rotary_dim) == (_FAST_HEAD_DIM, 1, _FAST_ROTARY_DIM)
        and num_q_heads <= _MAX_VECTOR_Q_HEADS
        and all(t.dtype == torch.bfloat16 and t.data_ptr() % 32 == 0 for t in matrices + vectors[:3])
        and all(t.stride(0) >= t.shape[1] and t.stride(0) % 16 == 0 for t in matrices)
    ):
        with torch.npu.device(index_q.device):
            with _COMPILE_LOCK:
                launch = _compile_vector(_DSL_DTYPES[positions.dtype], num_q_heads)
            cores = int(get_platform_info(stream=torch.npu.current_stream()).vector_core_num)
            blocks = min(cores, (tokens + _VECTOR_TILE - 1) // _VECTOR_TILE)
            launch(
                index_q,
                index_k,
                index_z,
                q_norm_weight,
                k_norm_weight,
                k_norm_bias,
                cos_sin_cache,
                positions,
                out_q,
                out_k,
                out_z,
                eps,
                q_norm_weight_bias,
                blocks,
            )
        return out_q, out_k, out_z

    cache = _flat_storage(cos_sin_cache) if rotary_dim else q_norm_weight
    inputs = (
        _flat_storage(index_q),
        _flat_storage(index_k),
        _flat_storage(index_z),
        q_norm_weight,
        k_norm_weight,
        k_norm_bias,
        cache,
        positions,
    )
    tensor_dtypes = tuple(_DSL_DTYPES[tensor.dtype] for tensor in inputs) + (
        dtypes.uint8,
        _DSL_DTYPES[out_k.dtype],
        _DSL_DTYPES[out_z.dtype],
    )
    with torch.npu.device(index_q.device):
        with _COMPILE_LOCK:
            launch = _compile(head_dim, rotary_dim, tensor_dtypes)
        stream = torch.npu.current_stream()
        vector_cores = int(get_platform_info(stream=stream).vector_core_num)
        jobs = tokens * (num_q_heads + num_k_heads)
        blocks = min(vector_cores, (jobs + _WARPS_PER_BLOCK - 1) // _WARPS_PER_BLOCK)
        launch(
            *inputs,
            out_q.view(torch.uint8).flatten(),
            out_k.flatten(),
            out_z.flatten(),
            index_q.stride(0),
            index_k.stride(0),
            index_z.stride(0),
            cos_sin_cache.stride(0),
            num_q_heads,
            num_k_heads,
            eps,
            q_norm_weight_bias,
            blocks,
        )
    return out_q, out_k, out_z
