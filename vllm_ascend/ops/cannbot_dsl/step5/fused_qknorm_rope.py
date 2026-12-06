# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in this directory for the full text of the license.

"""Fused Step5 Q/K RMSNorm, partial NeoX RoPE and bit-exact V copy."""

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

__all__ = ["fused_qknorm_rope"]

HEAD_DIM = 192
EPS = 1e-5
NORM_WEIGHT_BIAS = 1.0
_WARP = 32
_WARPS_PER_BLOCK = 4
_GROUPS = HEAD_DIM // _WARP
_COMPILE_LOCK = Lock()
_COEFFICIENT_DTYPES = {
    torch.bfloat16: dtypes.bfloat16,
    torch.float16: dtypes.float16,
    torch.float32: dtypes.float32,
}
_INDEX_DTYPES = {torch.int32: dtypes.int32, torch.int64: dtypes.int64}


@jit
def _warp_sum(value):
    value = value + simt.shfl_xor(value, 16)
    value = value + simt.shfl_xor(value, 8)
    value = value + simt.shfl_xor(value, 4)
    value = value + simt.shfl_xor(value, 2)
    return value + simt.shfl_xor(value, 1)


@jit
def _normalize(value, weight, dim, inv_rms, weight_bias):
    scaled = value * inv_rms * (dtypes.float32(weight[dim]) + weight_bias)
    return dtypes.float32(dtypes.bfloat16(scaled))


@jit
def _norm_head(
    qkv,
    weight,
    cos,
    sin,
    out,
    src,
    dst,
    cache_row,
    lane,
    rotary_pairs,
    eps,
    weight_bias,
):
    # Each lane owns six elements and reuses these registers for the stores.
    values = (
        dtypes.float32(qkv[src + lane]),
        dtypes.float32(qkv[src + lane + _WARP]),
        dtypes.float32(qkv[src + lane + 2 * _WARP]),
        dtypes.float32(qkv[src + lane + 3 * _WARP]),
        dtypes.float32(qkv[src + lane + 4 * _WARP]),
        dtypes.float32(qkv[src + lane + 5 * _WARP]),
    )
    sum_squares = dtypes.float32(0.0)
    for group in range_constexpr(_GROUPS):
        value = values[group]
        sum_squares = simt.fma(value, value, sum_squares)
    inv_rms = simt.rsqrt(_warp_sum(sum_squares) / HEAD_DIM + eps)

    if const_expr(rotary_pairs % _WARP == 0):
        pair_groups = rotary_pairs // _WARP
        for group in range_constexpr(pair_groups):
            dim = lane + group * _WARP
            real = _normalize(values[group], weight, dim, inv_rms, weight_bias)
            imag = _normalize(
                values[group + pair_groups],
                weight,
                dim + rotary_pairs,
                inv_rms,
                weight_bias,
            )
            cos_value = dtypes.float32(cos[cache_row + dim])
            sin_value = dtypes.float32(sin[cache_row + dim])
            out[dst + dim] = dtypes.bfloat16(real * cos_value - imag * sin_value)
            out[dst + dim + rotary_pairs] = dtypes.bfloat16(simt.fma(real, sin_value, imag * cos_value))
        for group in range_constexpr(2 * pair_groups, _GROUPS):
            dim = lane + group * _WARP
            out[dst + dim] = dtypes.bfloat16(_normalize(values[group], weight, dim, inv_rms, weight_bias))
    else:
        for group in range_constexpr(_GROUPS):
            dim = lane + group * _WARP
            value = _normalize(values[group], weight, dim, inv_rms, weight_bias)
            if dim < rotary_pairs:
                partner = dim + rotary_pairs
                imag = _normalize(
                    dtypes.float32(qkv[src + partner]),
                    weight,
                    partner,
                    inv_rms,
                    weight_bias,
                )
                value = value * dtypes.float32(cos[cache_row + dim]) - imag * dtypes.float32(sin[cache_row + dim])
            elif dim < 2 * rotary_pairs:
                partner = dim - rotary_pairs
                real = _normalize(
                    dtypes.float32(qkv[src + partner]),
                    weight,
                    partner,
                    inv_rms,
                    weight_bias,
                )
                value = simt.fma(
                    real,
                    dtypes.float32(sin[cache_row + partner]),
                    value * dtypes.float32(cos[cache_row + partner]),
                )
            out[dst + dim] = dtypes.bfloat16(value)


@kernel
class _FusedQKNormRoPE:
    def __init__(self, q_heads, kv_heads, rotary_pairs):
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.rotary_pairs = rotary_pairs
        self.norm_heads = q_heads + kv_heads

    def __call__(
        self,
        qkv: Tensor,
        q_weight: Tensor,
        k_weight: Tensor,
        cos: Tensor,
        sin: Tensor,
        positions: Tensor,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        qkv_stride: dtypes.int64,
        cache_stride: dtypes.int64,
        eps: dtypes.float32,
        weight_bias: dtypes.float32,
        blocks: dtypes.int32,
    ):
        tokens = dtypes.int32(positions.shape[0])
        with vf(mode="simt", thread=_WARP * _WARPS_PER_BLOCK):
            thread = dtypes.int32(simt.thread_idx()[0])
            lane = thread % _WARP
            warp = dtypes.int32(simt.block_idx()[0]) * _WARPS_PER_BLOCK + thread // _WARP
            for job in range(warp, tokens * self.norm_heads, blocks * _WARPS_PER_BLOCK):
                token = dtypes.int64(job // self.norm_heads)
                head = job % self.norm_heads
                src = token * qkv_stride + head * HEAD_DIM
                cache_row = dtypes.int64(0)
                if const_expr(self.rotary_pairs > 0):
                    cache_row = dtypes.int64(positions[token]) * cache_stride
                if head < self.q_heads:
                    dst = (token * self.q_heads + head) * HEAD_DIM
                    _norm_head(
                        qkv,
                        q_weight,
                        cos,
                        sin,
                        q,
                        src,
                        dst,
                        cache_row,
                        lane,
                        self.rotary_pairs,
                        eps,
                        weight_bias,
                    )
                else:
                    dst = (token * self.kv_heads + head - self.q_heads) * HEAD_DIM
                    _norm_head(
                        qkv,
                        k_weight,
                        cos,
                        sin,
                        k,
                        src,
                        dst,
                        cache_row,
                        lane,
                        self.rotary_pairs,
                        eps,
                        weight_bias,
                    )
                    for group in range_constexpr(_GROUPS):
                        dim = lane + group * _WARP
                        v[dst + dim] = qkv[src + self.kv_heads * HEAD_DIM + dim]


class _Launch:
    def __init__(self, q_heads, kv_heads, rotary_pairs):
        self.kernel = _FusedQKNormRoPE(q_heads, kv_heads, rotary_pairs)

    @host
    def run(
        self,
        qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        positions,
        q,
        k,
        v,
        qkv_stride,
        cache_stride,
        eps,
        weight_bias,
        blocks,
    ):
        self.kernel[blocks](
            qkv,
            q_weight,
            k_weight,
            cos,
            sin,
            positions,
            q,
            k,
            v,
            qkv_stride,
            cache_stride,
            eps,
            weight_bias,
            blocks,
        )


@lru_cache(maxsize=32)
def _compile(q_heads, kv_heads, rotary_pairs, tensor_dtypes):
    names = ("QKV", "Q_WEIGHT", "K_WEIGHT", "COS", "SIN", "TOKENS", "Q", "K", "V")
    specs = [TensorSpec((Dim(name, min=1),), dtype) for name, dtype in zip(names, tensor_dtypes)]
    return dsl_compile(
        _Launch(q_heads, kv_heads, rotary_pairs).run,
        *specs,
        dtypes.int64,
        dtypes.int64,
        dtypes.float32,
        dtypes.float32,
        dtypes.int32,
    )


_VECTOR_LANES = 64
_VECTOR_TILE = 8
_MAX_VECTOR_Q_HEADS = 16
_VECTOR_ROTARY_PAIRS = (32, 64, 96)
_VECTOR_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)


@jit
def _load_bf16(tensor, offset, mask):
    packed = rr.vload_unpack(tensor, offset, unpack_mode=rr.UnpackMode.B16_TO_B32)
    return rr.vcast(packed, dtypes.float32, mask=mask)


@jit
def _store_bf16(tensor, offset, value, mask):
    rr.vstore_pack(
        tensor,
        offset,
        rr.vcast(value, dtypes.bfloat16, mask=mask),
        mask,
        pack_mode=rr.PackMode.B32_TO_B16,
    )


@jit
def _vector_norm(x, weight, offset, rstd, bias, mask):
    if const_expr(weight.dtype == dtypes.float32):
        gamma = rr.vload(weight, offset)
    else:
        gamma = _load_bf16(weight, offset, mask)
    gamma = rr.vadds(gamma, bias, mask=mask)
    return rr.vmul(rr.vmul(x, rstd, mask=mask), gamma, mask=mask)


@jit
def _round_bf16(value, mask):
    return rr.vcast(rr.vcast(value, dtypes.bfloat16, mask=mask), dtypes.float32, mask=mask)


@jit
def _rotate_vector(data, offset, weight, cos_buf, sin_buf, rope_offset, pair_offset, rotary_pairs, rstd, bias, mask):
    real = _load_bf16(data, offset + pair_offset, mask)
    imag = _load_bf16(data, offset + rotary_pairs + pair_offset, mask)
    real = _round_bf16(_vector_norm(real, weight, pair_offset, rstd, bias, mask), mask)
    imag = _round_bf16(_vector_norm(imag, weight, rotary_pairs + pair_offset, rstd, bias, mask), mask)
    cos = _load_bf16(cos_buf, rope_offset + pair_offset, mask)
    sin = _load_bf16(sin_buf, rope_offset + pair_offset, mask)
    real_out = rr.vsub(rr.vmul(real, cos, mask=mask), rr.vmul(imag, sin, mask=mask), mask=mask)
    imag_out = rr.vadd(rr.vmul(real, sin, mask=mask), rr.vmul(imag, cos, mask=mask), mask=mask)
    _store_bf16(data, offset + pair_offset, real_out, mask)
    _store_bf16(data, offset + rotary_pairs + pair_offset, imag_out, mask)


@jit
def _vector_norm_rope(data, offset, weight, cos_buf, sin_buf, rope_offset, rotary_pairs, eps, bias, mask, lane0):
    real = _load_bf16(data, offset, mask)
    imag = _load_bf16(data, offset + _VECTOR_LANES, mask)
    tail = _load_bf16(data, offset + 2 * _VECTOR_LANES, mask)
    squares = rr.vadd(rr.vmul(real, real, mask=mask), rr.vmul(imag, imag, mask=mask), mask=mask)
    squares = rr.vadd(squares, rr.vmul(tail, tail, mask=mask), mask=mask)
    total = rr.vreduce_sum(squares, mask=mask)
    variance = rr.vadds(rr.vmuls(total, 1.0 / HEAD_DIM, mask=lane0), eps, mask=lane0)
    scale = rr.vdiv(
        rr.vdups(1.0, dtypes.float32, mask=lane0),
        rr.vsqrt(variance, mask=lane0),
        mask=lane0,
    )
    rstd = rr.vdup(scale, mask=mask)

    if const_expr(rotary_pairs < _VECTOR_LANES):
        # The first register contains both halves of the rotary prefix.
        rope_mask = rr.update_mask(rotary_pairs, elem_bits=32)[0]
        _rotate_vector(data, offset, weight, cos_buf, sin_buf, rope_offset, 0, rotary_pairs, rstd, bias, rope_mask)
        imag = _vector_norm(imag, weight, _VECTOR_LANES, rstd, bias, mask)
        tail = _vector_norm(tail, weight, 2 * _VECTOR_LANES, rstd, bias, mask)
        _store_bf16(data, offset + _VECTOR_LANES, imag, mask)
        _store_bf16(data, offset + 2 * _VECTOR_LANES, tail, mask)
    elif const_expr(rotary_pairs == _VECTOR_LANES):
        real = _round_bf16(_vector_norm(real, weight, 0, rstd, bias, mask), mask)
        imag = _round_bf16(_vector_norm(imag, weight, _VECTOR_LANES, rstd, bias, mask), mask)
        tail = _vector_norm(tail, weight, 2 * _VECTOR_LANES, rstd, bias, mask)
        cos = _load_bf16(cos_buf, rope_offset, mask)
        sin = _load_bf16(sin_buf, rope_offset, mask)
        real_out = rr.vsub(rr.vmul(real, cos, mask=mask), rr.vmul(imag, sin, mask=mask), mask=mask)
        imag_out = rr.vadd(rr.vmul(real, sin, mask=mask), rr.vmul(imag, cos, mask=mask), mask=mask)
        _store_bf16(data, offset, real_out, mask)
        _store_bf16(data, offset + _VECTOR_LANES, imag_out, mask)
        _store_bf16(data, offset + 2 * _VECTOR_LANES, tail, mask)
    else:
        # Process the last 32 pairs first. The unpack loads overlap the
        # first pair group, so only their first 32 elements participate.
        tail_mask = rr.update_mask(rotary_pairs - _VECTOR_LANES, elem_bits=32)[0]
        _rotate_vector(
            data, offset, weight, cos_buf, sin_buf, rope_offset, _VECTOR_LANES, rotary_pairs, rstd, bias, tail_mask
        )
        _rotate_vector(data, offset, weight, cos_buf, sin_buf, rope_offset, 0, rotary_pairs, rstd, bias, mask)


@kernel
class _QKNormVectorKernel:
    def __init__(self, q_heads, rotary_pairs):
        self.q_heads = q_heads
        self.q_width = q_heads * HEAD_DIM
        self.packed_width = self.q_width + 2 * HEAD_DIM
        self.rotary_pairs = rotary_pairs
        self.rope_stride = ((rotary_pairs + _VECTOR_LANES - 1) // _VECTOR_LANES) * _VECTOR_LANES

    def __call__(
        self,
        qkv: Tensor,
        q_weight: Tensor,
        k_weight: Tensor,
        cos: Tensor,
        sin: Tensor,
        positions: Tensor,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        eps: dtypes.float32,
        bias: dtypes.float32,
    ):
        data = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((_VECTOR_TILE, self.packed_width)))
        cos_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((_VECTOR_TILE, self.rope_stride)))
        sin_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((_VECTOR_TILE, self.rope_stride)))
        qw = Buffer(MemLoc.UB, q_weight.dtype, make_layout((HEAD_DIM + _VECTOR_LANES,)))
        kw = Buffer(MemLoc.UB, k_weight.dtype, make_layout((HEAD_DIM + _VECTOR_LANES,)))
        mem_copy(qw[:HEAD_DIM], q_weight)
        mem_copy(kw[:HEAD_DIM], k_weight)
        tokens = qkv.shape[0]
        block = get_block_idx()
        blocks = get_block_num()
        for start in range(block * _VECTOR_TILE, tokens, blocks * _VECTOR_TILE):
            rows = min(_VECTOR_TILE, tokens - start)
            mem_copy(data[:rows, None], qkv[start : start + rows, None])
            for row in range(rows):
                position = positions[start + row]
                mem_copy(cos_ub[row : row + 1, : self.rotary_pairs], cos[position : position + 1, None])
                mem_copy(sin_ub[row : row + 1, : self.rotary_pairs], sin[position : position + 1, None])
            with vf(mode="simd"):
                mask = rr.full_mask()
                lane0 = rr.update_mask(1, elem_bits=32)[0]
                for row in range(rows):
                    rope_offset = row * self.rope_stride
                    base = row * self.packed_width
                    for head in range(self.q_heads):
                        _vector_norm_rope(
                            data,
                            base + head * HEAD_DIM,
                            qw,
                            cos_ub,
                            sin_ub,
                            rope_offset,
                            self.rotary_pairs,
                            eps,
                            bias,
                            mask,
                            lane0,
                        )
                    _vector_norm_rope(
                        data,
                        base + self.q_width,
                        kw,
                        cos_ub,
                        sin_ub,
                        rope_offset,
                        self.rotary_pairs,
                        eps,
                        bias,
                        mask,
                        lane0,
                    )
            mem_copy(q[start : start + rows, None], data[:rows, : self.q_width])
            mem_copy(
                k[start : start + rows, None],
                data[:rows, self.q_width : self.q_width + HEAD_DIM],
            )
            mem_copy(v[start : start + rows, None], data[:rows, self.q_width + HEAD_DIM :])


class _VectorLaunch:
    def __init__(self, q_heads, rotary_pairs):
        self.kernel = _QKNormVectorKernel(q_heads, rotary_pairs)

    @host
    def run(self, qkv, q_weight, k_weight, cos, sin, positions, q, k, v, eps, bias, blocks):
        self.kernel[blocks](qkv, q_weight, k_weight, cos, sin, positions, q, k, v, eps, bias)


@lru_cache(maxsize=32)
def _compile_vector(position_dtype, weight_dtype, q_heads, rotary_pairs):
    t, cache = Dim("T", min=1), Dim("CACHE", min=1)
    bf16 = dtypes.bfloat16
    q_width = q_heads * HEAD_DIM
    packed_width = q_width + 2 * HEAD_DIM
    qkv_stride = Dim("QKV_STRIDE", min=packed_width, multiple_of=16)
    cache_stride = Dim("ROPE_STRIDE", min=rotary_pairs, multiple_of=16)
    return dsl_compile(
        _VectorLaunch(q_heads, rotary_pairs).run,
        TensorSpec((t, packed_width), bf16, stride=(qkv_stride, 1)),
        TensorSpec((HEAD_DIM,), weight_dtype),
        TensorSpec((HEAD_DIM,), weight_dtype),
        TensorSpec((cache, rotary_pairs), bf16, stride=(cache_stride, 1)),
        TensorSpec((cache, rotary_pairs), bf16, stride=(cache_stride, 1)),
        TensorSpec((t,), position_dtype),
        TensorSpec((t, q_width), bf16),
        TensorSpec((t, HEAD_DIM), bf16),
        TensorSpec((t, HEAD_DIM), bf16),
        dtypes.float32,
        dtypes.float32,
        dtypes.int32,
    )


def _flat_storage(tensor):
    span = (tensor.shape[0] - 1) * tensor.stride(0) + tensor.shape[1]
    return tensor.as_strided((span,), (1,))


def _fused_qknorm_rope_impl(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    rotary_pairs: int,
    eps: float = EPS,
    norm_weight_bias: float = NORM_WEIGHT_BIAS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize packed BF16 Q/K and rotate the first 2 * rotary_pairs dimensions."""
    if head_dim != HEAD_DIM:
        raise ValueError(f"head_dim must be {HEAD_DIM}, got {head_dim}")
    if num_q_heads <= 0 or num_kv_heads <= 0:
        raise ValueError("the number of Q and KV heads must be positive")
    if not 0 <= rotary_pairs <= HEAD_DIM // 2:
        raise ValueError("rotary_pairs must be between 0 and head_dim // 2")
    q_width, kv_width = num_q_heads * HEAD_DIM, num_kv_heads * HEAD_DIM
    if qkv.ndim != 2 or qkv.shape[1] != q_width + 2 * kv_width or qkv.stride(1) != 1:
        raise ValueError("qkv must be a packed [tokens, Q + K + V] matrix with contiguous columns")
    if qkv.dtype != torch.bfloat16:
        raise TypeError("qkv must be BF16")
    tokens = qkv.shape[0]
    q = qkv.new_empty((tokens, q_width))
    k = qkv.new_empty((tokens, kv_width))
    v = qkv.new_empty((tokens, kv_width))
    if tokens == 0:
        return q, k, v

    # The compiled DLPack ABI expects Tensor providers, including for model parameters.
    if isinstance(q_weight, torch.nn.Parameter):
        q_weight = q_weight.detach()
    if isinstance(k_weight, torch.nn.Parameter):
        k_weight = k_weight.detach()
    coefficients = (q_weight, k_weight, cos, sin)
    if qkv.device.type != "npu" or any(t.device != qkv.device for t in (*coefficients, positions)):
        raise ValueError("all inputs must be on the same NPU")
    if any(t.dtype not in _COEFFICIENT_DTYPES for t in coefficients):
        raise TypeError("weights and RoPE tables must use FP16, BF16 or FP32")
    if any(t.shape != (HEAD_DIM,) or t.stride(0) != 1 for t in coefficients[:2]):
        raise ValueError("norm weights must be contiguous vectors of length head_dim")
    if positions.shape != (tokens,) or positions.stride(0) != 1 or positions.dtype not in _INDEX_DTYPES:
        raise ValueError("positions must be a contiguous int32 or int64 vector of length tokens")
    if rotary_pairs and (
        cos.ndim != 2
        or sin.shape != cos.shape
        or cos.shape[0] == 0
        or cos.shape[1] < rotary_pairs
        or cos.stride(1) != 1
        or sin.stride(1) != 1
        or cos.stride(0) != sin.stride(0)
    ):
        raise ValueError("cos and sin must have matching layouts with at least rotary_pairs columns")
    if rotary_pairs and cos.shape[1] > rotary_pairs:
        cos = cos[:, :rotary_pairs]
        sin = sin[:, :rotary_pairs]

    if (
        tokens >= 256
        and num_q_heads <= _MAX_VECTOR_Q_HEADS
        and num_kv_heads == 1
        and rotary_pairs in _VECTOR_ROTARY_PAIRS
        and all(t.stride(0) >= t.shape[1] and t.stride(0) % 16 == 0 for t in (qkv, cos, sin))
        and q_weight.dtype == k_weight.dtype
        and q_weight.dtype in _VECTOR_WEIGHT_DTYPES
        and cos.dtype == sin.dtype == torch.bfloat16
        and all(t.data_ptr() % 32 == 0 for t in (qkv, *coefficients))
    ):
        with torch.npu.device(qkv.device):
            with _COMPILE_LOCK:
                launch = _compile_vector(
                    _INDEX_DTYPES[positions.dtype],
                    _COEFFICIENT_DTYPES[q_weight.dtype],
                    num_q_heads,
                    rotary_pairs,
                )
            cores = int(get_platform_info(stream=torch.npu.current_stream()).vector_core_num)
            blocks = min(cores, (tokens + _VECTOR_TILE - 1) // _VECTOR_TILE)
            launch(
                qkv,
                q_weight,
                k_weight,
                cos,
                sin,
                positions,
                q,
                k,
                v,
                eps,
                norm_weight_bias,
                blocks,
            )
        return q, k, v

    cache_stride = cos.stride(0) if rotary_pairs else 0
    cos_data, sin_data = (_flat_storage(cos), _flat_storage(sin)) if rotary_pairs else (q_weight, q_weight)
    tensor_dtypes = (
        dtypes.bfloat16,
        *(_COEFFICIENT_DTYPES[t.dtype] for t in (q_weight, k_weight, cos_data, sin_data)),
        _INDEX_DTYPES[positions.dtype],
        dtypes.bfloat16,
        dtypes.bfloat16,
        dtypes.bfloat16,
    )
    with torch.npu.device(qkv.device):
        with _COMPILE_LOCK:
            launch = _compile(num_q_heads, num_kv_heads, rotary_pairs, tensor_dtypes)
        cores = int(get_platform_info(stream=torch.npu.current_stream()).vector_core_num)
        jobs = tokens * (num_q_heads + num_kv_heads)
        blocks = min(cores, (jobs + _WARPS_PER_BLOCK - 1) // _WARPS_PER_BLOCK)
        launch(
            _flat_storage(qkv),
            q_weight,
            k_weight,
            cos_data,
            sin_data,
            positions,
            q.view(-1),
            k.view(-1),
            v.view(-1),
            qkv.stride(0),
            cache_stride,
            eps,
            norm_weight_bias,
            blocks,
        )
    return q, k, v


fused_qknorm_rope = _fused_qknorm_rope_impl
