# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Experimental single-launch Q/K/V preparation for C8 MXFP8 QFA.

This path deliberately requires opt-in while model accuracy and production
serving performance are being validated across supported Ascend 950 setups.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import is_950


@triton.jit
def _mx_fp8_row(values):
    groups = tl.reshape(values.to(tl.float32), (8, 32))
    amax = tl.max(tl.abs(groups), 1)
    # DynamicMxQuant's default scaleAlg=0 uses floor(log2(amax))-emax.
    exponent = tl.floor(tl.log2(tl.maximum(amax, 2.0**-126))).to(tl.int32) - 8 + 127
    exponent = tl.minimum(tl.maximum(exponent, 1), 254)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    normalized = groups / scale[:, None]
    quantized = tl.minimum(tl.maximum(normalized, -448.0), 448.0).to(tl.float8e4nv)
    # CANN encodes an all-zero MX group with scale byte 0.
    stored_exponent = tl.where(amax == 0, 0, exponent)
    return tl.reshape(quantized.to(tl.uint8, bitcast=True), (256,)), stored_exponent.to(tl.uint8)


# The scheduler's token count varies per step; reuse one kernel per layout.
@triton.jit(do_not_specialize=["TOKENS"])
def _fused_c8_mxfp_prep_kernel(
    q_ptr, k_ptr, v_ptr, v_recip_ptr, slots_ptr,
    q_out_ptr, q_scale_ptr, k_cache_ptr, v_cache_ptr, k_scale_cache_ptr,
    Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr, TOKENS,
    K_BLOCK_STRIDE: tl.constexpr, K_HEAD_STRIDE: tl.constexpr, K_DIM_STRIDE: tl.constexpr,
    V_BLOCK_STRIDE: tl.constexpr, V_HEAD_STRIDE: tl.constexpr, V_DIM_STRIDE: tl.constexpr,
    KS_BLOCK_STRIDE: tl.constexpr, KS_HEAD_STRIDE: tl.constexpr,
    KS_SEG_STRIDE: tl.constexpr, KS_GROUP_STRIDE: tl.constexpr,
    KS_FRAG_STRIDE: tl.constexpr, KS_PAIR_STRIDE: tl.constexpr,
    WRITE_KV: tl.constexpr, QSCALE_N2TGD: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, HEAD_DIM)
    group = tl.arange(0, HEAD_DIM // 32)
    if head < Q_HEADS:
        q = tl.load(q_ptr + (token * Q_HEADS + head) * HEAD_DIM + d)
        q_bytes, q_exponents = _mx_fp8_row(q)
        tl.store(q_out_ptr + (token * Q_HEADS + head) * HEAD_DIM + d, q_bytes)
        if QSCALE_N2TGD:
            # N2TGD: [kv_head, token, query_group, head_dim/64, pair].
            kv_head = head // (Q_HEADS // KV_HEADS)
            q_group = head % (Q_HEADS // KV_HEADS)
            scale_base = (kv_head * TOKENS + token) * (Q_HEADS // KV_HEADS) * (HEAD_DIM // 32)
            tl.store(q_scale_ptr + scale_base + q_group * (HEAD_DIM // 32) + group, q_exponents)
        else:
            # TND: [token, query_head, head_dim/64, pair].
            tl.store(q_scale_ptr + (token * Q_HEADS + head) * (HEAD_DIM // 32) + group, q_exponents)
    elif WRITE_KV:
        kv_head = head - Q_HEADS
        # A scheduler slot is int32, but a cache page's byte offset can exceed
        # 2 GiB in long-context serving. Widen before multiplying by strides.
        slot = tl.load(slots_ptr + token).to(tl.int64)
        valid = slot >= 0
        block = tl.maximum(slot, 0) // PAGE_SIZE
        offset = tl.maximum(slot, 0) % PAGE_SIZE
        k = tl.load(k_ptr + (token * KV_HEADS + kv_head) * HEAD_DIM + d)
        k_bytes, k_exponents = _mx_fp8_row(k)
        v = tl.load(v_ptr + (token * KV_HEADS + kv_head) * HEAD_DIM + d).to(tl.float32)
        v_recip = tl.load(v_recip_ptr + kv_head * HEAD_DIM + d).to(tl.float32)
        v_bytes = tl.minimum(tl.maximum(v * v_recip, -448.0), 448.0).to(tl.float8e4nv)
        v_bytes = v_bytes.to(tl.uint8, bitcast=True)
        k_dst = (k_cache_ptr + block * K_BLOCK_STRIDE + kv_head * K_HEAD_STRIDE
                 + (d // 32) * K_DIM_STRIDE + offset * 32 + d % 32)
        v_dst = (v_cache_ptr + block * V_BLOCK_STRIDE + kv_head * V_HEAD_STRIDE
                 + (d // 32) * V_DIM_STRIDE + offset * 32 + d % 32)
        tl.store(k_dst, k_bytes, valid)
        tl.store(v_dst, v_bytes, valid)
        ks_dst = (k_scale_cache_ptr + block * KS_BLOCK_STRIDE + kv_head * KS_HEAD_STRIDE
                  + (offset // 16) * KS_SEG_STRIDE + (group // 2) * KS_GROUP_STRIDE
                  + (offset % 16) * KS_FRAG_STRIDE + (group % 2) * KS_PAIR_STRIDE)
        # The existing K-scale writer maps padded (-1) slots to null block 0.
        tl.store(ks_dst, k_exponents)


def can_fuse_c8_mxfp_prep(query, key, value, v_recip, kv_cache, metadata) -> bool:
    """Limit the draft to the profiled Qwen3.6-35B C8 geometry."""
    if len(kv_cache) != 4 or query.dtype != torch.bfloat16 or query.ndim != 3 or query.device.type != "npu":
        return False
    if not is_950():
        return False
    if metadata.num_actual_tokens <= 0 or query.shape[0] != metadata.num_actual_tokens:
        return False
    if query.shape[1:] != (16, 256) or not query.is_contiguous():
        return False
    if (key is None) != (value is None):
        return False
    if key is not None:
        if key.shape[1:] != (2, 256) or value.shape[1:] != (2, 256):
            return False
        if key.shape[0] != metadata.num_actual_tokens or value.shape[0] != metadata.num_actual_tokens:
            return False
        if key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
            return False
        if not key.is_contiguous() or not value.is_contiguous() or v_recip.numel() != 512:
            return False
        if key.device != query.device or value.device != query.device or v_recip.device != query.device:
            return False
        if not v_recip.is_contiguous() or v_recip.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        if metadata.slot_mapping is None or metadata.slot_mapping.dtype not in (torch.int32, torch.int64):
            return False
        if (
            metadata.slot_mapping.device != query.device
            or metadata.slot_mapping.numel() < metadata.num_actual_tokens
            or metadata.slot_mapping.stride(0) != 1
        ):
            return False
    k_cache, v_cache, ks_cache, _ = kv_cache
    if k_cache.shape[1:] != (2, 8, 512, 32) or v_cache.shape[1:] != (2, 8, 512, 32):
        return False
    if k_cache.stride()[3:] != (32, 1) or v_cache.stride()[3:] != (32, 1):
        return False
    return (
        k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        and ks_cache.dtype == torch.uint8
        and ks_cache.shape[1:] == (2, 32, 4, 16, 2)
    )


def fused_c8_mxfp_prep(query, key, value, v_recip, kv_cache, metadata, *, q_scale_n2tgd: bool = True):
    """Return FP8 Q and QFA-layout descales; write K/V/K scales if owned."""
    tokens = metadata.num_actual_tokens
    write_kv = key is not None and value is not None
    q_out = torch.empty((tokens, 16, 256), dtype=torch.float8_e4m3fn, device=query.device)
    q_scale_shape = (2, tokens, 8, 4, 2) if q_scale_n2tgd else (tokens, 16, 4, 2)
    q_scale_bytes = torch.empty(q_scale_shape, dtype=torch.uint8, device=query.device)
    k_cache, v_cache, ks_cache, _ = kv_cache
    _fused_c8_mxfp_prep_kernel[(tokens, 16 + (2 if write_kv else 0))](
        query, key if write_kv else query, value if write_kv else query,
        v_recip if write_kv else query, metadata.slot_mapping if write_kv else query,
        q_out.view(torch.uint8), q_scale_bytes,
        k_cache.view(torch.uint8), v_cache.view(torch.uint8), ks_cache,
        16, 2, 256, 512, tokens,
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        *ks_cache.stride(), write_kv, q_scale_n2tgd, num_warps=4,
    )
    return q_out, q_scale_bytes.view(torch.float8_e8m0fnu)
