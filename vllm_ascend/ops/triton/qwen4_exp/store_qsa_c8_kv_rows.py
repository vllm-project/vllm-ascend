# SPDX-License-Identifier: Apache-2.0
"""Fused dynamic INT8 K and static per-channel INT8 V paged cache writes for Qwen4Exp GBSA."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_MIN,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_PAGE_SIZE,
    resolve_qsa_kv_layout,
)
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

_INT8_VALUE_MIN = -128.0


@triton.jit(
    do_not_specialize=(
        "k_row_stride",
        "k_head_stride",
        "v_row_stride",
        "v_head_stride",
        "kc_page_stride",
        "kc_token_stride",
        "kc_head_stride",
        "vc_page_stride",
        "vc_token_stride",
        "vc_head_stride",
        "ks_page_stride",
        "ks_token_stride",
        "ks_head_stride",
        "num_rows",
        "capacity",
    )
)
def _store_c8_kv_rows(
    keys,
    values,
    slots,
    key_codes,
    value_codes,
    key_scales,
    v_scale,
    k_row_stride,
    k_head_stride,
    k_dim_stride,
    v_row_stride,
    v_head_stride,
    v_dim_stride,
    kc_page_stride,
    kc_token_stride,
    kc_head_stride,
    vc_page_stride,
    vc_token_stride,
    vc_head_stride,
    ks_page_stride,
    ks_token_stride,
    ks_head_stride,
    num_rows,
    capacity,
    PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN_DIM: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    VALUE_MIN: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    dim = tl.arange(0, BLOCK)
    dmask = dim < DIM
    total = num_rows * HEADS
    if HEADS == 1:
        vs_cached = tl.load(v_scale + dim) if EVEN_DIM else tl.load(v_scale + dim, dmask, other=1)
    for idx in range(tl.program_id(0), total, tl.num_programs(0)):
        head = idx % HEADS
        row = idx // HEADS
        slot = tl.load(slots + row).to(tl.int64)
        if (slot >= 0) & (slot < capacity):
            page = slot // PAGE
            token = slot % PAGE
            k_src = row.to(tl.int64) * k_row_stride + head * k_head_stride
            v_src = row.to(tl.int64) * v_row_stride + head * v_head_stride
            kc_dst = page * kc_page_stride + token * kc_token_stride + head * kc_head_stride
            vc_dst = page * vc_page_stride + token * vc_token_stride + head * vc_head_stride
            if EVEN_DIM:
                k_val = tl.load(keys + k_src + dim * k_dim_stride).to(tl.float32)
                k_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(k_val), 0), QUANT_MAX), SCALE_MIN)
                k_q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(k_val, k_sc))
                k_q = tl.minimum(tl.maximum(k_q, -QUANT_MAX), QUANT_MAX).to(tl.int8)
                tl.store(key_codes + kc_dst + dim, k_q)
                tl.store(
                    key_scales + page * ks_page_stride + token * ks_token_stride + head * ks_head_stride,
                    k_sc,
                )
                v_val = tl.load(values + v_src + dim * v_dim_stride).to(tl.float32)
                vs_row = vs_cached if HEADS == 1 else tl.load(v_scale + head * DIM + dim)
                v_q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(v_val, vs_row))
                v_q = tl.minimum(tl.maximum(v_q, VALUE_MIN), QUANT_MAX).to(tl.int8)
                tl.store(value_codes + vc_dst + dim, v_q)
            else:
                k_val = tl.load(keys + k_src + dim * k_dim_stride, dmask, other=0).to(tl.float32)
                k_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(k_val), 0), QUANT_MAX), SCALE_MIN)
                k_q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(k_val, k_sc))
                k_q = tl.minimum(tl.maximum(k_q, -QUANT_MAX), QUANT_MAX).to(tl.int8)
                tl.store(key_codes + kc_dst + dim, k_q, dmask)
                tl.store(
                    key_scales + page * ks_page_stride + token * ks_token_stride + head * ks_head_stride,
                    k_sc,
                )
                v_val = tl.load(values + v_src + dim * v_dim_stride, dmask, other=0).to(tl.float32)
                vs_row = vs_cached if HEADS == 1 else tl.load(v_scale + head * DIM + dim, dmask, other=1)
                v_q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(v_val, vs_row))
                v_q = tl.minimum(tl.maximum(v_q, VALUE_MIN), QUANT_MAX).to(tl.int8)
                tl.store(value_codes + vc_dst + dim, v_q, dmask)


def store_qsa_c8_kv_rows(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    slots: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    """Fuse dynamic INT8 K (with FP32 scale) and static per-channel INT8 V cache writes (NHD or HND)."""
    slots = slots.reshape(-1)
    updates = min(slots.shape[0], keys.shape[0])
    if not updates:
        return
    heads, layout_kv = resolve_qsa_kv_layout(key_cache)
    if layout_kv == "PA_BNBD":
        kc_page_stride, kc_head_stride, kc_token_stride = key_cache.stride()[:3]
        vc_page_stride, vc_head_stride, vc_token_stride = value_cache.stride()[:3]
    else:
        kc_page_stride, kc_token_stride, kc_head_stride = key_cache.stride()[:3]
        vc_page_stride, vc_token_stride, vc_head_stride = value_cache.stride()[:3]
    ks_page_stride, ks_head_stride, ks_token_stride = key_scales.stride()[:3]
    dim = key_cache.shape[-1]
    block = triton.next_power_of_2(dim)
    cores = min(updates * heads, get_vectorcore_num())
    _store_c8_kv_rows[(cores,)](
        keys,
        values,
        slots,
        key_cache,
        value_cache,
        key_scales,
        v_scale,
        *keys.stride(),
        *values.stride(),
        kc_page_stride,
        kc_token_stride,
        kc_head_stride,
        vc_page_stride,
        vc_token_stride,
        vc_head_stride,
        ks_page_stride,
        ks_token_stride,
        ks_head_stride,
        updates,
        key_cache.shape[0] * GBSA_PAGE_SIZE,
        PAGE=GBSA_PAGE_SIZE,
        HEADS=heads,
        DIM=dim,
        BLOCK=block,
        EVEN_DIM=dim == block,
        QUANT_MAX=float(INT8_C8_QUANT_MAX),
        VALUE_MIN=_INT8_VALUE_MIN,
        SCALE_MIN=INT8_C8_SCALE_MIN,
        num_warps=4,
    )
