# SPDX-License-Identifier: Apache-2.0
"""Fused dynamic INT8 K and static per-channel INT8 V paged cache writes for Qwen4Exp GBSA."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_MIN,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.qsa import _prepare_qsa_store_source_row_map
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import resolve_qsa_kv_layout
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

_INT8_VALUE_MIN = -128.0


@triton.jit(
    do_not_specialize=(
        "slot_stride",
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
        "source_rows",
        "capacity",
    )
)
def _store_c8_kv_rows(
    keys,
    values,
    slots,
    source_row_map,
    key_codes,
    value_codes,
    key_scales,
    v_scale,
    slot_stride,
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
    source_rows,
    capacity,
    PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN_DIM: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    VALUE_MIN: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    USE_SOURCE_ROW_MAP: tl.constexpr,
):
    dim = tl.arange(0, BLOCK)
    dmask = dim < DIM
    total = num_rows * HEADS
    if HEADS == 1:
        vs_cached = tl.load(v_scale + dim) if EVEN_DIM else tl.load(v_scale + dim, dmask, other=1)
    for idx in range(tl.program_id(0), total, tl.num_programs(0)):
        head = idx % HEADS
        row = (idx // HEADS).to(tl.int64)
        slot = tl.load(slots + row * slot_stride).to(tl.int64)
        src_row = row
        if USE_SOURCE_ROW_MAP:
            src_row = tl.load(source_row_map + row).to(tl.int64)
        if (slot >= 0) & (slot < capacity) & (src_row >= 0) & (src_row < source_rows):
            page = slot // PAGE
            token = slot % PAGE
            k_src = src_row * k_row_stride + head * k_head_stride
            v_src = src_row * v_row_stride + head * v_head_stride
            kc_dst = page * kc_page_stride + token * kc_token_stride + head * kc_head_stride
            vc_dst = page * vc_page_stride + token * vc_token_stride + head * vc_head_stride
            if EVEN_DIM:
                k_val = tl.load(keys + k_src + dim * k_dim_stride).to(tl.float32)
                k_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(k_val), 0), QUANT_MAX), SCALE_MIN)
                k_q = round_c8_symmetric(k_val, k_sc)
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
                k_q = round_c8_symmetric(k_val, k_sc)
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
    *,
    source_row_map: torch.Tensor | None = None,
) -> None:
    """Fuse dynamic INT8 K (with FP32 scale) and static per-channel INT8 V cache writes."""
    slots = slots.reshape(-1)
    source_rows = min(keys.shape[0], values.shape[0])
    source_row_map, updates = _prepare_qsa_store_source_row_map(
        source_row_map,
        logical_rows=slots.shape[0],
        source_rows=source_rows,
        device=keys.device,
    )
    if not updates:
        return
    if key_scales.ndim == 4 and key_scales.shape[-1] == 1:
        key_scales = key_scales.squeeze(-1)
    # Normalize strides only. The kernel addresses (page, token, head) directly.
    if resolve_qsa_kv_layout(key_cache)[1] == "PA_BNBD":
        key_cache = key_cache.transpose(1, 2)
        value_cache = value_cache.transpose(1, 2)
    scales_view = key_scales.transpose(1, 2)
    heads = key_cache.shape[2]
    dim = key_cache.shape[-1]
    if keys.ndim == 2:
        keys = keys.unflatten(1, (heads, dim))
    if values.ndim == 2:
        values = values.unflatten(1, (heads, dim))
    block = triton.next_power_of_2(dim)
    cores = min(updates * heads, get_vectorcore_num())
    _store_c8_kv_rows[(cores,)](
        keys,
        values,
        slots,
        slots if source_row_map is None else source_row_map,
        key_cache,
        value_cache,
        scales_view,
        v_scale,
        slots.stride(0),
        *keys.stride(),
        *values.stride(),
        *key_cache.stride()[:3],
        *value_cache.stride()[:3],
        *scales_view.stride(),
        updates,
        source_rows,
        key_cache.shape[0] * key_cache.shape[1],
        PAGE=key_cache.shape[1],
        HEADS=heads,
        DIM=dim,
        BLOCK=block,
        EVEN_DIM=dim == block,
        QUANT_MAX=float(INT8_C8_QUANT_MAX),
        VALUE_MIN=_INT8_VALUE_MIN,
        SCALE_MIN=INT8_C8_SCALE_MIN,
        USE_SOURCE_ROW_MAP=source_row_map is not None,
        num_warps=4,
    )
