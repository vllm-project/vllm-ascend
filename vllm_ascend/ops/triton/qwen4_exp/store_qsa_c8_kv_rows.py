# SPDX-License-Identifier: Apache-2.0
"""Fused dynamic INT8 K and static per-channel INT8 V paged cache writes for Qwen4Exp GBSA."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_MIN,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import resolve_qsa_kv_layout
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

_INT8_VALUE_MIN = -128.0


def _normalize_v_scale(v_scale: torch.Tensor, heads: int, dim: int) -> tuple[torch.Tensor, int]:
    """Validate v_scale shape, ensure unit inner stride, and return (tensor, head_stride)."""
    if v_scale.ndim == 1:
        if v_scale.shape[0] == dim:
            scale = v_scale.contiguous() if v_scale.stride(0) != 1 else v_scale
            return scale, 0
        if v_scale.shape[0] == heads * dim:
            scale = v_scale.contiguous() if v_scale.stride(0) != 1 else v_scale
            return scale, dim
    elif v_scale.ndim == 2 and v_scale.shape[1] == dim:
        if v_scale.shape[0] == heads:
            scale = v_scale.contiguous() if v_scale.stride(1) != 1 else v_scale
            return scale, scale.stride(0)
        if v_scale.shape[0] == 1:
            scale = v_scale.contiguous() if v_scale.stride(1) != 1 else v_scale
            return scale, 0
    raise ValueError(
        f"store_qsa_c8_kv_rows: v_scale must have shape ({heads}, {dim}), (1, {dim}), "
        f"({dim},), or ({heads * dim},), got {tuple(v_scale.shape)}"
    )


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
        "vs_head_stride",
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
    vs_head_stride,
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
        slot = tl.load(slots + row.to(tl.int64) * slot_stride).to(tl.int64)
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
                k_q = round_c8_symmetric(k_val, k_sc)
                k_q = tl.minimum(tl.maximum(k_q, -QUANT_MAX), QUANT_MAX).to(tl.int8)
                tl.store(key_codes + kc_dst + dim, k_q)
                tl.store(
                    key_scales + page * ks_page_stride + token * ks_token_stride + head * ks_head_stride,
                    k_sc,
                )
                v_val = tl.load(values + v_src + dim * v_dim_stride).to(tl.float32)
                vs_row = vs_cached if HEADS == 1 else tl.load(v_scale + head.to(tl.int64) * vs_head_stride + dim)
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
                vs_row = (
                    vs_cached
                    if HEADS == 1
                    else tl.load(v_scale + head.to(tl.int64) * vs_head_stride + dim, dmask, other=1)
                )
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
    """Fuse dynamic INT8 K (with FP32 scale) and static per-channel INT8 V cache writes."""
    slots = slots.reshape(-1)
    updates = min(slots.shape[0], keys.shape[0])
    if not updates:
        return
    if key_scales.ndim == 4 and key_scales.shape[-1] == 1:
        key_scales = key_scales.squeeze(-1)
    # Normalize strides only. The kernel addresses (page, token, head) directly.
    if resolve_qsa_kv_layout(key_cache)[1] == "PA_BNBD":
        key_cache = key_cache.transpose(1, 2)
        value_cache = value_cache.transpose(1, 2)
    scales_view = key_scales.transpose(1, 2)
    page_size = key_cache.shape[1]
    heads = key_cache.shape[2]
    dim = key_cache.shape[-1]
    capacity = key_cache.shape[0] * page_size
    v_scale, vs_head_stride = _normalize_v_scale(v_scale, heads, dim)
    block = triton.next_power_of_2(dim)
    cores = min(updates * keys.shape[1], get_vectorcore_num())

    # On unit last-dimension cache strides (the production path), write directly
    # into the paged cache with contiguous vector DMA and zero host sync.
    # For non-unit last-dimension strides (e.g. interleaved byte views), stage
    # through contiguous pages and scatter via PyTorch to avoid triton-ascend's
    # strided INT8 vector-store lowering issue while keeping PAGE identical.
    if key_cache.stride(-1) != 1 or value_cache.stride(-1) != 1:
        stage_pages = (updates + page_size - 1) // page_size
        kc_stage = torch.empty((stage_pages, page_size, heads, dim), dtype=key_cache.dtype, device=key_cache.device)
        vc_stage = torch.empty((stage_pages, page_size, heads, dim), dtype=value_cache.dtype, device=value_cache.device)
        ks_stage = torch.empty((stage_pages, page_size, heads), dtype=scales_view.dtype, device=scales_view.device)
        stage_slots = torch.arange(updates, dtype=torch.int64, device=slots.device)
        _store_c8_kv_rows[(cores,)](
            keys,
            values,
            stage_slots,
            kc_stage,
            vc_stage,
            ks_stage,
            v_scale,
            1,
            *keys.stride(),
            *values.stride(),
            *kc_stage.stride()[:3],
            *vc_stage.stride()[:3],
            *ks_stage.stride(),
            vs_head_stride,
            updates,
            stage_pages * page_size,
            PAGE=page_size,
            HEADS=heads,
            DIM=dim,
            BLOCK=block,
            EVEN_DIM=dim == block,
            QUANT_MAX=float(INT8_C8_QUANT_MAX),
            VALUE_MIN=_INT8_VALUE_MIN,
            SCALE_MIN=INT8_C8_SCALE_MIN,
            num_warps=4,
        )
        active_slots = slots[:updates].to(torch.int64)
        valid = (active_slots >= 0) & (active_slots < capacity)
        valid_slots = active_slots[valid]
        if valid_slots.numel():
            pages = valid_slots // page_size
            tokens = valid_slots % page_size
            key_cache[pages, tokens] = kc_stage.reshape(-1, heads, dim)[:updates][valid]
            value_cache[pages, tokens] = vc_stage.reshape(-1, heads, dim)[:updates][valid]
            scales_view[pages, tokens] = ks_stage.reshape(-1, heads)[:updates][valid]
        return

    _store_c8_kv_rows[(cores,)](
        keys,
        values,
        slots,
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
        vs_head_stride,
        updates,
        capacity,
        PAGE=page_size,
        HEADS=heads,
        DIM=dim,
        BLOCK=block,
        EVEN_DIM=dim == block,
        QUANT_MAX=float(INT8_C8_QUANT_MAX),
        VALUE_MIN=_INT8_VALUE_MIN,
        SCALE_MIN=INT8_C8_SCALE_MIN,
        num_warps=4,
    )
