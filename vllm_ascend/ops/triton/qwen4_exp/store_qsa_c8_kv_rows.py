# SPDX-License-Identifier: Apache-2.0
"""Fused dynamic INT8 K and static per-channel INT8 V paged cache writes for Qwen4Exp GBSA."""

from __future__ import annotations

import torch

from vllm_ascend.ops.triton.qwen4_exp.c8_utils import get_qsa_c8_vector_cores
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_kv import (
    launch_qsa_main_kv_c8,
    validate_qsa_c8_kv_cache_and_scales,
)


def store_qsa_c8_kv_rows(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    slots: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    """Fuse dynamic INT8 K (with FP32 scale) and static per-channel INT8 V paged cache writes."""
    if keys.ndim != 3 or values.shape != keys.shape or any(t.device != key_cache.device for t in (keys, values, slots)):
        raise ValueError("QSA INT8 C8 KV rows must have matching 3D (rows, heads, dim) shape on cache device")
    kc_view, vc_view, ks_view, v_scale_flat = validate_qsa_c8_kv_cache_and_scales(
        key_cache, value_cache, key_scales, v_scale, num_kv_heads=keys.shape[1], head_size=keys.shape[2]
    )
    slots_flat = slots.reshape(-1)
    if slots_flat.dtype not in (torch.int32, torch.int64):
        raise ValueError("QSA INT8 C8 slot indices must have int32 or int64 dtype")
    updates = min(slots_flat.shape[0], keys.shape[0])
    if not updates:
        return
    k_src = keys if keys.stride(-1) == 1 else keys.contiguous()
    v_src = values if values.stride(-1) == 1 else values.contiguous()
    launch_qsa_main_kv_c8(
        k_src,
        k_src,
        k_src,
        slots_flat,
        k_src,
        v_src,
        kc_view,
        vc_view,
        ks_view,
        v_scale_flat,
        slots_flat,
        updates,
        updates,
        0,
        0,
        keys.shape[1],
        0.0,
        False,
        True,
        get_qsa_c8_vector_cores(),
        apply_k_norm_rope=False,
        values_src=v_src,
        dim=keys.shape[2],
    )


__all__ = ["store_qsa_c8_kv_rows", "validate_qsa_c8_kv_cache_and_scales"]
