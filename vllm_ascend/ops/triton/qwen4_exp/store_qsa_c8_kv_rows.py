# SPDX-License-Identifier: Apache-2.0
"""Fused dynamic INT8 K and static per-channel INT8 V paged cache writes for Qwen4Exp GBSA."""

from __future__ import annotations

import torch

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
    if keys.ndim != 3 or values.shape != keys.shape:
        raise ValueError("QSA INT8 C8 KV rows must have matching 3D (rows, heads, dim) shape")
    kc_view, vc_view, ks_view, v_scale_flat = validate_qsa_c8_kv_cache_and_scales(
        key_cache, value_cache, key_scales, v_scale, num_kv_heads=keys.shape[1], head_size=keys.shape[2]
    )
    slots_flat = slots.reshape(-1)
    updates = min(slots_flat.shape[0], keys.shape[0])
    if not updates:
        return
    dim = keys.shape[2]
    k_src = keys if keys.stride(1) == dim and keys.stride(2) == 1 else keys.contiguous()
    v_src = values if values.stride(1) == dim and values.stride(2) == 1 else values.contiguous()
    launch_qsa_main_kv_c8(k_src, v_src, kc_view, vc_view, ks_view, v_scale_flat, slots_flat, updates, updates)


__all__ = ["store_qsa_c8_kv_rows", "validate_qsa_c8_kv_cache_and_scales"]
