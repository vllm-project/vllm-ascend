# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
"""Small-M UB-resident Triton kernels for AllGather MoE token routing and unpermute.

For small decode batches (M <= 32, M * top_k <= 256, E <= 512, EP == 1, BF16/FP16),
``torch_npu.npu_moe_init_routing_v2`` launches a full-chip multi-core sort with
cross-core synchronization barriers, and ``torch_npu.npu_moe_token_unpermute`` runs
with low parallelism on small decode batches. These token-vectorized kernels eliminate
global sort barriers, quantize each token once before scattering across its top-k
destinations (supporting unquantized BF16/FP16, per-token dynamic INT8, and bit-exact
OCP MXFP8 E4M3FN+E8M0), and parallelize unpermute with contiguous hidden-row DMA and
zero serving-phase recompilations across dynamic batch sizes.
"""

from __future__ import annotations

from typing import Any

import torch
from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import (
    DeviceAdaptorFamily,
    WeightFormat,
    get_current_hardware_profile,
)

# Eligibility bounds for the small-M UB-resident routing fast path.
SMALL_M_MAX_TOKENS = 32
SMALL_M_MAX_TOPK = 16
SMALL_M_MAX_EXPANDED_ROWS = 256
SMALL_M_MAX_EXPERTS = 512
_QUANT_MODE_NONE = -1
_QUANT_MODE_DYNAMIC_INT8 = 1
_QUANT_MODE_DYNAMIC_MXFP8 = 3
_SUPPORTED_QUANT_MODES = (_QUANT_MODE_NONE, _QUANT_MODE_DYNAMIC_INT8, _QUANT_MODE_DYNAMIC_MXFP8)
_MXFP8_GROUP_SIZE = 32
# Downstream DeviceOperator.maybe_normalize_mxfp_scale_layout reshapes the 2D
# E8M0 scale matrix into pairs of columns (hidden_size // 64, 2), so MXFP8
# routing requires an even number of 32-element groups (hidden_size % 64 == 0).
_MXFP8_HIDDEN_ALIGNMENT = _MXFP8_GROUP_SIZE * 2

# Kernel tiling constants:
# - _INIT_ROUTING_BLOCK_N = 64: matches one 256-byte Ascend AIV vector register (64 x int32),
#   running in a single pass for M * top_k <= 64 and at most 4 passes up to 256.
# - _INIT_ROUTING_BLOCK_E = 32: keeps the [BLOCK_E, BLOCK_N] = [32, 64] match tile at 8 KiB
#   in Unified Buffer while exposing 8 parallel histogram programs for E = 256.
# - _INIT_ROUTING_BLOCK_H = 2048: copies one full 4 KiB BF16/FP16 hidden row in a single
#   contiguous 1D DMA transfer for unquantized and per-token INT8 paths.
# - _INIT_ROUTING_MXFP8_BLOCK_H = 1024: splits H = 2048 into 2 parallel AIV tiles (32 MXFP8
#   groups per tile) so M = 1..16 stay in one AIV wave while quantizing each token once.
# - _UNPERMUTE_BLOCK_H = 2048: reads full 4 KiB contiguous expert rows per DMA transaction,
#   eliminating the scattered 1 KiB reads that degraded M >= 8 with smaller tiles.
_INIT_ROUTING_BLOCK_N = 64
_INIT_ROUTING_BLOCK_E = 32
_INIT_ROUTING_BLOCK_H = 2048
_INIT_ROUTING_MXFP8_BLOCK_H = 1024
_UNPERMUTE_BLOCK_H = 2048

_SUPPORTED_ACTIVATION_DTYPES = (torch.bfloat16, torch.float16)
_SUPPORTED_INDEX_DTYPES = (torch.int32, torch.int64)
_SUPPORTED_PROBS_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FP8_E4M3FN_DTYPE = getattr(torch, "float8_e4m3fn", None)
_E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", None)


def _is_super_kernel_enabled() -> bool:
    try:
        return bool(get_ascend_config().ascend_compilation_config.enable_super_kernel)
    except RuntimeError:
        # Unit tests or standalone operator callers may run without init_ascend_config.
        return False


def has_zero_expert_config(vllm_config: Any = None) -> bool | None:
    if vllm_config is None:
        vllm_config = get_current_vllm_config_or_none()
    hf_config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
    if hf_config is None:
        return None
    return any(
        cfg is not None
        and ((getattr(cfg, "zero_expert_num", 0) or 0) > 0 or getattr(cfg, "zero_expert_type", None) is not None)
        for cfg in (hf_config, getattr(hf_config, "text_config", None))
    )


def _has_out_of_range_expert_id_producer(has_zero_experts: bool | None = None) -> bool:
    try:
        if getattr(get_ascend_config(), "mix_placement", False):
            return True
    except RuntimeError:
        pass
    if has_zero_experts is not None:
        return bool(has_zero_experts)
    resolved = has_zero_expert_config()
    return True if resolved is None else resolved


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


if HAS_TRITON:
    _INT8_QUANT_MAX_F32 = tl.constexpr(127.0)
    # Exact IEEE-754 float32 representation of 1.0f / 127.0f (0x3c010204), matching
    # Atlas A5 CANN arch35 Reg::Muls(..., 1.0f / 127.0f).
    _INT8_QUANT_INV_MAX_F32 = tl.constexpr(0.007874015718698502)
    # Signed int32 mask (0xFFFFE000) clearing the bottom 13 FP32 mantissa bits to
    # perform exact FP32->FP16 round-toward-zero (CAST_TRUNC) for |x| >= 2^-14.
    _FP32_TO_FP16_TRUNC_MASK = tl.constexpr(-8192)
    _INT8_QUANT_MIN = tl.constexpr(-128)
    _INT8_QUANT_MAX = tl.constexpr(127)
    _ROUND_HALF_OFFSET = tl.constexpr(0.5)
    _INVALID_EXPERT_ID = tl.constexpr(-1)
    _TRITON_QUANT_MODE_INT8 = tl.constexpr(_QUANT_MODE_DYNAMIC_INT8)
    _TRITON_QUANT_MODE_MXFP8 = tl.constexpr(_QUANT_MODE_DYNAMIC_MXFP8)

    # OCP MXFP8 (E4M3FN + E8M0 per-32 group) constants matching CANN quant_mode=3:
    # 448.0 = 1.75 * 2^8 (FP32 mantissa 0x600000); CANN's reference computes the
    # shared exponent from BF16-truncated amax, carrying the exponent at
    # 1.7578125 (0x3FE10000), i.e., adding 0x001F0000 before >> 23.
    _MXFP8_GROUP_ELEMS = tl.constexpr(32)
    _MXFP8_MAX_F32 = tl.constexpr(448.0)
    _MXFP8_MANTISSA_ROUND_BIAS = tl.constexpr(0x001F0000)
    _MXFP8_FP32_EXP_SHIFT = tl.constexpr(23)
    _MXFP8_EXP_OFFSET = tl.constexpr(8)
    _MXFP8_E8M0_MIN = tl.constexpr(1)
    _MXFP8_E8M0_MAX = tl.constexpr(254)
    _MXFP8_INV_EXP_BASE = tl.constexpr(254)

    @triton.jit
    def _compute_token_ranks(
        topk_ids_ptr,
        tok_idx,
        num_pairs,
        num_experts,
        TOP_K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        k_offs = tl.arange(0, BLOCK_K)
        k_mask = k_offs < TOP_K
        pair_idxs = tok_idx * TOP_K + k_offs
        e_i_i64 = tl.load(topk_ids_ptr + pair_idxs, mask=k_mask, other=_INVALID_EXPERT_ID).to(tl.int64)
        i_valid = k_mask & (e_i_i64 >= 0) & (e_i_i64 < num_experts)
        e_i = tl.where(i_valid, e_i_i64, _INVALID_EXPERT_ID).to(tl.int32)
        ranks_f32 = tl.zeros([BLOCK_K], dtype=tl.float32)
        for j_base in range(0, num_pairs, BLOCK_N):
            j_offs = j_base + tl.arange(0, BLOCK_N)
            j_mask = j_offs < num_pairs
            e_j_i64 = tl.load(topk_ids_ptr + j_offs, mask=j_mask, other=_INVALID_EXPERT_ID).to(tl.int64)
            j_valid = j_mask & (e_j_i64 >= 0) & (e_j_i64 < num_experts)
            e_j = tl.where(j_valid, e_j_i64, _INVALID_EXPERT_ID).to(tl.int32)
            is_before = (
                i_valid[:, None]
                & j_valid[None, :]
                & (
                    (e_j[None, :] < e_i[:, None])
                    | ((e_j[None, :] == e_i[:, None]) & (j_offs[None, :] < pair_idxs[:, None]))
                )
            )
            ranks_f32 += tl.sum(is_before.to(tl.float32), axis=1)
        ranks_i32 = tl.where(i_valid, ranks_f32.to(tl.int32), _INVALID_EXPERT_ID)
        return k_offs, k_mask, pair_idxs, ranks_i32

    @triton.jit
    def _quantize_int8_row(vals, INT8_A5_ROUND: tl.constexpr):
        # Match chip-specific CANN aclnnMoeInitRoutingV3 quant_mode=1 semantics:
        # - Atlas A5 (arch35): scale = amax * (1.0f / 127.0f), FP32->FP16 CAST_TRUNC,
        #   then FP16->INT8 CAST_ROUND (ties away from zero, e.g. 2.5 -> 3).
        # - Atlas A2 (arch22): scale = amax / 127.0f, FP32->INT32 CAST_RINT
        #   (round-to-nearest-even, e.g. 2.5 -> 2).
        amax = tl.max(tl.abs(vals), axis=0)
        if INT8_A5_ROUND:
            scale = amax * _INT8_QUANT_INV_MAX_F32
            safe_scale = tl.where(scale > 0.0, scale, 1.0)
            scaled = tl.where(scale > 0.0, vals / safe_scale, 0.0)
            scaled_f16_trunc = (scaled.to(tl.int32, bitcast=True) & _FP32_TO_FP16_TRUNC_MASK).to(
                tl.float32, bitcast=True
            )
            mag = tl.floor(tl.abs(scaled_f16_trunc) + _ROUND_HALF_OFFSET).to(tl.int32)
            quant = tl.where(scaled_f16_trunc < 0.0, -mag, mag)
        else:
            scale = amax / _INT8_QUANT_MAX_F32
            safe_scale = tl.where(scale > 0.0, scale, 1.0)
            scaled = tl.where(scale > 0.0, vals / safe_scale, 0.0)
            scaled_half = scaled + _ROUND_HALF_OFFSET
            floored = tl.floor(scaled_half)
            floored_i32 = floored.to(tl.int32)
            is_odd_tie = (scaled_half == floored) & ((floored_i32 & 1) == 1)
            quant = tl.where(is_odd_tie, floored_i32 - 1, floored_i32)
        quant = tl.minimum(tl.maximum(quant, _INT8_QUANT_MIN), _INT8_QUANT_MAX).to(tl.int8)
        return quant, scale

    @triton.jit
    def _quantize_mxfp8_tile(vals_1d, BLOCK_H: tl.constexpr):
        num_blks: tl.constexpr = BLOCK_H // _MXFP8_GROUP_ELEMS
        vals_2d = tl.reshape(vals_1d, [num_blks, _MXFP8_GROUP_ELEMS])
        amax = tl.max(tl.abs(vals_2d), axis=1)
        amax_i32 = amax.to(tl.int32, bitcast=True)
        raw_exp = ((amax_i32 + _MXFP8_MANTISSA_ROUND_BIAS) >> _MXFP8_FP32_EXP_SHIFT) - _MXFP8_EXP_OFFSET
        e8m0_i32 = tl.where(
            amax > 0.0,
            tl.minimum(tl.maximum(raw_exp, _MXFP8_E8M0_MIN), _MXFP8_E8M0_MAX),
            0,
        )
        inv_exp = tl.where(
            amax > 0.0,
            tl.minimum(tl.maximum(_MXFP8_INV_EXP_BASE - e8m0_i32, _MXFP8_E8M0_MIN), _MXFP8_E8M0_MAX),
            0,
        )
        inv_scale = (inv_exp << _MXFP8_FP32_EXP_SHIFT).to(tl.float32, bitcast=True)
        scaled_1d = tl.reshape(vals_2d * inv_scale[:, None], [BLOCK_H])
        qx_1d = tl.minimum(tl.maximum(scaled_1d, -_MXFP8_MAX_F32), _MXFP8_MAX_F32).to(tl.float8e4nv)
        return qx_1d, e8m0_i32.to(tl.uint8)

    @triton.jit(
        do_not_specialize=[
            "num_pairs",
            "num_experts",
            "hidden_size",
            "stride_x_m",
            "stride_out_n",
            "stride_scale_n",
        ],
    )
    def _small_m_moe_init_routing_kernel(
        hidden_states_ptr,
        topk_ids_ptr,
        expanded_x_ptr,
        expanded_row_idx_ptr,
        expert_tokens_ptr,
        dynamic_scale_ptr,
        stride_x_m,
        stride_out_n,
        stride_scale_n,
        num_pairs,
        num_experts,
        hidden_size,
        TOP_K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_H: tl.constexpr,
        QUANT_MODE: tl.constexpr,
        INT8_A5_ROUND: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        num_h_tiles = tl.cdiv(hidden_size, BLOCK_H)
        num_tokens = num_pairs // TOP_K
        num_tok_progs = num_tokens * num_h_tiles

        if pid < num_tok_progs:
            tok_idx = pid // num_h_tiles
            h_tile = pid % num_h_tiles
            h_base = h_tile * BLOCK_H
            k_offs, k_mask, pair_idxs, ranks_i32 = _compute_token_ranks(
                topk_ids_ptr,
                tok_idx,
                num_pairs,
                num_experts,
                TOP_K=TOP_K,
                BLOCK_K=BLOCK_K,
                BLOCK_N=BLOCK_N,
            )
            if h_tile == 0:
                tl.store(expanded_row_idx_ptr + pair_idxs, ranks_i32, mask=k_mask)

            h_offs = h_base + tl.arange(0, BLOCK_H)
            h_mask = h_offs < hidden_size
            src_base = hidden_states_ptr + tok_idx.to(tl.int64) * stride_x_m

            if QUANT_MODE == _TRITON_QUANT_MODE_MXFP8:
                vals_1d = tl.load(src_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                qx_1d, sc_u8 = _quantize_mxfp8_tile(vals_1d, BLOCK_H=BLOCK_H)
                num_blks: tl.constexpr = BLOCK_H // _MXFP8_GROUP_ELEMS
                sc_offs = (h_base // _MXFP8_GROUP_ELEMS) + tl.arange(0, num_blks)
                sc_mask = sc_offs < (hidden_size // _MXFP8_GROUP_ELEMS)
                for k in tl.static_range(TOP_K):
                    dst_row = tl.sum(tl.where(k_offs == k, ranks_i32, 0), axis=0).to(tl.int64)
                    row_valid = dst_row >= 0
                    safe_row = tl.where(row_valid, dst_row, 0)
                    tl.store(
                        expanded_x_ptr + safe_row * stride_out_n + h_offs,
                        qx_1d,
                        mask=h_mask & row_valid,
                    )
                    tl.store(
                        dynamic_scale_ptr + safe_row * stride_scale_n + sc_offs,
                        sc_u8,
                        mask=sc_mask & row_valid,
                    )
            elif QUANT_MODE == _TRITON_QUANT_MODE_INT8:
                vals = tl.load(src_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                quant, scale = _quantize_int8_row(vals, INT8_A5_ROUND=INT8_A5_ROUND)
                for k in tl.static_range(TOP_K):
                    dst_row = tl.sum(tl.where(k_offs == k, ranks_i32, 0), axis=0).to(tl.int64)
                    row_valid = dst_row >= 0
                    safe_row = tl.where(row_valid, dst_row, 0)
                    tl.store(
                        expanded_x_ptr + safe_row * stride_out_n + h_offs,
                        quant,
                        mask=h_mask & row_valid,
                    )
                    tl.store(dynamic_scale_ptr + safe_row, scale, mask=row_valid)
            else:
                vals = tl.load(src_base + h_offs, mask=h_mask, other=0.0)
                for k in tl.static_range(TOP_K):
                    dst_row = tl.sum(tl.where(k_offs == k, ranks_i32, 0), axis=0).to(tl.int64)
                    row_valid = dst_row >= 0
                    safe_row = tl.where(row_valid, dst_row, 0)
                    tl.store(
                        expanded_x_ptr + safe_row * stride_out_n + h_offs,
                        vals,
                        mask=h_mask & row_valid,
                    )
        else:
            # Tail programs compute exact per-expert token counts without atomics.
            hist_pid = pid - num_tok_progs
            e_offs = hist_pid * BLOCK_E + tl.arange(0, BLOCK_E)
            e_mask = e_offs < num_experts
            counts_f32 = tl.zeros([BLOCK_E], dtype=tl.float32)

            for j_base in range(0, num_pairs, BLOCK_N):
                j_offs = j_base + tl.arange(0, BLOCK_N)
                j_mask = j_offs < num_pairs
                e_j_i64 = tl.load(topk_ids_ptr + j_offs, mask=j_mask, other=_INVALID_EXPERT_ID).to(tl.int64)
                j_valid = j_mask & (e_j_i64 >= 0) & (e_j_i64 < num_experts)
                e_j = tl.where(j_valid, e_j_i64, _INVALID_EXPERT_ID).to(tl.int32)
                matches = (e_offs[:, None] == e_j[None, :]) & j_valid[None, :]
                counts_f32 += tl.sum(matches.to(tl.float32), axis=1)

            tl.store(
                expert_tokens_ptr + e_offs,
                counts_f32.to(tl.int32).to(tl.int64),
                mask=e_mask,
            )

    @triton.jit(
        do_not_specialize=[
            "num_permuted_rows",
            "hidden_size",
            "stride_perm_n",
            "stride_probs_m",
            "stride_out_m",
        ],
    )
    def _small_m_moe_token_unpermute_kernel(
        permuted_tokens_ptr,
        sorted_indices_ptr,
        probs_ptr,
        output_ptr,
        stride_perm_n,
        stride_probs_m,
        stride_out_m,
        num_permuted_rows,
        hidden_size,
        TOP_K: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        num_h_tiles = tl.cdiv(hidden_size, BLOCK_H)
        token_idx = pid // num_h_tiles
        h_tile = pid % num_h_tiles

        h_offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < hidden_size

        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        idx_base = token_idx * TOP_K
        probs_row_ptr = probs_ptr + token_idx.to(tl.int64) * stride_probs_m

        for k in tl.static_range(TOP_K):
            # Validate index bounds in 64-bit width so INT64 indices like 2**32
            # never wrap to 0 before bounds checking.
            row_idx = tl.load(sorted_indices_ptr + idx_base + k).to(tl.int64)
            row_valid = (row_idx >= 0) & (row_idx < num_permuted_rows)
            safe_row = tl.where(row_valid, row_idx, 0)
            elem_mask = h_mask & row_valid
            prob = tl.load(probs_row_ptr + k).to(tl.float32)
            vals = tl.load(
                permuted_tokens_ptr + safe_row * stride_perm_n + h_offs,
                mask=elem_mask,
                other=0.0,
            ).to(tl.float32)
            # Mask the entire product term to prevent NaN/Inf * 0 on invalid rows.
            acc += tl.where(elem_mask, vals * prob, 0.0)

        tl.store(
            output_ptr + token_idx.to(tl.int64) * stride_out_m + h_offs,
            acc.to(output_ptr.dtype.element_ty),
            mask=h_mask,
        )


def can_use_small_m_moe_init_routing(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_map: torch.Tensor | None,
    global_redundant_expert_num: int,
    num_experts: int,
    num_local_experts: int,
    quant_mode: int,
    dynamic_scale: torch.Tensor | None,
    has_lora_active: bool,
    act_quant_type: torch.dtype | None = None,
    expected_top_k: int | None = None,
    has_zero_experts: bool | None = None,
) -> bool:
    """Return True when TokenDispatcherWithAllGather.token_dispatch may use the small-M Triton kernel."""
    if not HAS_TRITON or envs.VLLM_BATCH_INVARIANT or _is_super_kernel_enabled():
        return False
    profile = get_current_hardware_profile()
    max_tokens = min(profile.small_m_moe_init_routing_max_tokens, SMALL_M_MAX_TOKENS)
    if (
        max_tokens <= 0
        or has_lora_active
        or expert_map is not None
        or dynamic_scale is not None
        or global_redundant_expert_num != 0
        or num_local_experts != num_experts
        or not (0 < num_experts <= SMALL_M_MAX_EXPERTS)
        or quant_mode not in _SUPPORTED_QUANT_MODES
    ):
        return False
    # BaseDeviceAdaptor.npu_moe_token_unpermute applies torch.abs(sorted_indices),
    # which turns -1 invalid-route sentinels into row 1 instead of masking them out.
    # On non-FP8_OPTIMIZED profiles (e.g. Atlas A2), restrict small-M Triton routing
    # to provably in-range EP == 1 configs (excluding mix_placement, zero-expert
    # models, and appended extra topk_ids columns).
    requires_in_range_ids = profile.device_adaptor_family != DeviceAdaptorFamily.FP8_OPTIMIZED
    if requires_in_range_ids and _has_out_of_range_expert_id_producer(has_zero_experts=has_zero_experts):
        return False
    if quant_mode == _QUANT_MODE_DYNAMIC_MXFP8 and (
        _FP8_E4M3FN_DTYPE is None
        or _E8M0_DTYPE is None
        or WeightFormat.MXFP8 not in profile.native_weight_formats
        or (act_quant_type is not None and act_quant_type != _FP8_E4M3FN_DTYPE)
    ):
        return False
    if (
        hidden_states.device.type != "npu"
        or topk_ids.device != hidden_states.device
        or hidden_states.ndim != 2
        or topk_ids.ndim != 2
        or hidden_states.dtype not in _SUPPORTED_ACTIVATION_DTYPES
        or topk_ids.dtype not in _SUPPORTED_INDEX_DTYPES
        or hidden_states.stride(-1) != 1
        or not topk_ids.is_contiguous()
    ):
        return False
    num_tokens, hidden_size = hidden_states.shape
    ids_tokens, top_k = topk_ids.shape
    return (
        0 < num_tokens <= max_tokens
        and ids_tokens == num_tokens
        and hidden_size > 0
        and 0 < top_k <= SMALL_M_MAX_TOPK
        and (not requires_in_range_ids or expected_top_k is None or top_k == expected_top_k)
        and num_tokens * top_k <= SMALL_M_MAX_EXPANDED_ROWS
        and (quant_mode != _QUANT_MODE_DYNAMIC_INT8 or hidden_size <= _INIT_ROUTING_BLOCK_H)
        and (quant_mode != _QUANT_MODE_DYNAMIC_MXFP8 or hidden_size % _MXFP8_HIDDEN_ALIGNMENT == 0)
    )


def can_use_small_m_moe_token_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
    *,
    num_experts: int,
    num_local_experts: int,
    has_lora_active: bool,
    bias: torch.Tensor | None = None,
) -> bool:
    """Return True when TokenDispatcherWithAllGather.token_combine may use the small-M Triton kernel."""
    if not HAS_TRITON or envs.VLLM_BATCH_INVARIANT or _is_super_kernel_enabled():
        return False
    max_tokens = min(get_current_hardware_profile().small_m_moe_unpermute_max_tokens, SMALL_M_MAX_TOKENS)
    if max_tokens <= 0 or has_lora_active or bias is not None or num_local_experts != num_experts:
        return False
    if (
        permuted_tokens.device.type != "npu"
        or sorted_indices.device != permuted_tokens.device
        or probs.device != permuted_tokens.device
        or permuted_tokens.ndim != 2
        or sorted_indices.ndim != 1
        or probs.ndim != 2
        or permuted_tokens.dtype not in _SUPPORTED_ACTIVATION_DTYPES
        or sorted_indices.dtype not in _SUPPORTED_INDEX_DTYPES
        or probs.dtype not in _SUPPORTED_PROBS_DTYPES
        or permuted_tokens.stride(-1) != 1
        or probs.stride(-1) != 1
        or not sorted_indices.is_contiguous()
    ):
        return False
    num_tokens, top_k = probs.shape
    num_permuted_rows, hidden_size = permuted_tokens.shape
    num_pairs = num_tokens * top_k
    return (
        0 < num_tokens <= max_tokens
        and hidden_size > 0
        and 0 < top_k <= SMALL_M_MAX_TOPK
        and num_pairs <= SMALL_M_MAX_EXPANDED_ROWS
        and sorted_indices.shape[0] == num_pairs
        and num_permuted_rows == num_pairs
    )


def small_m_moe_init_routing(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    num_experts: int,
    quant_mode: int = _QUANT_MODE_NONE,
    validate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Permute small-M tokens by expert ID and compute per-expert token counts.

    Matches ``torch_npu.npu_moe_init_routing_v2`` for ``EP == 1`` dispatch
    (``expert_tokens_num_type=1``, ``quant_mode in (-1, 1, 3)``), returning
    ``(expanded_x, expanded_row_idx, expert_tokens, dynamic_scale)``.
    Pass ``validate=False`` only when inputs were just verified by
    :func:`can_use_small_m_moe_init_routing`.
    """
    if validate and (
        hidden_states.ndim != 2
        or topk_ids.ndim != 2
        or topk_ids.device != hidden_states.device
        or hidden_states.dtype not in _SUPPORTED_ACTIVATION_DTYPES
        or topk_ids.dtype not in _SUPPORTED_INDEX_DTYPES
    ):
        raise ValueError(
            f"Unsupported routing tensor layout/dtype/device: hidden_states=({tuple(hidden_states.shape)}, "
            f"{hidden_states.dtype}, {hidden_states.device}), topk_ids=({tuple(topk_ids.shape)}, "
            f"{topk_ids.dtype}, {topk_ids.device})"
        )
    num_tokens, hidden_size = hidden_states.shape
    ids_tokens, top_k = topk_ids.shape
    num_pairs = num_tokens * top_k
    quant_int8 = quant_mode == _QUANT_MODE_DYNAMIC_INT8
    quant_mxfp8 = quant_mode == _QUANT_MODE_DYNAMIC_MXFP8
    if validate:
        if (
            quant_mode not in _SUPPORTED_QUANT_MODES
            or (quant_int8 and hidden_size > _INIT_ROUTING_BLOCK_H)
            or (
                quant_mxfp8
                and (hidden_size % _MXFP8_HIDDEN_ALIGNMENT != 0 or _FP8_E4M3FN_DTYPE is None or _E8M0_DTYPE is None)
            )
        ):
            raise ValueError(f"Unsupported quant_mode={quant_mode!r} for hidden_size={hidden_size}")
        if (
            ids_tokens != num_tokens
            or hidden_size <= 0
            or hidden_states.stride(-1) != 1
            or not topk_ids.is_contiguous()
            or not (0 < num_experts <= SMALL_M_MAX_EXPERTS)
            or num_tokens > SMALL_M_MAX_TOKENS
            or not (0 < top_k <= SMALL_M_MAX_TOPK)
            or num_pairs > SMALL_M_MAX_EXPANDED_ROWS
        ):
            raise ValueError(
                f"Routing input mismatch or out of bounds: hidden_states={tuple(hidden_states.shape)}, "
                f"topk_ids={tuple(topk_ids.shape)}, num_experts={num_experts}"
            )

    if quant_mxfp8:
        out_dtype = _FP8_E4M3FN_DTYPE
        dynamic_scale: torch.Tensor | None = torch.empty(
            (num_pairs, hidden_size // _MXFP8_GROUP_SIZE),
            dtype=_E8M0_DTYPE,
            device=hidden_states.device,
        )
    elif quant_int8:
        out_dtype = torch.int8
        dynamic_scale = torch.empty((num_pairs,), dtype=torch.float32, device=hidden_states.device)
    else:
        out_dtype = hidden_states.dtype
        dynamic_scale = None

    expanded_x = torch.empty((num_pairs, hidden_size), dtype=out_dtype, device=hidden_states.device)
    expanded_row_idx = torch.empty((num_pairs,), dtype=torch.int32, device=hidden_states.device)
    if validate:
        if num_pairs == 0:
            expert_tokens = torch.zeros((num_experts,), dtype=torch.int64, device=hidden_states.device)
            return expanded_x, expanded_row_idx, expert_tokens, dynamic_scale
        if hidden_states.device.type != "npu":
            raise ValueError(
                f"small_m_moe_init_routing requires NPU tensors for non-empty inputs, got {hidden_states.device}"
            )
        if not HAS_TRITON:
            raise RuntimeError("small_m_moe_init_routing requires Triton.")

    expert_tokens = torch.empty((num_experts,), dtype=torch.int64, device=hidden_states.device)
    if quant_mxfp8:
        assert dynamic_scale is not None
        scale_ptr: torch.Tensor = dynamic_scale.view(torch.uint8)
        stride_scale_n = dynamic_scale.stride(0)
        block_h = _INIT_ROUTING_MXFP8_BLOCK_H
    else:
        scale_ptr = dynamic_scale if dynamic_scale is not None else expanded_row_idx
        stride_scale_n = 1
        block_h = _INIT_ROUTING_BLOCK_H

    int8_a5_round = (
        quant_int8 and get_current_hardware_profile().device_adaptor_family == DeviceAdaptorFamily.FP8_OPTIMIZED
    )
    num_h_tiles = triton.cdiv(hidden_size, block_h)
    num_hist_progs = triton.cdiv(num_experts, _INIT_ROUTING_BLOCK_E)
    grid = (num_tokens * num_h_tiles + num_hist_progs,)
    with torch.npu.device(hidden_states.device):
        _small_m_moe_init_routing_kernel[grid](
            hidden_states,
            topk_ids,
            expanded_x,
            expanded_row_idx,
            expert_tokens,
            scale_ptr,
            hidden_states.stride(0),
            expanded_x.stride(0),
            stride_scale_n,
            num_pairs,
            num_experts,
            hidden_size,
            TOP_K=top_k,
            BLOCK_K=_next_power_of_2(top_k),
            BLOCK_N=_INIT_ROUTING_BLOCK_N,
            BLOCK_E=_INIT_ROUTING_BLOCK_E,
            BLOCK_H=block_h,
            QUANT_MODE=quant_mode,
            INT8_A5_ROUND=int8_a5_round,
        )
    return expanded_x, expanded_row_idx, expert_tokens, dynamic_scale


def small_m_moe_token_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Gather and weight-sum small-M expert outputs back to original token order.

    Matches ``torch_npu.npu_moe_token_unpermute(permuted_tokens, sorted_indices, probs)``
    with FP32 accumulation and contiguous hidden-row DMA across AIV cores.
    Pass ``validate=False`` only when inputs were just verified by
    :func:`can_use_small_m_moe_token_unpermute`.
    """
    if validate and (
        permuted_tokens.ndim != 2
        or sorted_indices.ndim != 1
        or probs.ndim != 2
        or sorted_indices.device != permuted_tokens.device
        or probs.device != permuted_tokens.device
        or permuted_tokens.dtype not in _SUPPORTED_ACTIVATION_DTYPES
        or sorted_indices.dtype not in _SUPPORTED_INDEX_DTYPES
        or probs.dtype not in _SUPPORTED_PROBS_DTYPES
    ):
        raise ValueError(
            f"Unpermute input mismatch or out of bounds: permuted=({tuple(permuted_tokens.shape)}, "
            f"{permuted_tokens.dtype}, {permuted_tokens.device}), sorted_indices=({tuple(sorted_indices.shape)}, "
            f"{sorted_indices.dtype}, {sorted_indices.device}), probs=({tuple(probs.shape)}, "
            f"{probs.dtype}, {probs.device})"
        )
    num_permuted_rows, hidden_size = permuted_tokens.shape
    num_tokens, top_k = probs.shape
    if validate:
        num_pairs = num_tokens * top_k
        if (
            hidden_size <= 0
            or sorted_indices.shape[0] != num_pairs
            or permuted_tokens.stride(-1) != 1
            or probs.stride(-1) != 1
            or not sorted_indices.is_contiguous()
            or num_tokens > SMALL_M_MAX_TOKENS
            or not (0 < top_k <= SMALL_M_MAX_TOPK)
            or num_pairs > SMALL_M_MAX_EXPANDED_ROWS
        ):
            raise ValueError(
                f"Unpermute input mismatch or out of bounds: permuted={tuple(permuted_tokens.shape)}, "
                f"sorted_indices={tuple(sorted_indices.shape)}, probs={tuple(probs.shape)}"
            )

    output = torch.empty((num_tokens, hidden_size), dtype=permuted_tokens.dtype, device=permuted_tokens.device)
    if validate:
        if num_tokens == 0:
            return output
        if permuted_tokens.device.type != "npu":
            raise ValueError(
                f"small_m_moe_token_unpermute requires NPU tensors for non-empty inputs, got {permuted_tokens.device}"
            )
        if not HAS_TRITON:
            raise RuntimeError("small_m_moe_token_unpermute requires Triton.")

    num_h_tiles = triton.cdiv(hidden_size, _UNPERMUTE_BLOCK_H)
    grid = (num_tokens * num_h_tiles,)
    with torch.npu.device(permuted_tokens.device):
        _small_m_moe_token_unpermute_kernel[grid](
            permuted_tokens,
            sorted_indices,
            probs,
            output,
            permuted_tokens.stride(0),
            probs.stride(0),
            output.stride(0),
            num_permuted_rows,
            hidden_size,
            TOP_K=top_k,
            BLOCK_H=_UNPERMUTE_BLOCK_H,
        )
    return output
