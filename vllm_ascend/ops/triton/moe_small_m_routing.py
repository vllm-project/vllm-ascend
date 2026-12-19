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
with low parallelism on single-token batches. These kernels eliminate global sort
barriers and parallelize unpermute across hidden-dimension tiles with zero atomics
and zero serving-phase recompilations across dynamic batch sizes.
"""

from __future__ import annotations

import torch
from vllm import envs
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import get_current_hardware_profile

# Eligibility bounds for the small-M UB-resident routing fast path.
# Hardware-profile-specific caps match real NPUGraph crossover measurements:
# - Atlas A5: init_routing M <= 16 (3.81x at M=1, 1.46x at M=16), unpermute M <= 8 (1.46x at M=4).
# - Atlas A2: init_routing M <= 8 (3.01x BF16 / 2.51x quant_mode=1 at M=1, 1.89x at M=8),
#   unpermute disabled (0) because aclnnMoeTokenUnpermute is faster at M >= 2 on A2.
SMALL_M_MAX_TOKENS = 32
SMALL_M_MAX_TOPK = 16
SMALL_M_MAX_EXPANDED_ROWS = 256
SMALL_M_MAX_EXPERTS = 512
_QUANT_MODE_NONE = -1
_QUANT_MODE_DYNAMIC_INT8 = 1
_SUPPORTED_QUANT_MODES = (_QUANT_MODE_NONE, _QUANT_MODE_DYNAMIC_INT8)

# Kernel tiling constants:
# - _INIT_ROUTING_BLOCK_N = 64: matches one 256-byte Ascend AIV vector register (64 x int32),
#   running in a single pass for M * top_k <= 64 and at most 4 passes up to 256.
# - _INIT_ROUTING_BLOCK_E = 32: keeps the [BLOCK_E, BLOCK_N] = [32, 64] match tile at 8 KiB
#   in Unified Buffer while exposing 8 parallel histogram programs for E = 256.
# - _INIT_ROUTING_BLOCK_H = 2048: copies one full 4 KiB BF16/FP16 Qwen4 hidden row in a single
#   contiguous 1D DMA transfer.
# - _UNPERMUTE_BLOCK_H = 512: splits H = 2048 into 4 parallel AIV programs at M = 1 (vs blk=1
#   in aclnnMoeTokenUnpermute) while staying well under the 192 KiB UB budget.
_INIT_ROUTING_BLOCK_N = 64
_INIT_ROUTING_BLOCK_E = 32
_INIT_ROUTING_BLOCK_H = 2048
_UNPERMUTE_BLOCK_H = 512

_SUPPORTED_ACTIVATION_DTYPES = (torch.bfloat16, torch.float16)
_SUPPORTED_INDEX_DTYPES = (torch.int32, torch.int64)


def _is_super_kernel_enabled() -> bool:
    try:
        return bool(get_ascend_config().ascend_compilation_config.enable_super_kernel)
    except RuntimeError:
        # Unit tests or standalone operator callers may run without init_ascend_config.
        return False


if HAS_TRITON:
    _INT8_QUANT_MAX_F32 = tl.constexpr(127.0)
    _INT8_QUANT_MIN = tl.constexpr(-128)
    _INT8_QUANT_MAX = tl.constexpr(127)
    _ROUND_HALF_OFFSET = tl.constexpr(0.5)
    _INVALID_EXPERT_ID = tl.constexpr(-1)

    @triton.jit(
        do_not_specialize=[
            "num_pairs",
            "num_experts",
            "hidden_size",
            "stride_x_m",
            "stride_out_n",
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
        num_pairs,
        num_experts,
        hidden_size,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_H: tl.constexpr,
        KEY_STRIDE: tl.constexpr,
        QUANT_INT8: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        if pid < num_pairs:
            # Each program pid in [0, num_pairs) owns one original flat (token, k) pair.
            # Packing (expert_id, flat_index) into key = expert_id * KEY_STRIDE + flat_index
            # induces a strict total order matching stable ascending sort by expert_id.
            my_expert = tl.load(topk_ids_ptr + pid).to(tl.int32)
            my_key = my_expert * KEY_STRIDE + pid

            # Accumulate rank in int32; each chunk sum is in [0, BLOCK_N] <= 64 << 2^24,
            # so fp32 vcadd reduction followed by cast to int32 is bit-exact.
            rank = pid - pid
            for j_base in range(0, num_pairs, BLOCK_N):
                j_offs = j_base + tl.arange(0, BLOCK_N)
                j_mask = j_offs < num_pairs
                e_j = tl.load(topk_ids_ptr + j_offs, mask=j_mask, other=0).to(tl.int32)
                key_j = e_j * KEY_STRIDE + j_offs
                is_before = j_mask & (key_j < my_key)
                rank += tl.sum(is_before.to(tl.float32), axis=0).to(tl.int32)

            tl.store(expanded_row_idx_ptr + pid, rank)

            src_row = (pid // TOP_K).to(tl.int64)
            dst_row = rank.to(tl.int64)
            src_base = hidden_states_ptr + src_row * stride_x_m
            dst_base = expanded_x_ptr + dst_row * stride_out_n
            if QUANT_INT8:
                # Single-pass per-token symmetric INT8 quantization (hidden_size <= BLOCK_H).
                # Pure-vector round-to-nearest-even avoids scalarized libdevice.rint (~12x faster on AIV).
                h_offs = tl.arange(0, BLOCK_H)
                h_mask = h_offs < hidden_size
                vals = tl.load(src_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                amax = tl.max(tl.abs(vals), axis=0)
                scale = amax / _INT8_QUANT_MAX_F32
                inv_scale = tl.where(scale > 0.0, 1.0 / scale, 0.0)
                scaled = vals * inv_scale
                scaled_half = scaled + _ROUND_HALF_OFFSET
                floored = tl.floor(scaled_half)
                floored_i32 = floored.to(tl.int32)
                is_odd_tie = (scaled_half == floored) & ((floored_i32 & 1) == 1)
                quant = tl.where(is_odd_tie, floored_i32 - 1, floored_i32)
                quant = tl.minimum(tl.maximum(quant, _INT8_QUANT_MIN), _INT8_QUANT_MAX).to(tl.int8)
                tl.store(dst_base + h_offs, quant, mask=h_mask)
                tl.store(dynamic_scale_ptr + dst_row, scale)
            else:
                for h_base in range(0, hidden_size, BLOCK_H):
                    h_offs = h_base + tl.arange(0, BLOCK_H)
                    h_mask = h_offs < hidden_size
                    vals = tl.load(src_base + h_offs, mask=h_mask, other=0.0)
                    tl.store(dst_base + h_offs, vals, mask=h_mask)
        else:
            # Tail programs compute exact per-expert token counts without atomics.
            hist_pid = pid - num_pairs
            e_offs = hist_pid * BLOCK_E + tl.arange(0, BLOCK_E)
            e_mask = e_offs < num_experts
            counts_f32 = tl.zeros([BLOCK_E], dtype=tl.float32)

            for j_base in range(0, num_pairs, BLOCK_N):
                j_offs = j_base + tl.arange(0, BLOCK_N)
                j_mask = j_offs < num_pairs
                e_j = tl.load(topk_ids_ptr + j_offs, mask=j_mask, other=_INVALID_EXPERT_ID).to(tl.int32)
                matches = (e_offs[:, None] == e_j[None, :]) & j_mask[None, :]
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
            row_idx = tl.load(sorted_indices_ptr + idx_base + k).to(tl.int32)
            row_valid = (row_idx >= 0) & (row_idx < num_permuted_rows)
            safe_row = tl.where(row_valid, row_idx, 0).to(tl.int64)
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
) -> bool:
    """Return True when TokenDispatcherWithAllGather.token_dispatch may use the small-M Triton kernel."""
    if not HAS_TRITON or envs.VLLM_BATCH_INVARIANT or _is_super_kernel_enabled():
        return False
    max_tokens = get_current_hardware_profile().small_m_moe_init_routing_max_tokens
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
    if (
        hidden_states.device.type != "npu"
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
        and num_tokens * top_k <= SMALL_M_MAX_EXPANDED_ROWS
        and (quant_mode != _QUANT_MODE_DYNAMIC_INT8 or hidden_size <= _INIT_ROUTING_BLOCK_H)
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
    max_tokens = get_current_hardware_profile().small_m_moe_unpermute_max_tokens
    if max_tokens <= 0 or has_lora_active or bias is not None or num_local_experts != num_experts:
        return False
    if (
        permuted_tokens.device.type != "npu"
        or permuted_tokens.ndim != 2
        or sorted_indices.ndim != 1
        or probs.ndim != 2
        or permuted_tokens.dtype not in _SUPPORTED_ACTIVATION_DTYPES
        or sorted_indices.dtype not in _SUPPORTED_INDEX_DTYPES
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Permute small-M tokens by expert ID and compute per-expert token counts.

    Matches ``torch_npu.npu_moe_init_routing_v2`` for ``EP == 1`` dispatch
    (``quant_mode in (-1, 1)``, ``expert_tokens_num_type=1``, ``active_expert_range=[0, num_experts]``):
      - ``expanded_x``: ``[M * K, H]``, ``int8`` when ``quant_mode == 1`` else ``hidden_states.dtype``.
      - ``expanded_row_idx``: ``[M * K]``, ``int32``, mapping each original flat
        ``(m * K + k)`` pair to its sorted row position in ``expanded_x``.
      - ``expert_tokens``: ``[num_experts]``, ``int64``, per-expert token counts.
      - ``dynamic_scale``: ``[M * K]``, ``float32`` when ``quant_mode == 1``, else ``None``.
    """
    num_tokens, hidden_size = hidden_states.shape
    ids_tokens, top_k = topk_ids.shape
    num_pairs = num_tokens * top_k
    quant_int8 = quant_mode == _QUANT_MODE_DYNAMIC_INT8
    if quant_mode not in _SUPPORTED_QUANT_MODES or (quant_int8 and hidden_size > _INIT_ROUTING_BLOCK_H):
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

    out_dtype = torch.int8 if quant_int8 else hidden_states.dtype
    expanded_x = torch.empty((num_pairs, hidden_size), dtype=out_dtype, device=hidden_states.device)
    expanded_row_idx = torch.empty((num_pairs,), dtype=torch.int32, device=hidden_states.device)
    dynamic_scale = torch.empty((num_pairs,), dtype=torch.float32, device=hidden_states.device) if quant_int8 else None
    if num_pairs == 0:
        expert_tokens = torch.zeros((num_experts,), dtype=torch.int64, device=hidden_states.device)
        return expanded_x, expanded_row_idx, expert_tokens, dynamic_scale
    if not HAS_TRITON:
        raise RuntimeError("small_m_moe_init_routing requires Triton.")

    expert_tokens = torch.empty((num_experts,), dtype=torch.int64, device=hidden_states.device)
    scale_ptr = dynamic_scale if dynamic_scale is not None else expanded_row_idx
    num_hist_progs = triton.cdiv(num_experts, _INIT_ROUTING_BLOCK_E)
    grid = (num_pairs + num_hist_progs,)
    _small_m_moe_init_routing_kernel[grid](
        hidden_states,
        topk_ids,
        expanded_x,
        expanded_row_idx,
        expert_tokens,
        scale_ptr,
        hidden_states.stride(0),
        expanded_x.stride(0),
        num_pairs,
        num_experts,
        hidden_size,
        TOP_K=top_k,
        BLOCK_N=_INIT_ROUTING_BLOCK_N,
        BLOCK_E=_INIT_ROUTING_BLOCK_E,
        BLOCK_H=_INIT_ROUTING_BLOCK_H,
        KEY_STRIDE=SMALL_M_MAX_EXPANDED_ROWS,
        QUANT_INT8=quant_int8,
    )
    return expanded_x, expanded_row_idx, expert_tokens, dynamic_scale


def small_m_moe_token_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
) -> torch.Tensor:
    """Gather and weight-sum small-M expert outputs back to original token order.

    Matches ``torch_npu.npu_moe_token_unpermute(permuted_tokens, sorted_indices, probs)``
    with FP32 accumulation and parallel hidden-dimension tiling across AIV cores.
    """
    num_permuted_rows, hidden_size = permuted_tokens.shape
    num_tokens, top_k = probs.shape
    num_pairs = num_tokens * top_k
    if (
        hidden_size <= 0
        or sorted_indices.ndim != 1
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
    if num_tokens == 0:
        return output
    if not HAS_TRITON:
        raise RuntimeError("small_m_moe_token_unpermute requires Triton.")

    num_h_tiles = triton.cdiv(hidden_size, _UNPERMUTE_BLOCK_H)
    grid = (num_tokens * num_h_tiles,)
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
