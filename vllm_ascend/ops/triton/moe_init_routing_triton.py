# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Lightweight Triton kernels for Ascend A5 (950DT) small-batch decode MoE
# (N = M * top_k <= 512) with MXFP8 activations:
#   1. `fast_moe_init_routing_mxfp8`: replaces `npu_moe_init_routing_v2`
#      (~17-19 us -> ~4.4-7.9 us gather+sort, 100% bit-exact).
#   2. `fast_moe_unpermute`: replaces `npu_moe_token_unpermute` for small-batch
#      decode (M <= 64, EP=0, active on pure TP8 / DP=1 decode).
#   3. `can_use_packed_mxfp8_allgather`: guard for pre-AllGather `bf16_mega_gate`
#      + `symm_ag_dispatch` SHMEM DP AllGather+Sort+Gather.

from __future__ import annotations

import os
from typing import Any

import torch
import torch_npu
import triton
import triton.language as tl

_DISABLE_FAST_INIT_ROUTING = os.environ.get("VLLM_ASCEND_DISABLE_FAST_INIT_ROUTING", "0") == "1"
_DISABLE_PACKED_MXFP8_ALLGATHER = os.environ.get("VLLM_ASCEND_DISABLE_PACKED_MXFP8_ALLGATHER", "0") == "1"
_DISABLE_FAST_UNPERMUTE = os.environ.get("VLLM_ASCEND_DISABLE_FAST_UNPERMUTE", "0") == "1"
_DSV41_MODEL_CACHE: tuple[int, bool] | None = None
_DSV41_MODEL_FLAG: bool = False


def register_dsv41_model_from_current_config() -> bool:
    """Resolve and cache whether the active model is DeepSeek-V4.1.

    vLLM only binds ``get_current_vllm_config()`` inside ``set_current_vllm_config``
    (model construction / unit tests), not during forward or CUDA graph capture.
    Calling this in ``AscendMoERunner.__init__`` / ``TokenDispatcherWithAllGather.__init__``
    captures the flag once for the worker process while preserving per-config
    isolation when ``set_current_vllm_config`` is active.
    """
    global _DSV41_MODEL_CACHE, _DSV41_MODEL_FLAG
    try:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    except Exception:
        vllm_config = None
    if vllm_config is None:
        return _DSV41_MODEL_FLAG
    cfg_id = id(vllm_config)
    cached = _DSV41_MODEL_CACHE
    if cached is not None and cached[0] == cfg_id:
        _DSV41_MODEL_FLAG = cached[1]
        return cached[1]
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None) if model_config is not None else None
    if hf_config is None:
        result = False
    else:
        from vllm_ascend.utils import is_deepseek_v41

        result = bool(is_deepseek_v41(hf_config))
    _DSV41_MODEL_CACHE = (cfg_id, result)
    _DSV41_MODEL_FLAG = result
    return result


def is_dsv41_model() -> bool:
    """Return True only when the active vLLM model is DeepSeek-V4.1 (O(1) cached)."""
    return register_dsv41_model_from_current_config()
_MAX_FAST_PAIRS = 512
_NUM_PROGS = 48


def _next_pow2(v: int) -> int:
    p = 1
    while p < v:
        p <<= 1
    return p


@triton.jit
def _fast_moe_gather_sort_mxfp8_kernel(
    X_fp8_ptr,      # (M, H // 4) int32  (view of (M, H) float8_e4m3fn)
    X_sf_ptr,       # (M, SF // 4) int32 (view of (M, H // 32) float8_e8m0fnu)
    TopkIds_ptr,    # (N,) int32
    Out_fp8_ptr,    # (N, H // 4) int32
    Out_sf_ptr,     # (N, SF // 4) int32
    ExpIdx_ptr,     # (N,) int32   (expanded_row_idx[orig] = sorted_pos)
    ExpCnt_ptr,     # (E,) int64   (expert_tokens[e] = count)
    N_val,
    E_val,
    MAX_N: tl.constexpr,
    H4: tl.constexpr,
    SF4: tl.constexpr,
    K: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    E_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    j = tl.arange(0, MAX_N)
    j_mask = j < N_val
    ids = tl.load(TopkIds_ptr + j, mask=j_mask, other=2147483647)

    e_offs = pid * E_PER_PROG + tl.arange(0, E_PER_PROG)
    e_mask = e_offs < E_val
    cnt_vec = tl.sum((ids[None, :] == e_offs[:, None]).to(tl.int32), axis=1).to(tl.int64)
    tl.store(ExpCnt_ptr + e_offs, cnt_vec, mask=e_mask)

    h_offs = tl.arange(0, H4)
    sf_offs = tl.arange(0, SF4)
    orig = pid
    while orig < N_val:
        my_e = tl.load(TopkIds_ptr + orig)
        less = (ids < my_e) | ((ids == my_e) & (j < orig))
        pos = tl.sum((less & j_mask).to(tl.int32), axis=0)
        tl.store(ExpIdx_ptr + orig, pos)

        tok = orig // K
        row_x = tl.load(X_fp8_ptr + tok * H4 + h_offs)
        tl.store(Out_fp8_ptr + pos * H4 + h_offs, row_x)
        row_sf = tl.load(X_sf_ptr + tok * SF4 + sf_offs)
        tl.store(Out_sf_ptr + pos * SF4 + sf_offs, row_sf)

        orig += NUM_PROGS


def can_use_fast_moe_init_routing_mxfp8(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    scale: torch.Tensor | None,
    active_num: int,
    expert_num: int,
    expert_tokens_num_type: int,
    expert_tokens_num_flag: bool,
    active_expert_range,
    quant_mode: int,
    act_quant_type: torch.dtype | None,
) -> bool:
    if _DISABLE_FAST_INIT_ROUTING or not is_dsv41_model():
        return False
    if not expert_tokens_num_flag or expert_tokens_num_type != 1:
        return False
    if active_expert_range is None or len(active_expert_range) != 2:
        return False
    if active_expert_range[0] != 0 or active_expert_range[1] != expert_num:
        return False
    if hidden_states.ndim != 2 or topk_ids.ndim != 2:
        return False
    if topk_ids.dtype != torch.int32:
        return False
    if not hidden_states.is_contiguous() or not topk_ids.is_contiguous():
        return False

    M, H = hidden_states.shape
    K = topk_ids.shape[1]
    N = M * K
    if N <= 0 or N > _MAX_FAST_PAIRS or active_num != N:
        return False
    if H <= 0 or (H % 128) != 0 or expert_num <= 0:
        return False

    if quant_mode == 3:
        return (
            scale is None
            and hidden_states.dtype == torch.bfloat16
            and act_quant_type in (None, torch.float8_e4m3fn)
        )
    if quant_mode == -1 and scale is not None:
        return (
            hidden_states.dtype == torch.float8_e4m3fn
            and scale.is_contiguous()
            and scale.numel() == M * (H // 32)
            and scale.element_size() == 1
        )
    return False


def fast_moe_init_routing_mxfp8(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    scale: torch.Tensor | None = None,
    expert_num: int,
    quant_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, H = hidden_states.shape
    K = topk_ids.shape[1]
    N = M * K
    SF = H // 32
    H4 = H // 4
    SF4 = SF // 4

    if quant_mode == 3:
        x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(
            hidden_states,
            dst_type=torch.float8_e4m3fn,
            scale_alg=1,
        )
    else:
        assert scale is not None
        x_fp8, x_sf = hidden_states, scale

    out_fp8_i32 = torch.empty((N, H4), dtype=torch.int32, device=hidden_states.device)
    out_sf_i32 = torch.empty((N, SF4), dtype=torch.int32, device=hidden_states.device)
    exp_idx = torch.empty((N,), dtype=torch.int32, device=hidden_states.device)
    exp_cnt = torch.empty((expert_num,), dtype=torch.int64, device=hidden_states.device)

    max_n = 64 if N <= 64 else (128 if N <= 128 else 512)
    e_per_prog = _next_pow2((expert_num + _NUM_PROGS - 1) // _NUM_PROGS)

    _fast_moe_gather_sort_mxfp8_kernel[(_NUM_PROGS,)](
        x_fp8.view(torch.int32),
        x_sf.view(torch.uint8).reshape(M, SF).view(torch.int32),
        topk_ids.reshape(-1),
        out_fp8_i32,
        out_sf_i32,
        exp_idx,
        exp_cnt,
        N,
        expert_num,
        MAX_N=max_n,
        H4=H4,
        SF4=SF4,
        K=K,
        NUM_PROGS=_NUM_PROGS,
        E_PER_PROG=e_per_prog,
    )

    out_fp8 = out_fp8_i32.view(torch.uint8).reshape(N, H).view(torch.float8_e4m3fn)
    out_sf = out_sf_i32.view(torch.uint8).reshape(N, SF).view(torch.float8_e8m0fnu)
    return out_fp8, exp_idx, exp_cnt, out_sf


def can_use_packed_mxfp8_allgather(
    routed_experts: Any,
    gate: torch.nn.Module | None,
    hidden_states: torch.Tensor,
    *,
    moe_comm_type: Any,
    max_tokens_across_dp: int,
    in_profile_run: bool,
) -> bool:
    """Return True when CASE=M DP-AllGather can use bf16_mega_gate + packed MXFP8 AG."""
    if _DISABLE_PACKED_MXFP8_ALLGATHER or in_profile_run or not is_dsv41_model():
        return False
    if gate is None or routed_experts is None:
        return False
    from vllm_ascend.ops.fused_moe.moe_comm_method import MoECommType
    from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
    from vllm_ascend.quantization.quant_type import QuantType

    if moe_comm_type is not MoECommType.ALLGATHER:
        return False
    if getattr(routed_experts, "quant_type", None) != QuantType.W4A8MXFP:
        return False
    if getattr(routed_experts, "_ascend_moe_lora_context", None) is not None:
        return False
    if getattr(routed_experts, "apply_router_weight_on_input", False):
        return False
    if getattr(routed_experts, "ascend_expert_map", None) is not None:
        return False

    moe_config = routed_experts.moe_config
    if moe_config.dp_size <= 1 or moe_config.pcp_size > 1 or moe_config.is_sequence_parallel:
        return False

    router = getattr(routed_experts, "router", None)
    if not isinstance(router, AscendFusedTopKRouter):
        return False
    num_experts = moe_config.num_experts
    top_k = moe_config.experts_per_token
    if (num_experts, top_k) not in ((384, 6), (128, 3)):
        return False
    if hidden_states.ndim != 2 or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
        return False
    M_loc, H = hidden_states.shape
    if M_loc <= 0 or (H % 128) != 0 or max_tokens_across_dp < M_loc:
        return False
    from vllm_ascend.ops.fused_moe.symm_comm import get_symm_comm_for_ag_dispatch

    if (
        get_symm_comm_for_ag_dispatch(
            moe_config,
            hidden_dim=H,
            top_k=top_k,
            num_experts=num_experts,
            m_pad=max_tokens_across_dp,
        )
        is None
    ):
        return False

    weight = getattr(gate, "weight", None)
    bias = getattr(gate, "e_score_correction_bias", None)
    if (
        weight is None
        or weight.dtype != torch.bfloat16
        or weight.shape != (num_experts, H)
        or weight.device != hidden_states.device
        or not weight.is_contiguous()
    ):
        return False
    if bias is not None and (
        bias.dtype != torch.float32
        or bias.shape != (num_experts,)
        or bias.device != hidden_states.device
        or not bias.is_contiguous()
    ):
        return False
    bias_vl = getattr(router, "bias_vl", None)
    if bias_vl is not None and (
        bias_vl.dtype != torch.float32
        or bias_vl.shape != (num_experts,)
        or bias_vl.device != hidden_states.device
        or not bias_vl.is_contiguous()
    ):
        return False
    ok = (
        router.scoring_func == "sqrtsoftplus"
        and router.renormalize
        and not router.use_grouped_topk
        and router.custom_routing_function is None
        and router.tid2eid is None
        and getattr(router, "capture_fn", None) is None
        and getattr(router, "eplb_state", None) is None
    )
    if ok and not getattr(can_use_packed_mxfp8_allgather, "_logged_hit", False):
        can_use_packed_mxfp8_allgather._logged_hit = True
        print(
            f"[PACKED_MXFP8_ALLGATHER] ENABLED M_loc={M_loc} max_dp={max_tokens_across_dp} "
            f"dp={moe_config.dp_size} bias_vl={bias_vl is not None}",
            flush=True,
        )
    return ok


@triton.jit
def _fast_moe_unpermute_kernel(
    x_ptr,
    row_idx_ptr,
    wts_ptr,
    out_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base_k = pid_m * K
    for k in tl.static_range(K):
        src_row = tl.load(row_idx_ptr + base_k + k)
        w = tl.load(wts_ptr + base_k + k).to(tl.float32)
        v = tl.load(x_ptr + src_row * H + offs_h).to(tl.float32)
        acc += v * w
    tl.store(out_ptr + pid_m * H + offs_h, acc.to(tl.bfloat16))


def can_use_fast_moe_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor | None,
) -> bool:
    if _DISABLE_FAST_UNPERMUTE or probs is None or not is_dsv41_model():
        return False
    if (
        permuted_tokens.ndim != 2
        or sorted_indices.ndim != 1
        or probs.ndim != 2
        or permuted_tokens.dtype != torch.bfloat16
        or sorted_indices.dtype != torch.int32
        or probs.dtype != torch.bfloat16
    ):
        return False
    if not (permuted_tokens.is_contiguous() and sorted_indices.is_contiguous() and probs.is_contiguous()):
        return False
    M, K = probs.shape
    N, H = permuted_tokens.shape
    if M <= 0 or M > 64 or K <= 0 or K > 8 or N != M * K or sorted_indices.numel() != N:
        return False
    ok = (H % 2560 == 0) or (H % 1280 == 0)
    if ok and not getattr(can_use_fast_moe_unpermute, "_logged_hit", False):
        can_use_fast_moe_unpermute._logged_hit = True
        print(f"[FAST_UNPERMUTE] ENABLED M={M} K={K} H={H}", flush=True)
    return ok


def fast_moe_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
) -> torch.Tensor:
    M, K = probs.shape
    H = permuted_tokens.shape[1]
    out = torch.empty((M, H), dtype=torch.bfloat16, device=permuted_tokens.device)
    if H % 5120 == 0 and M >= 32:
        bh = 5120
    elif H % 2560 == 0:
        bh = 2560
    else:
        bh = 1280
    grid = (M, H // bh)
    _fast_moe_unpermute_kernel[grid](
        permuted_tokens,
        sorted_indices,
        probs,
        out,
        H=H,
        K=K,
        BLOCK_H=bh,
    )
    return out
