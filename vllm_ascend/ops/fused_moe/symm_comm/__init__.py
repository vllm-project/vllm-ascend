# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Ascend 950DT (dav-3510) SHMEM/UBMEM low-latency DP collective fusion for
# DeepSeek-V4.1 CASE=M (EP=0, DP<=8):
#   - P3-2 (fused): Fused MXFP8+TopK UBMEM P2P AllGather + Unpack/Sort/Gather (`symm_ag_dispatch`)
#   - P3-1: Fused Unpermute + UBMEM P2P ReduceScatter (+ Shared Add) (`symm_unpermute_reduce_scatter`)
#
# Backed by standard ACLNN custom ops registered in `torch.ops._C_ascend`:
#   - `torch.ops._C_ascend.npu_symm_ag_dispatch`
#   - `torch.ops._C_ascend.npu_symm_unpermute_rs_add`
#
# Strictly gated to DeepSeek-V4.1 + EP=0 + DP in [2, 8] + non-SP + PCP=1.
# Disable toggles:
#   - VLLM_ASCEND_DISABLE_SYMM_COMM=1         (disables all P3 kernels)
#   - VLLM_ASCEND_DISABLE_SYMM_AG=1           (disables P3-2 symm_ag_dispatch)
#   - VLLM_ASCEND_DISABLE_SYMM_AG_DISPATCH=1  (disables P3-2 symm_ag_dispatch)
#   - VLLM_ASCEND_DISABLE_SYMM_RS=1           (disables P3-1 only)
#   - VLLM_ASCEND_DISABLE_SYMM_FUSED_SHARED=1 (disables early S135 + P3-1 fused_shared)

from __future__ import annotations

import importlib
import logging
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch_npu

from vllm_ascend.ops.triton.moe_init_routing_triton import is_dsv41_model

logger = logging.getLogger(__name__)

DEFAULT_MAX_M_PAD = 64
_MAX_SYMM_RANKS = 8
_MAX_SYMM_HIDDEN = 5120
_MAX_SYMM_TOPK = 16
_MAX_SYMM_EXPERTS = 512
_MAX_SYMM_AG_DISP_PAIRS = 3072
_L2_SECTOR_BYTES = 128
_AG_DISP_DATA_OFFSET = 34816  # 2048 + 32768 (local meta cache)
_RS_DATA_OFFSET = 2048

_DISABLE_SYMM_COMM = os.environ.get("VLLM_ASCEND_DISABLE_SYMM_COMM", "0") == "1"
_DISABLE_SYMM_AG = _DISABLE_SYMM_COMM or os.environ.get("VLLM_ASCEND_DISABLE_SYMM_AG", "0") == "1"
_DISABLE_SYMM_AG_DISPATCH = (
    _DISABLE_SYMM_AG or os.environ.get("VLLM_ASCEND_DISABLE_SYMM_AG_DISPATCH", "0") == "1"
)
_DISABLE_SYMM_RS = _DISABLE_SYMM_COMM or os.environ.get("VLLM_ASCEND_DISABLE_SYMM_RS", "0") == "1"
_DISABLE_SYMM_FUSED_SHARED = (
    _DISABLE_SYMM_RS or os.environ.get("VLLM_ASCEND_DISABLE_SYMM_FUSED_SHARED", "0") == "1"
)
_DISABLE_SYMM_ASYNC_SHARED_ADD = (
    _DISABLE_SYMM_FUSED_SHARED or os.environ.get("VLLM_ASCEND_DISABLE_SYMM_ASYNC_SHARED_ADD", "0") == "1"
)

_LOGGED_AG_DISP_HIT: bool = False
_LOGGED_RS_HIT: bool = False
_LOGGED_RS_ASYNC_SHARED_HIT: bool = False
_SDMA_SIGNAL_ONE_CACHE: dict[int, torch.Tensor] = {}


@dataclass(frozen=True)
class SymmCommContext:
    rank_idx: int
    num_ranks: int
    max_m_pad: int
    hidden: int
    top_k: int
    handle: Any  # SymmBuffer owner (process-lifetime lease)
    ag_disp_peer_ptrs: list[int] | None
    rs_peer_ptrs: list[int]


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _get_symm_ag_dispatch_buffer_bytes(
    num_ranks: int,
    max_m_pad: int,
    hidden: int,
    top_k: int,
) -> int:
    data_row_bytes = hidden + hidden // 32
    data_row_stride = _align_up(data_row_bytes, _L2_SECTOR_BYTES)
    rank_data_stride = _align_up(max_m_pad * data_row_stride, _L2_SECTOR_BYTES)
    data_slot_bytes = num_ranks * rank_data_stride

    max_meta_half_bytes = _align_up(max_m_pad * top_k * 4, 256)
    rank_meta_stride = _align_up(max_meta_half_bytes * 2, _L2_SECTOR_BYTES)
    meta_slot_bytes = num_ranks * rank_meta_stride

    slot_bytes = meta_slot_bytes + data_slot_bytes
    return _AG_DISP_DATA_OFFSET + 2 * slot_bytes


def _get_symm_rs_buffer_bytes(
    num_ranks: int,
    max_m_pad: int,
    hidden: int,
) -> int:
    slot_raw = max_m_pad * num_ranks * hidden * 2
    slot_bytes = _align_up(slot_raw, _L2_SECTOR_BYTES)
    return _RS_DATA_OFFSET + 2 * slot_bytes


_CUSTOM_OP_LOAD_TRIED = False


def _ensure_custom_op_loaded() -> None:
    global _CUSTOM_OP_LOAD_TRIED
    if _CUSTOM_OP_LOAD_TRIED or torch.compiler.is_compiling():
        return
    _CUSTOM_OP_LOAD_TRIED = True
    try:
        from vllm_ascend.utils import bootstrap_custom_op_env

        bootstrap_custom_op_env()
        importlib.import_module("vllm_ascend.vllm_ascend_C")
    except Exception:
        pass


def _has_ag_dispatch_op() -> bool:
    ns = getattr(torch.ops, "_C_ascend", None)
    if ns is not None and hasattr(ns, "npu_symm_ag_dispatch"):
        return True
    _ensure_custom_op_loaded()
    ns = getattr(torch.ops, "_C_ascend", None)
    return ns is not None and hasattr(ns, "npu_symm_ag_dispatch")


def _has_rs_op() -> bool:
    ns = getattr(torch.ops, "_C_ascend", None)
    if ns is not None and hasattr(ns, "npu_symm_unpermute_rs_add"):
        return True
    _ensure_custom_op_loaded()
    ns = getattr(torch.ops, "_C_ascend", None)
    return ns is not None and hasattr(ns, "npu_symm_unpermute_rs_add")


def _has_sdma_signal_op() -> bool:
    ns = getattr(torch.ops, "_C_ascend", None)
    if ns is not None and hasattr(ns, "npu_sdma_signal_flag"):
        return True
    _ensure_custom_op_loaded()
    ns = getattr(torch.ops, "_C_ascend", None)
    return ns is not None and hasattr(ns, "npu_sdma_signal_flag")


def _is_static_topology_eligible(
    moe_config: Any,
    *,
    hidden: int,
    top_k: int,
) -> bool:
    if not is_dsv41_model():
        return False
    if moe_config is None:
        return False
    if (
        getattr(moe_config, "ep_size", 0) != 1
        or getattr(moe_config, "dp_size", 1) <= 1
        or getattr(moe_config, "dp_size", 0) > _MAX_SYMM_RANKS
        or getattr(moe_config, "pcp_size", 1) > 1
        or getattr(moe_config, "is_sequence_parallel", False)
    ):
        return False
    if hidden <= 0 or hidden > _MAX_SYMM_HIDDEN or (hidden % 1024) != 0:
        return False
    if top_k < 1 or top_k > _MAX_SYMM_TOPK:
        return False
    return True


def ensure_symm_comm_initialized(
    moe_config: Any,
    *,
    max_m_pad: int = DEFAULT_MAX_M_PAD,
) -> SymmCommContext | None:
    """Eagerly allocate and cache a combined UBMEM SymmBuffer for AG + RS.

    Must be called during model construction (before ACLGraph capture) in
    lockstep across all DP ranks. Returns None on ineligible configs or errors.
    """
    if _DISABLE_SYMM_AG_DISPATCH and _DISABLE_SYMM_RS:
        return None
    hidden = int(getattr(moe_config, "hidden_dim", 0))
    top_k = int(getattr(moe_config, "experts_per_token", 0))
    if not _is_static_topology_eligible(moe_config, hidden=hidden, top_k=top_k):
        return None

    dp_group = getattr(moe_config, "dp_group", None)
    device_group = getattr(dp_group, "device_group", None) if dp_group is not None else None
    if device_group is None:
        return None

    cache: dict[tuple[int, int, int], SymmCommContext | None] = getattr(dp_group, "_dsv41_symm_comm_cache", None)
    if cache is None:
        cache = {}
        dp_group._dsv41_symm_comm_cache = cache

    key = (max_m_pad, hidden, top_k)
    if key in cache:
        return cache[key]

    has_ag_disp = (not _DISABLE_SYMM_AG_DISPATCH) and _has_ag_dispatch_op()
    has_rs = (not _DISABLE_SYMM_RS) and _has_rs_op()
    if not has_ag_disp and not has_rs:
        cache[key] = None
        return None

    try:
        try:
            from vllm_ascend import _symm_buffer_ext as _symm_buf_mod
        except Exception:
            from vllm_ascend.third_party.deepgemm import load_deepgemm

            _symm_buf_mod = load_deepgemm()._C

        rank_idx = int(device_group.rank())
        num_ranks = int(device_group.size())
        if num_ranks != int(moe_config.dp_size) or num_ranks <= 1 or num_ranks > _MAX_SYMM_RANKS:
            cache[key] = None
            return None

        # Ensure the HCCL device group is initialized before UBMEM registration.
        if not getattr(dp_group, "_dsv41_symm_hccl_probed", False):
            probe = torch.ones(1, dtype=torch.float32, device=torch.device("npu"))
            dist.all_reduce(probe, group=device_group)
            torch.npu.synchronize()
            dp_group._dsv41_symm_hccl_probed = True

        ag_disp_bytes = (
            _get_symm_ag_dispatch_buffer_bytes(num_ranks, max_m_pad, hidden, top_k)
            if has_ag_disp
            else 0
        )
        rs_bytes = _get_symm_rs_buffer_bytes(num_ranks, max_m_pad, hidden) if has_rs else 0
        ag_aligned = _align_up(ag_disp_bytes, 4096)
        total_bytes = ag_aligned + rs_bytes

        hccl_comm_name = device_group._get_backend(torch.device("npu")).get_hccl_comm_name(rank_idx)
        handle = _symm_buf_mod.SymmBuffer(rank_idx, num_ranks, hccl_comm_name, total_bytes)
        torch.npu.synchronize()
        dist.barrier(device_group)

        base_ptrs = [int(p) for p in handle.buffer_ptrs]
        ctx = SymmCommContext(
            rank_idx=rank_idx,
            num_ranks=num_ranks,
            max_m_pad=max_m_pad,
            hidden=hidden,
            top_k=top_k,
            handle=handle,
            ag_disp_peer_ptrs=base_ptrs if has_ag_disp else None,
            rs_peer_ptrs=[p + ag_aligned for p in base_ptrs],
        )
        cache[key] = ctx
        print(
            f"[SYMM_COMM] INITIALIZED rank={rank_idx}/{num_ranks} max_m_pad={max_m_pad} "
            f"H={hidden} K={top_k} total_mib={total_bytes / (1024 * 1024):.2f} "
            f"ag_dispatch={has_ag_disp} rs={has_rs}",
            flush=True,
        )
        return ctx
    except Exception as exc:
        logger.warning("DSV4.1 symm_comm init failed, falling back to HCCL: %s", exc)
        cache[key] = None
        return None


def _lookup_symm_comm(
    moe_config: Any,
    *,
    hidden_dim: int,
    top_k: int,
    m_pad: int,
    max_m_pad: int = DEFAULT_MAX_M_PAD,
) -> SymmCommContext | None:
    if m_pad <= 0 or m_pad > max_m_pad:
        return None
    if not _is_static_topology_eligible(moe_config, hidden=hidden_dim, top_k=top_k):
        return None
    dp_group = getattr(moe_config, "dp_group", None)
    if dp_group is None:
        return None
    cache = getattr(dp_group, "_dsv41_symm_comm_cache", None)
    if not cache:
        return None
    return cache.get((max_m_pad, hidden_dim, top_k))


def get_symm_comm_for_ag_dispatch(
    moe_config: Any,
    *,
    hidden_dim: int,
    top_k: int,
    num_experts: int,
    m_pad: int,
) -> SymmCommContext | None:
    if _DISABLE_SYMM_AG_DISPATCH or num_experts <= 0 or num_experts > _MAX_SYMM_EXPERTS:
        return None
    ctx = _lookup_symm_comm(moe_config, hidden_dim=hidden_dim, top_k=top_k, m_pad=m_pad)
    if ctx is None or ctx.ag_disp_peer_ptrs is None or not _has_ag_dispatch_op():
        return None
    if ctx.num_ranks * m_pad * top_k > _MAX_SYMM_AG_DISP_PAIRS:
        return None
    return ctx


def is_symm_fused_shared_enabled() -> bool:
    if _DISABLE_SYMM_FUSED_SHARED or not is_dsv41_model():
        return False
    return _has_rs_op()


def should_use_async_shared_add_in_symm_rs(tp_fused_mlp_active: bool) -> bool:
    """Whether P3-1 should launch concurrently with Shared down QBM and poll a
    0-AIV SDMA ready flag in Phase 3 to fuse ``+ shared_out`` without a tail Add.
    """
    if not tp_fused_mlp_active or _DISABLE_SYMM_ASYNC_SHARED_ADD:
        return False
    if not is_dsv41_model():
        return False
    return _has_rs_op() and _has_sdma_signal_op()


def get_sdma_signal_one(device: torch.device | None = None) -> torch.Tensor:
    dev = device if device is not None else torch.device("npu", torch.npu.current_device())
    idx = dev.index if dev.index is not None else torch.npu.current_device()
    one = _SDMA_SIGNAL_ONE_CACHE.get(idx)
    if one is None:
        one = torch.ones(16, dtype=torch.int64, device=torch.device("npu", idx))
        _SDMA_SIGNAL_ONE_CACHE[idx] = one
    return one


def create_shared_ready_flag(device: torch.device | None = None) -> torch.Tensor:
    dev = device if device is not None else torch.device("npu", torch.npu.current_device())
    return torch.zeros(16, dtype=torch.int64, device=dev)


def get_symm_comm_for_rs(
    moe_config: Any,
    *,
    hidden_dim: int,
    top_k: int,
    m_pad: int,
) -> SymmCommContext | None:
    if _DISABLE_SYMM_RS:
        return None
    ctx = _lookup_symm_comm(moe_config, hidden_dim=hidden_dim, top_k=top_k, m_pad=m_pad)
    if ctx is None or not _has_rs_op():
        return None
    return ctx


def symm_ag_dispatch(
    ctx: SymmCommContext,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    m_pad: int,
    *,
    num_experts: int,
    prequantized_mx: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused MXFP8+TopK UBMEM P2P AllGather + SIMD Stable Sort + 1-Read-K-Write Gather."""
    global _LOGGED_AG_DISP_HIT
    assert ctx.ag_disp_peer_ptrs is not None
    if prequantized_mx is not None:
        x_fp8, x_sf = prequantized_mx
    else:
        x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(
            hidden_states,
            dst_type=torch.float8_e4m3fn,
            scale_alg=1,
        )
    if not x_fp8.is_contiguous():
        x_fp8 = x_fp8.contiguous()
    if not x_sf.is_contiguous():
        x_sf = x_sf.contiguous()
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    sorted_x, dyn_scale, expanded_row_idx, expert_tokens, topk_weights_bf16 = (
        torch.ops._C_ascend.npu_symm_ag_dispatch(
            x_fp8,
            x_sf,
            topk_ids,
            topk_weights,
            ctx.ag_disp_peer_ptrs,
            ctx.rank_idx,
            ctx.num_ranks,
            m_pad,
            num_experts,
            ctx.max_m_pad,
        )
    )
    if not _LOGGED_AG_DISP_HIT:
        _LOGGED_AG_DISP_HIT = True
        print(
            f"[SYMM_AG_DISPATCH] ENABLED rank={ctx.rank_idx}/{ctx.num_ranks} "
            f"m_loc={hidden_states.shape[0]} m_pad={m_pad} H={ctx.hidden} K={ctx.top_k} E={num_experts}",
            flush=True,
        )
    return sorted_x, expanded_row_idx, expert_tokens, dyn_scale, topk_weights_bf16


def symm_unpermute_reduce_scatter(
    ctx: SymmCommContext,
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
    *,
    m_pad: int,
    m_loc: int,
    shared_out: torch.Tensor | None = None,
    shared_ready_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Unpermute + UBMEM P2P ReduceScatter (+ optional Shared Add)."""
    global _LOGGED_RS_HIT, _LOGGED_RS_ASYNC_SHARED_HIT
    if not permuted_tokens.is_contiguous():
        permuted_tokens = permuted_tokens.contiguous()
    if not sorted_indices.is_contiguous():
        sorted_indices = sorted_indices.contiguous()
    if not probs.is_contiguous():
        probs = probs.contiguous()
    if shared_out is not None and not shared_out.is_contiguous():
        shared_out = shared_out.contiguous()

    if shared_ready_flag is not None and shared_out is not None:
        output = torch.ops._C_ascend.npu_symm_unpermute_rs_add(
            permuted_tokens,
            sorted_indices,
            probs,
            shared_out,
            ctx.rs_peer_ptrs,
            ctx.rank_idx,
            ctx.num_ranks,
            m_pad,
            m_loc,
            ctx.max_m_pad,
            64,
            shared_ready_flag,
        )
    else:
        output = torch.ops._C_ascend.npu_symm_unpermute_rs_add(
            permuted_tokens,
            sorted_indices,
            probs,
            shared_out,
            ctx.rs_peer_ptrs,
            ctx.rank_idx,
            ctx.num_ranks,
            m_pad,
            m_loc,
            ctx.max_m_pad,
        )
    fused_shared = shared_out is not None
    async_shared = fused_shared and shared_ready_flag is not None
    need_log = (not _LOGGED_RS_ASYNC_SHARED_HIT) if async_shared else (not _LOGGED_RS_HIT)
    if need_log:
        if async_shared:
            _LOGGED_RS_ASYNC_SHARED_HIT = True
        else:
            _LOGGED_RS_HIT = True
        print(
            f"[SYMM_UNPERMUTE_RS] ENABLED rank={ctx.rank_idx}/{ctx.num_ranks} "
            f"m_loc={m_loc} m_pad={m_pad} H={ctx.hidden} K={ctx.top_k} "
            f"fused_shared={fused_shared} async_shared={async_shared}",
            flush=True,
        )
    return output
