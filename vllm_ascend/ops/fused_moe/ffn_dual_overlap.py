# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token-pipelined MoE overlap for eager A2 AllGather W4A8 prefill.

Splits large prefill batches strictly inside MoE into K microbatches (K in
2..4 targeting <=2048 rows per chunk) on a dedicated per-device SDMA
communication stream:
  1. Pre-pipeline Prep(0..K-1) -> EP AllGather(0..K-1)
  2. Stream Routed(i) on main stream || EP ReduceScatter(i-1) on comm stream
  3. Run full-batch SharedExperts at tail to hide the final ReduceScatter(K-1)
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F
from vllm.forward_context import is_forward_context_available
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.device.hardware_profile import get_current_hardware_profile
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl, get_moe_comm_method
from vllm_ascend.ops.fused_moe.moe_utils import get_moe_num_logical_experts
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather
from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter


def _get_comm_stream(device: torch.device) -> torch.npu.Stream:
    return current_workspace_manager().get_persistent_resource(
        ("moe_microbatch_comm_stream", device),
        lambda: torch.npu.Stream(device=device),
    )


def can_run_moe_microbatch_pipeline(runner: Any, hidden_states: torch.Tensor) -> bool:
    """Return True when microbatch SDMA pipelining is safe and beneficial."""
    min_tokens = get_current_hardware_profile().moe_allgather_microbatch_min_tokens
    if min_tokens is None or not is_forward_context_available():
        return False
    # External CANN HCCL toggle: skip SDMA overlap when collectives run on AIV.
    if os.environ.get("HCCL_OP_EXPANSION_MODE", "") in ("AIV", "AIV_ONLY"):
        return False
    if _EXTRA_CTX.is_draft_model:
        return False
    if _EXTRA_CTX.moe_comm_type is not MoECommType.ALLGATHER:
        return False
    if (
        runner.ascend_shared_experts is None
        or runner._megamoe_shared_expert_fused
        or getattr(runner, "_shared_gate_add_enabled", False)
    ):
        return False
    if getattr(runner.ascend_shared_experts, "multistream_overlap", False):
        return False
    if getattr(runner.routed_experts, "enable_npugraph_ex_static_kernel", False):
        return False
    if runner.routed_input_transform is not None or runner.routed_output_transform is not None:
        return False
    if runner.moe_config.is_sequence_parallel or runner.moe_config.tp_size != 1:
        return False
    if runner.moe_config.tp_group.world_size != 1:
        return False
    if getattr(runner.routed_experts, "_ascend_moe_lora_context", None) is not None:
        return False
    stride = _EXTRA_CTX.max_tokens_across_dp or 0
    if stride <= min_tokens:
        return False
    if hidden_states.ndim != 2 or hidden_states.shape[0] > stride:
        return False
    if torch.npu.is_current_stream_capturing():
        return False
    moe_comm_method = get_moe_comm_method(_EXTRA_CTX.moe_comm_type, runner.moe_config)
    # _prep_slice applies balanced synthetic expert IDs when _EXTRA_CTX.in_profile_run is True.
    return runner.routed_experts._can_route_on_owner(moe_comm_method, enable_force_load_balance=False)


def _prep_slice(
    prepare: PrepareAndFinalizeWithAllGather,
    router: AscendFusedTopKRouter,
    hs_slice: torch.Tensor,
    rl_slice: torch.Tensor,
    ids_slice: torch.Tensor | None,
    zero_routing_idx: torch.Tensor,
    *,
    force_load_balance: bool = False,
    num_logical_experts: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    weights, ids = router._compute_native_routing(
        hs_slice, rl_slice, torch.int32, input_ids=ids_slice, input_ids_are_local=True
    )
    if force_load_balance:
        random_matrix = torch.rand(hs_slice.shape[0], num_logical_experts, device=ids.device)
        ids = torch.argsort(random_matrix, dim=1)[:, : ids.size(1)].to(ids.dtype)
    return prepare.pack_owner_routes(hs_slice, weights, ids, zero_routing_idx=zero_routing_idx)


def _slice_pad(tensor: torch.Tensor, start: int, length: int) -> torch.Tensor:
    sub = tensor[start : start + length]
    short = length - sub.shape[0]
    if short <= 0:
        return sub
    return F.pad(sub, (0, 0, 0, short)) if tensor.ndim == 2 else F.pad(sub, (0, short))


def run_moe_microbatch_pipeline(
    runner: Any,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_hidden_states: torch.Tensor,
    input_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute microbatch-pipelined AllGather W4A8 MoE with tail shared-expert shielding."""
    moe_comm_method = get_moe_comm_method(_EXTRA_CTX.moe_comm_type, runner.moe_config)
    assert isinstance(moe_comm_method, AllGatherCommImpl)
    prepare = moe_comm_method.prepare_finalize
    assert isinstance(prepare, PrepareAndFinalizeWithAllGather)
    _EXTRA_CTX.moe_comm_method = moe_comm_method

    router = runner.routed_experts.router
    assert isinstance(router, AscendFusedTopKRouter)

    local_n = hidden_states.shape[0]
    ep_size = prepare.begin_owner_routes(local_n)
    min_tokens = get_current_hardware_profile().moe_allgather_microbatch_min_tokens
    assert min_tokens is not None
    stride = _EXTRA_CTX.max_tokens_across_dp
    k_chunks = min(4, (stride + min_tokens - 1) // min_tokens)
    q_len = (stride + k_chunks - 1) // k_chunks
    force_load_balance = bool(_EXTRA_CTX.in_profile_run)
    if force_load_balance:
        # Profile at least min_tokens rows per chunk so smaller runtime strides
        # (including full-batch fallback at stride <= min_tokens) stay in budget.
        q_len = max(q_len, min_tokens)
    padded_stride = k_chunks * q_len
    num_shared_experts = getattr(runner.routed_experts, "n_shared_experts", 0) or 0
    num_logical_experts = get_moe_num_logical_experts(
        runner.routed_experts,
        runner.moe_config.num_experts,
        global_redundant_expert_num=getattr(runner.routed_experts, "global_redundant_expert_num", 0),
        num_shared_experts=num_shared_experts,
    )

    # Compute internal router logits once on real local tokens to preserve the
    # caller's FP32 router input and avoid running the gate on padded rows.
    if runner.is_internal_router:
        router_logits = runner._compute_router_logits(shared_hidden_states, router_logits)

    main_s = torch.npu.current_stream()
    comm_s = _get_comm_stream(hidden_states.device)
    hidden_dim = hidden_states.shape[-1]
    zero_routing_idx = torch.zeros((q_len, 1), dtype=torch.int32, device=hidden_states.device)

    # Phase 1: Pre-pipeline Prep(0..K-1) -> EP AllGather(0..K-1) on SDMA comm stream.
    # Keep Python references alive until main_s waits on each completion event
    # rather than using record_stream(), avoiding NPUCachingAllocator deferred-free
    # stalls under tight 64 GB HBM budgets; all allocations occur on main_s.
    q_list: list[torch.Tensor | None] = [None] * k_chunks
    pack_list: list[torch.Tensor | None] = [None] * k_chunks
    ag_q_list: list[torch.Tensor | None] = [None] * k_chunks
    ag_pack_list: list[torch.Tensor | None] = [None] * k_chunks
    ev_ag: list[Any] = [None] * k_chunks
    routed_buf: torch.Tensor | None = None
    routed_full: list[torch.Tensor | None] = [None] * k_chunks
    ev_rs: list[Any] = [None] * k_chunks

    try:
        for i in range(k_chunks):
            s0 = i * q_len
            qi, pi = _prep_slice(
                prepare,
                router,
                _slice_pad(hidden_states, s0, q_len),
                _slice_pad(router_logits, s0, q_len),
                _slice_pad(input_ids, s0, q_len) if input_ids is not None else None,
                zero_routing_idx,
                force_load_balance=force_load_balance,
                num_logical_experts=num_logical_experts,
            )
            ag_qi = torch.empty((ep_size * q_len, hidden_dim), dtype=qi.dtype, device=qi.device)
            ag_pi = torch.empty((ep_size * q_len, pi.shape[-1]), dtype=pi.dtype, device=pi.device)
            ev_p = main_s.record_event()
            with torch.npu.stream(comm_s):
                comm_s.wait_event(ev_p)
                prepare.all_gather_ep_into(ag_qi, qi)
                prepare.all_gather_ep_into(ag_pi, pi)
                ev_ag[i] = comm_s.record_event()
            q_list[i] = qi
            pack_list[i] = pi
            ag_q_list[i] = ag_qi
            ag_pack_list[i] = ag_pi
        del qi, pi, ag_qi, ag_pi, zero_routing_idx

        # Phase 2: Stream Routed(i) on main || EP ReduceScatter(i-1) on comm stream,
        # writing each reduced slice directly into a single contiguous output buffer.
        for i in range(k_chunks):
            if i >= 2 and ev_rs[i - 2] is not None:
                main_s.wait_event(ev_rs[i - 2])
                routed_full[i - 2] = None
                ev_rs[i - 2] = None
            main_s.wait_event(ev_ag[i])
            q_list[i] = None
            pack_list[i] = None
            ag_qi = ag_q_list[i]
            ag_pi = ag_pack_list[i]
            ag_q_list[i] = None
            ag_pack_list[i] = None
            assert ag_qi is not None and ag_pi is not None
            topk_weights, topk_ids, pertoken_scale = prepare.unpack_owner_routes(ag_pi)
            rf_i = runner.routed_experts.apply_routed_experts(
                ag_qi, topk_weights, topk_ids, pertoken_scale=pertoken_scale
            ).routed_out
            del ag_qi, ag_pi, topk_weights, topk_ids, pertoken_scale
            if routed_buf is None:
                routed_buf = torch.empty((padded_stride, rf_i.shape[-1]), dtype=rf_i.dtype, device=rf_i.device)
            rs_slice = routed_buf[i * q_len : (i + 1) * q_len]
            ev_r = main_s.record_event()
            with torch.npu.stream(comm_s):
                comm_s.wait_event(ev_r)
                prepare.reduce_scatter_ep_into(rs_slice, rf_i)
                ev_rs[i] = comm_s.record_event()
            routed_full[i] = rf_i
        del rf_i

        # Phase 3: Full-batch SharedExperts at tail hides final ReduceScatter(K-1).
        prepared_shared_input = runner.ascend_shared_experts.prepare_input_before_routed(shared_hidden_states)
        shared_out = runner.ascend_shared_experts.forward(prepared_shared_input, RoutedMoEMilestones())

        assert routed_buf is not None
        main_s.wait_event(ev_rs[-1])
        routed_full.clear()
    except BaseException:
        # Join comm_s before unwinding frees main_s-owned buffers still read/written by comm_s.
        main_s.wait_stream(comm_s)
        raise

    # Refresh shared routing IDs after comm_s is idle so ep_group is never
    # used concurrently across two streams.
    if router.is_routing_input_ids_producer and router.routing_input_ids_buffer is not None:
        assert input_ids is not None
        router._prepare_routing_input_ids(input_ids, ep_size * stride)

    routed_out = routed_buf[:local_n] if local_n < padded_stride else routed_buf
    return shared_out, routed_out
