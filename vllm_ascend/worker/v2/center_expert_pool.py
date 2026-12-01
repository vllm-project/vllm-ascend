# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-owned global expert pool for TP-sharded DSpark verification."""

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from vllm_ascend.ascend_config import ExpertPoolConfig

EXPERTS = 384
TOP_K = 6
UNRESTRICTED = 0
CONTRIBUTOR = 1
RESTRICTED = 2


def build_roles(batch, protected_positions: int, verify_width: int, padded_rows: int, *, for_capture=False):
    """Use actual verification tails; prefill and padding never contribute."""
    if not 0 <= batch.num_tokens <= padded_rows:
        raise ValueError("Invalid padded token count for expert pooling")
    roles = np.full(padded_rows, UNRESTRICTED, dtype=np.int32)
    for i in range(batch.num_reqs):
        begin, end = map(int, batch.query_start_loc_np[i : i + 2])
        if not 0 <= begin <= end <= batch.num_tokens:
            raise ValueError("Invalid request bounds for expert pooling")
        if for_capture:
            drafts = verify_width - 1 if end - begin == verify_width else 0
        else:
            if batch.is_prefilling_np[i]:
                continue
            counts = batch.num_draft_tokens_per_req
            drafts = 0 if counts is None else int(counts[i])
        if not 0 <= drafts < verify_width:
            raise ValueError("Draft count exceeds the configured verification width")
        if drafts == 0 or drafts + 1 <= protected_positions:
            continue
        start = end - drafts - 1
        if start < begin:
            raise ValueError("Verification extends before the scheduled request")
        split = start + protected_positions
        roles[start:split] = CONTRIBUTOR
        roles[split:end] = RESTRICTED
    return roles


class CenterExpertPool:
    def __init__(self, config: "ExpertPoolConfig", device, capacity: int, verify_width: int, tp_size: int):
        self.config = config
        self.verify_width = verify_width
        self.tp_size = tp_size
        self.roles = torch.zeros(capacity + tp_size - 1, dtype=torch.int32, device=device)
        self.bias_zeros = torch.zeros(EXPERTS, dtype=torch.float32, device=device)
        self.num_rows = 0
        self.active = False
        self.has_native_rows = False
        local_capacity = (capacity + tp_size - 1) // tp_size
        self.raw_scores = torch.empty((local_capacity, EXPERTS), dtype=torch.float32, device=device)
        self.votes = torch.empty(EXPERTS, dtype=torch.int32, device=device)

    def prepare(self, batch, *, for_capture=False) -> None:
        rows = batch.num_tokens_after_padding
        self.num_rows = ((rows + self.tp_size - 1) // self.tp_size) * self.tp_size
        if not batch.num_tokens <= self.num_rows <= self.roles.numel():
            raise ValueError("Expert pooling exceeds the token-role buffer")
        values = build_roles(
            batch, self.config.protected_positions, self.verify_width, self.num_rows, for_capture=for_capture
        )
        self.active = bool(np.any(values == RESTRICTED))
        # Capture the merge even for uniform dummy batches: cached prefill
        # or short verification can replay this graph with role-0 real rows.
        self.has_native_rows = for_capture or bool(np.any(values[: batch.num_tokens] == UNRESTRICTED))
        # Each submission owns its host staging memory. The device address
        # remains stable, and even an inactive step clears stale graph roles.
        source = torch.from_numpy(values)
        if self.roles.device.type == "npu":
            source = source.pin_memory()
        self.roles[: self.num_rows].copy_(source, non_blocking=True)

    def select(self, router, hidden_states, logits, input_ids):
        # Import after model initialization; the disabled path never loads kernels.
        from vllm.distributed import get_tensor_model_parallel_rank, tensor_model_parallel_all_reduce

        from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
        from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
        from vllm_ascend.ops.triton.deepseek_expert_pool import route_experts

        if (
            not self.active
            or _EXTRA_CTX.is_draft_model
            or _EXTRA_CTX.in_profile_run
            or _EXTRA_CTX.moe_comm_type is not MoECommType.FUSED_MC2
            or _EXTRA_CTX.use_mega_moe
            or not isinstance(router, AscendFusedTopKRouter)
            or router.tid2eid is not None
            or router.bias_vl is not None
            or router.custom_routing_function is not None
            or router.scoring_func != "sqrtsoftplus"
            or router.top_k != TOP_K
            or router.num_logical_experts != EXPERTS
            or not router.renormalize
            or router.num_expert_group not in (None, 1)
            or router.topk_group not in (None, 1)
            or logits.ndim != 2
            or logits.shape[1] != EXPERTS
            or logits.dtype != torch.float32
            or logits.shape[0] * self.tp_size != self.num_rows
        ):
            return None
        rows = logits.shape[0]
        roles = self.roles.narrow(0, rows * get_tensor_model_parallel_rank(), rows)
        raw, votes = self.raw_scores[:rows], self.votes
        bias = router.e_score_correction_bias
        bias = self.bias_zeros if bias is None else bias.to(dtype=logits.dtype).contiguous()
        weights, ids = route_experts(
            logits,
            roles,
            bias,
            raw,
            votes,
            self.config.suffix_experts,
            router.routed_scaling_factor,
            reduce_votes=tensor_model_parallel_all_reduce,
        )
        if self.has_native_rows:
            native_weights, native_ids = router._compute_native_routing(
                hidden_states, logits, None, input_ids=input_ids
            )
            unrestricted = roles[:, None] == UNRESTRICTED
            weights = torch.where(unrestricted, native_weights, weights.to(native_weights.dtype))
            ids = torch.where(unrestricted, native_ids, ids.to(native_ids.dtype))
        return weights, ids
