# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Offload-owned roles and routing workspace for L on single-device offload."""

from __future__ import annotations

import numpy as np
import torch

from vllm_ascend.ops.triton.deepseek_expert_pool import CONTRIBUTOR, RESTRICTED, TOP_K, UNRESTRICTED, route_experts


def build_roles(
    *, query_start_loc, draft_counts, is_prefilling, padded_rows: int, protected_positions: int
) -> np.ndarray:
    roles: np.ndarray = np.full(padded_rows, UNRESTRICTED, dtype=np.int32)
    if draft_counts is None:
        return roles
    for req, drafts in enumerate(draft_counts):
        if is_prefilling[req]:
            continue
        begin, end = map(int, query_start_loc[req : req + 2])
        if not drafts:
            # A real one-token decode already needs these experts. Let it
            # contribute without allowing padding or unrelated rows to vote.
            if end - begin == 1:
                roles[begin:end] = CONTRIBUTOR
            continue
        start = end - int(drafts) - 1
        if not 0 <= begin <= start < end <= padded_rows:
            raise ValueError("DSpark verification segment exceeds the scheduled query")
        split = min(start + protected_positions, end)
        roles[start:split] = CONTRIBUTOR
        roles[split:end] = RESTRICTED
    return roles


def supports_router(layer) -> bool:
    from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter

    router = layer.router
    return (
        isinstance(router, AscendFusedTopKRouter)
        and router.scoring_func == "sqrtsoftplus"
        and router.top_k == TOP_K
        and router.num_logical_experts >= TOP_K
        and router.renormalize
        and router.tid2eid is None
        and router.bias_vl is None
        and router.custom_routing_function is None
        and router.num_expert_group in (None, 1)
        and router.topk_group in (None, 1)
        and layer.log2phy is None
        and not getattr(layer, "mix_placement", False)
    )


class DSparkExpertPool:
    def __init__(
        self,
        device: torch.device,
        capacity: int,
        protected_positions: int,
        suffix_experts: int,
        *,
        num_speculative_tokens: int,
        num_device_experts: int,
        replay_roles: bool = False,
    ):
        self.protected_positions = protected_positions
        self.suffix_experts = suffix_experts
        self.num_speculative_tokens = num_speculative_tokens
        # Size only the reusable scratch. Graph admission remains with expert offload.
        self.workspace_rows = min(capacity, num_device_experts // TOP_K)
        self.roles = torch.empty(capacity, dtype=torch.int32, device=device)
        # The host roles this batch was prepared from; None until the first batch.
        self.role_values: np.ndarray | None = None
        # Set when a consumer reads roles off the execution stream for a step the pool itself
        # does not restrict.
        self.replay_roles = replay_roles
        self.workspaces: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.active = False
        self.has_native_rows = False
        self.num_rows = 0

    def _prepare(self, batch, draft_counts, prefilling) -> None:
        self.num_rows = batch.num_tokens_after_padding
        if not batch.num_tokens <= self.num_rows <= self.roles.numel():
            raise ValueError("DSpark routing exceeds the token-role buffer")
        values = build_roles(
            query_start_loc=batch.query_start_loc_np[: batch.num_reqs + 1],
            draft_counts=draft_counts,
            is_prefilling=prefilling,
            padded_rows=self.num_rows,
            protected_positions=self.protected_positions,
        )
        self.role_values = values
        self.active = bool(np.any(values == RESTRICTED))
        self.has_native_rows = self.active and bool(np.any(values[: batch.num_tokens] == UNRESTRICTED))
        if self.active or self.replay_roles:
            source = torch.from_numpy(values)
            # Stage each submission independently so a later step cannot
            # overwrite host memory while an asynchronous copy is pending.
            if self.roles.device.type == "npu":
                source = source.pin_memory()
            # Staged for every step a replay consumer exists, restricted rows or none: the device
            # buffer is what a consumer reading roles on the execution stream sees, and a step
            # that leaves it untouched would hand that consumer the roles of whichever step last
            # had a restricted row.
            self.roles[: self.num_rows].copy_(source, non_blocking=True)

    def prepare(self, batch) -> None:
        drafts = None if batch.has_prefill else batch.num_draft_tokens_per_req
        self._prepare(batch, drafts, batch.is_prefilling_np)

    def prepare_capture(self, batch) -> None:
        boundaries = batch.query_start_loc_np[: batch.num_reqs + 1]
        verify_width = self.num_speculative_tokens + 1
        full_verify = batch.num_reqs > 0 and np.all(np.diff(boundaries) == verify_width)
        drafts = [self.num_speculative_tokens] * batch.num_reqs if full_verify else None
        self._prepare(batch, drafts, [False] * batch.num_reqs)

    def route(self, router, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows, experts = logits.shape
        if rows != self.num_rows or experts != router.num_logical_experts or logits.dtype != torch.float32:
            raise ValueError("DSpark routing requires aligned FP32 logits and one row per prepared token role")
        if rows > self.workspace_rows:
            # Large eager decode batches can have many shapes.
            raw_scores = torch.empty_like(logits, memory_format=torch.contiguous_format)
            votes = torch.empty(experts, dtype=torch.int32, device=logits.device)
        else:
            if experts not in self.workspaces:
                self.workspaces[experts] = (
                    torch.empty((self.workspace_rows, experts), dtype=logits.dtype, device=logits.device),
                    torch.empty(experts, dtype=torch.int32, device=logits.device),
                )
            raw_scores, votes = self.workspaces[experts]
            raw_scores = raw_scores[:rows]
        bias = router.e_score_correction_bias
        if bias is None:
            bias = torch.zeros(experts, dtype=logits.dtype, device=logits.device)
        return route_experts(
            logits,
            self.roles[:rows],
            bias.to(dtype=logits.dtype).contiguous(),
            raw_scores,
            votes,
            self.suffix_experts,
            router.routed_scaling_factor,
        )

    def merge_native(
        self,
        routed: tuple[torch.Tensor, torch.Tensor],
        native: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        unrestricted = self.roles[: self.num_rows, None] == UNRESTRICTED
        weights, ids = routed
        native_weights, native_ids = native
        return (
            torch.where(unrestricted, native_weights, weights.to(native_weights.dtype)),
            torch.where(unrestricted, native_ids, ids.to(native_ids.dtype)),
        )
