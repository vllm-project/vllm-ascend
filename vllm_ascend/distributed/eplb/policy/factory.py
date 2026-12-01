# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.distributed.eplb import policy as upstream_policy
from vllm.distributed.eplb.policy import AbstractEplbPolicy, DefaultEplbPolicy

from vllm_ascend.ascend_config import StairConfig
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy

if TYPE_CHECKING:
    from vllm.distributed.eplb.policy import EplbStats

_EPLB_STATS_TYPE = getattr(upstream_policy, "EplbStats", None)


class AscendDefaultEplbPolicy(DefaultEplbPolicy):
    """Default EPLB policy that preserves the placement of zero-load layers."""

    def rebalance_experts(
        self,
        weight: torch.Tensor | EplbStats,
        num_replicas: int | torch.Tensor | None = None,
        num_groups: int | None = None,
        num_nodes: int | None = None,
        num_ranks: int | None = None,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(weight, torch.Tensor):
            assert isinstance(num_replicas, int) and num_groups is not None and num_nodes is not None
            assert num_ranks is not None
            stats = (
                _EPLB_STATS_TYPE(weight, num_replicas, num_groups, num_nodes, num_ranks)
                if _EPLB_STATS_TYPE is not None
                else None
            )
        else:
            stats = weight
            # New vLLM passes the old placement as the second argument.
            if old_global_expert_indices is None:
                assert num_replicas is None or isinstance(num_replicas, torch.Tensor)
                old_global_expert_indices = num_replicas
            weight, num_replicas = stats.global_expert_load_window, stats.num_replicas

        old_cpu = None
        zero_layers = None
        if old_global_expert_indices is not None:
            candidate = old_global_expert_indices.to(device="cpu", dtype=torch.long)
            # Elastic EP scaling hands over a table of the new width with -1 in
            # freshly added slots. Such a table must neither be preserved for
            # zero-load layers nor handed back to the upstream preserve pass,
            # which indexes it by replica slot and breaks on a mismatched
            # width.
            if candidate.shape == (weight.shape[0], num_replicas) and bool((candidate >= 0).all()):
                old_cpu = candidate
                zero_layers = ~weight.cpu().any(dim=-1)
                if bool(zero_layers.all()):
                    return old_cpu.clone()
            else:
                old_global_expert_indices = None

        if stats is None:
            new_indices = super().rebalance_experts(
                weight,
                num_replicas,
                num_groups,
                num_nodes,
                num_ranks,
                old_global_expert_indices,
            )
        else:
            new_indices = super().rebalance_experts(stats, old_global_expert_indices)
        if old_cpu is not None and zero_layers is not None and bool(zero_layers.any()):
            new_indices[zero_layers] = old_cpu[zero_layers]
        return new_indices


def create_eplb_policy(policy: str, stair_config: StairConfig) -> AbstractEplbPolicy:
    """Create the configured Ascend EPLB policy."""
    if policy == "default":
        return AscendDefaultEplbPolicy()
    if policy == "stair":
        return StairEplbPolicy(stair_config)
    raise ValueError(f"Unsupported EPLB policy: {policy!r}")
