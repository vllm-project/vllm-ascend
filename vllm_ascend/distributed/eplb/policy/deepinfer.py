# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""DeepInfer temporal-peak policy on the existing Ascend async EPLB runtime."""

import numpy as np
import torch
from vllm.distributed.eplb.policy import AbstractEplbPolicy

from vllm_ascend.distributed.eplb.policy import PreparedLoadStats
from vllm_ascend.distributed.eplb.policy.deepinfer_planner import plan_deepinfer_placement


class DeepInferEplbPolicy(AbstractEplbPolicy):
    """Preserve chronological samples until the async CPU planning phase.

    This global policy does not impose STAIR's topology or movement budgets.
    It adds no NPU kernels, per-layer D2H, or forward-path collectives. Replica
    routing, weight movement, and graph-stable mapping commits use Ascend's
    existing runtime. Selecting it leaves the logical router's top-k intact.
    """

    @staticmethod
    def prepare_local_load_stats(load_samples: torch.Tensor) -> PreparedLoadStats:
        return PreparedLoadStats(load_samples)

    @classmethod
    def rebalance_experts(
        cls,
        weight: torch.Tensor | PreparedLoadStats,
        num_replicas: int,
        num_groups: int,
        num_nodes: int,
        num_ranks: int,
        old_global_expert_indices: torch.Tensor | None = None,
        *,
        last_committed_mean_ratios: np.ndarray | None = None,
        rank_node_ids: np.ndarray | None = None,
    ) -> torch.Tensor:
        """Run CPU planning at the existing asynchronous policy boundary."""
        if isinstance(weight, PreparedLoadStats):
            if weight.sample_counts is not None:
                raise ValueError("DeepInfer EPLB requires individual step samples, not aggregated bins")
            values = weight.values
        else:
            values = weight
        # The async adapter has already copied the snapshot to CPU. Reject
        # accidental forward-path use instead of silently synchronizing NPU.
        if values.device.type != "cpu":
            raise ValueError("DeepInfer EPLB planning requires a CPU load snapshot")
        current = old_global_expert_indices
        if current is not None and current.device.type != "cpu":
            raise ValueError("DeepInfer EPLB planning requires a CPU current mapping")
        result = plan_deepinfer_placement(
            values.to(dtype=torch.float64).numpy(),
            num_replicas,
            num_ranks,
            None if current is None else current.numpy(),
        )
        return torch.from_numpy(result).to(dtype=torch.int64 if current is None else current.dtype)
