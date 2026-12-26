# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from dataclasses import dataclass

import numpy as np
import torch
from vllm.distributed.eplb.policy import EplbStats


@dataclass(frozen=True)
class PreparedLoadStats:
    """Policy-prepared load values and optional leading-axis weights.

    ``values`` is ``[layers, experts]`` or
    ``[samples, layers, experts]``. ``sample_counts`` is optional
    ``[samples]`` shared across ranks.
    """

    values: torch.Tensor
    sample_counts: np.ndarray | None = None


@dataclass(slots=True)
class AscendEplbStats(EplbStats):
    """One published snapshot. Only the load tensor needs to move to CPU."""

    sample_counts: np.ndarray | None
    generation: int
    last_committed_mean_ratios: np.ndarray | None
    rank_node_ids: np.ndarray
    # Set only on the worker's CPU copy. Never send a process group over IPC.
    cpu_group: torch.distributed.ProcessGroup | None = None

    def prepared(self) -> PreparedLoadStats:
        return PreparedLoadStats(self.global_expert_load_window, self.sample_counts)
