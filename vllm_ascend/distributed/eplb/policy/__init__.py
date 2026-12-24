# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from dataclasses import dataclass

import numpy as np
import torch
from vllm.distributed.eplb.policy import EplbStats


@dataclass(frozen=True)
class PreparedLoadStats:
    """Binned counts for all layers or a specified subset in global layer order."""

    values: torch.Tensor
    sample_counts: np.ndarray | None = None
    layer_indices: np.ndarray | None = None
    num_layers: int | None = None
    generation: int | None = None

    def __post_init__(self):
        if (self.layer_indices is None) != (self.num_layers is None):
            raise ValueError("A load shard requires both indices and the global layer count")

    @classmethod
    def shard(cls, values, layer_indices, num_layers, sample_counts=None, generation=None) -> "PreparedLoadStats":
        return cls(values, sample_counts, layer_indices, num_layers, generation)


@dataclass(slots=True)
class AscendEplbStats(EplbStats):
    """One published snapshot. Only the load tensor needs to move to CPU."""

    sample_counts: np.ndarray | None
    layer_indices: np.ndarray | None
    num_layers: int | None
    generation: int
    last_committed_mean_ratios: np.ndarray | None
    rank_node_ids: np.ndarray
    # Set only on the worker's CPU copy. Never send a process group over IPC.
    cpu_group: torch.distributed.ProcessGroup | None = None

    def prepared(self) -> PreparedLoadStats:
        return PreparedLoadStats(
            self.global_expert_load_window, self.sample_counts, self.layer_indices, self.num_layers, self.generation
        )


class RoundRobinLayers:
    """STAIR assigns layer i to rank i % size. Keep all layout operations together."""

    @staticmethod
    def indices(rank: int, size: int, layers: int) -> np.ndarray:
        indices: np.ndarray = np.arange(rank, layers, size, dtype=np.int64)
        indices.setflags(write=False)
        return indices

    @staticmethod
    def select(values: torch.Tensor, rank: int, size: int) -> torch.Tensor:
        return values[:, rank::size]

    @staticmethod
    def capacity(layers: int, size: int) -> int:
        return (layers + size - 1) // size

    @staticmethod
    def pack(dst: torch.Tensor, values: torch.Tensor) -> None:
        bins, layers, experts = values.shape
        size = dst.shape[0]
        rounds, rem = divmod(layers, size)
        if rounds:
            full = values[:, : rounds * size].reshape(bins, rounds, size, experts)
            dst[:, :, :rounds].copy_(full.permute(2, 0, 1, 3))
        if rem:
            dst[:rem, :, rounds].copy_(values[:, rounds * size :].transpose(0, 1))

    @staticmethod
    def merge(merged: torch.Tensor, shards: list[torch.Tensor]) -> None:
        for rank, shard in enumerate(shards):
            dst = merged[rank :: len(shards)]
            dst.copy_(shard[: dst.shape[0]])
