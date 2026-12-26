# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU building blocks for the STAIR EPLB policy."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from heapq import heapify, heappop, heappush
from multiprocessing.connection import Connection
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import torch
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]
from vllm.distributed import get_eplb_group
from vllm.distributed.eplb.policy import AbstractEplbPolicy, EplbStats

from vllm_ascend.ascend_config import StairConfig
from vllm_ascend.distributed.eplb.policy import PreparedLoadStats
from vllm_ascend.distributed.eplb.policy._stair_process import receive_planner_response, send_planner_request

_MEAN_RATIO_TIE_TOLERANCE = 1e-9
_RISK_TIE_TOLERANCE = 1e-12
_PLANNER_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
_PLANNER_SHUTDOWN_TIMEOUT_SECONDS = 1.0


@dataclass(frozen=True)
class PlacementImbalance:
    """Max-to-average rank-load ratios; 1.0 means perfectly balanced."""

    mean_ratio: float
    p95_ratio: float


@dataclass(frozen=True)
class PlacementPlan:
    """Target experts and sources as aligned ``[ranks, slots]`` arrays.

    At each destination slot, ``source_rank_ids`` and ``source_slot_ids``
    identify that target expert's location in the current placement.
    """

    rank_expert_ids: np.ndarray
    source_rank_ids: np.ndarray
    source_slot_ids: np.ndarray


@dataclass(frozen=True)
class LayerPlan:
    """An accepted placement and its predicted imbalance."""

    placement: PlacementPlan
    predicted_imbalance: PlacementImbalance


@dataclass(frozen=True)
class StairPlan:
    """Fixed-shape placement plan for every model layer.

    The placement and source arrays are ``[layers, ranks, slots]``.
    ``predicted_mean_ratios`` is ``[layers]`` and contains NaN for layers
    without an accepted candidate; those layers keep their current placement
    and same-rank, same-slot sources. All source coordinates index the current
    placement passed to the planner. Callers may persist a predicted ratio only
    after that layer is committed successfully. ``imbalance_ratios`` contains
    per-layer mean/p95 ratios before and after planning.
    """

    rank_expert_ids: np.ndarray
    source_rank_ids: np.ndarray
    source_slot_ids: np.ndarray
    predicted_mean_ratios: np.ndarray
    imbalance_ratios: np.ndarray | None = None


_RankChoice = tuple[float, int, float, float, float]  # risk, rank, mean, variance, variance scale
_PlacementUndoState = tuple[int, int, tuple[float, float, float]]  # rank, slot, previous rank statistics


@dataclass
class _PlacementDecision:
    choices: list[_RankChoice]
    next_choice: int = 0
    tried_feasible_choice: bool = False
    undo_state: _PlacementUndoState | None = None


_ReplicaSearchState = tuple[npt.NDArray[np.int64], int]
# (replica counts, unallocated extra slots)
_MigrationFeasibilityCache = dict[tuple[tuple[int, int], ...], bool]
_VARIANCE_ROUNDOFF_SAFETY_FACTOR = 8
_FLOAT64_EPS: float = float(np.finfo(np.float64).eps)
_FLOAT64_TINY: float = float(np.finfo(np.float64).tiny)


def _variance_roundoff_tolerance(num_experts: int | np.ndarray, scale: float | np.ndarray) -> float | np.ndarray:
    """Bound roundoff from the diagonal and pairwise terms of each rank's variance."""
    num_terms: int | np.ndarray = num_experts * (num_experts + 1) // 2
    return _VARIANCE_ROUNDOFF_SAFETY_FACTOR * num_terms * _FLOAT64_EPS * np.maximum(scale, _FLOAT64_TINY)


class _MigrationConstraints:
    """Track incoming transfers for one bounded LPT search, including rollback."""

    def __init__(
        self,
        current_placement: np.ndarray,
        node_ids: np.ndarray,
        expert_sources: list[list[int]],
        feasibility_cache: _MigrationFeasibilityCache | None,
    ) -> None:
        num_ranks = current_placement.shape[0]
        _, compact_node_ids = np.unique(node_ids, return_inverse=True)
        self.compact_node_ids = compact_node_ids
        self.num_nodes = int(compact_node_ids.max()) + 1
        self.source_candidates = [
            [
                tuple(
                    sorted(
                        sources,
                        key=lambda src_rank: (compact_node_ids[src_rank] != compact_node_ids[dst_rank], src_rank),
                    )
                )
                for sources in expert_sources
            ]
            for dst_rank in range(num_ranks)
        ]
        self.current_has_expert = np.zeros((num_ranks, len(expert_sources)), dtype=bool)
        self.current_has_expert[np.arange(num_ranks)[:, None], current_placement] = True
        self.incoming_counts = np.zeros(num_ranks, dtype=np.int64)
        self.incoming_demands: list[tuple[int, int]] = []
        self.feasibility_cache: _MigrationFeasibilityCache = (
            feasibility_cache if feasibility_cache is not None else {(): True}
        )

    def record_incoming(self, rank_id: int, expert: int) -> bool:
        """Return whether this placement added a demand that needs a source."""
        if self.current_has_expert[rank_id, expert]:
            return False
        self.incoming_demands.append((rank_id, expert))
        self.incoming_counts[rank_id] += 1
        return True

    def undo(self, rank_id: int, expert: int) -> None:
        if not self.current_has_expert[rank_id, expert]:
            last_demand = self.incoming_demands.pop()
            assert last_demand == (rank_id, expert)
            self.incoming_counts[rank_id] -= 1


class _CrossNodeBudget:
    """Share directional transfer limits across all passes of one candidate."""

    def __init__(self, nodes: np.ndarray, limit: int) -> None:
        self.nodes = nodes
        self.limit = limit
        self.outgoing, self.incoming = np.full((2, int(nodes.max()) + 1), limit)
        self.local = nodes[:, None] == nodes
        self.allowed = np.ones_like(self.local)

    def eligible_pairs(self, redirect: bool) -> np.ndarray:
        """Require one open direction for copies and both for swaps."""
        if redirect:
            return self.allowed | self.allowed.T
        return self.allowed & self.allowed.T

    def record(self, src: int, dst: int) -> None:
        """Charge one transfer, keeping local moves available at zero budget."""
        sender, receiver = self.nodes[src], self.nodes[dst]
        if sender == receiver:
            return
        self.outgoing[sender] -= 1
        self.incoming[receiver] -= 1
        if self.outgoing[sender] == 0:
            rows = self.nodes == sender
            self.allowed[rows] = self.local[rows]
        if self.incoming[receiver] == 0:
            columns = self.nodes == receiver
            self.allowed[:, columns] = self.local[:, columns]


class _PairSide(NamedTuple):
    """Original slots and traces for one rank, with a send mask for its current peer."""

    rank: int
    experts: np.ndarray
    traces: np.ndarray
    transferable: np.ndarray


class _Exchange(NamedTuple):
    """Replace retire_slot at src with return_slot from dst.

    A one-way copy uses send_slot = -1. A swap sends the retired slot back,
    while a replica change can send a different slot.
    """

    gain: float
    src: int
    dst: int
    send_slot: int
    return_slot: int
    retire_slot: int

    def apply(
        self,
        current: np.ndarray,
        plan: PlacementPlan,
        blocked: np.ndarray,
        budget: _CrossNodeBudget | None,
        owners: np.ndarray | None,
    ) -> tuple[int, int]:
        """Update the plan, blocked experts, budget and owners. Return the removed and incoming IDs at src."""

        def put(dst: int, slot: int, src: int, src_slot: int) -> None:
            """Record a transfer from the original placement and charge it."""
            expert = current[src, src_slot]
            plan.rank_expert_ids[dst, slot] = expert
            plan.source_rank_ids[dst, slot] = src
            plan.source_slot_ids[dst, slot] = src_slot
            blocked[dst, expert] = True
            if budget is not None:
                budget.record(src, dst)

        src, dst = self.src, self.dst
        removed = int(current[src, self.retire_slot])
        incoming = int(current[dst, self.return_slot])
        put(src, self.retire_slot, dst, self.return_slot)
        if self.send_slot >= 0:
            put(dst, self.return_slot, src, self.send_slot)
        if owners is not None:
            owners[src, removed] = False
            owners[src, incoming] = True
            if self.send_slot >= 0:
                owners[dst, incoming] = False
                owners[dst, current[src, self.send_slot]] = True
        return removed, incoming


class StairEplbPolicy(AbstractEplbPolicy):
    """STAIR load statistics and placement planning."""

    def __init__(self, config: StairConfig) -> None:
        self.config = config
        self._planner_process: subprocess.Popen[bytes] | None = None
        self._planner_connection: Connection | None = None

    def _start_planner_process(self) -> None:
        process = self._planner_process
        if process is not None and process.poll() is None:
            return
        self._stop_planner_process()

        parent_socket, child_socket = socket.socketpair()
        environment = os.environ.copy()
        environment.update(_PLANNER_THREAD_ENV)
        try:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "vllm_ascend.distributed.eplb.policy._stair_process",
                    str(child_socket.fileno()),
                ],
                pass_fds=(child_socket.fileno(),),
                close_fds=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=environment,
            )
        except Exception:
            parent_socket.close()
            child_socket.close()
            raise
        child_socket.close()
        self._planner_process = process
        self._planner_connection = Connection(parent_socket.detach())

    def _stop_planner_process(self) -> None:
        connection = getattr(self, "_planner_connection", None)
        process = getattr(self, "_planner_process", None)
        self._planner_connection = None
        self._planner_process = None

        if connection is not None:
            connection.close()
        if process is None:
            return
        try:
            process.wait(timeout=_PLANNER_SHUTDOWN_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=_PLANNER_SHUTDOWN_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.stderr is not None:
            process.stderr.close()

    def _plan_in_subprocess(
        self,
        logical_load_values: np.ndarray,
        current_rank_expert_ids: np.ndarray,
        last_committed_mean_ratios: np.ndarray,
        rank_node_ids: np.ndarray,
        config: StairConfig,
        sample_counts: np.ndarray | None = None,
    ) -> StairPlan:
        """Run one CPU plan in STAIR's persistent subprocess."""
        self._start_planner_process()
        connection = self._planner_connection
        if connection is None:
            raise RuntimeError("STAIR planner subprocess did not provide a socket")
        try:
            send_planner_request(
                connection,
                (
                    logical_load_values,
                    current_rank_expert_ids,
                    last_committed_mean_ratios,
                    rank_node_ids,
                    asdict(config),
                    sample_counts,
                ),
            )
            remote_error_type, remote_error, plan_fields = receive_planner_response(connection)
        except (EOFError, OSError, TypeError, ValueError) as error:
            process = self._planner_process
            details = (
                process.stderr.read().decode(errors="replace").strip()
                if process is not None and process.poll() is not None and process.stderr is not None
                else ""
            )
            self._stop_planner_process()
            message = "STAIR planner subprocess terminated unexpectedly"
            if details:
                message += f": {details}"
            raise RuntimeError(message) from error
        if remote_error is not None:
            error_class = ValueError if remote_error_type == "ValueError" else RuntimeError
            raise error_class(f"STAIR planner subprocess failed:\n{remote_error.rstrip()}")
        if plan_fields is None:
            raise RuntimeError("STAIR planner subprocess returned no plan")
        return StairPlan(*plan_fields)

    def rebalance_experts(
        self,
        stats: torch.Tensor | PreparedLoadStats | EplbStats,
        num_replicas: int | torch.Tensor | None = None,
        num_groups: int | None = None,
        num_nodes: int | None = None,
        num_ranks: int | None = None,
        old_global_expert_indices: torch.Tensor | None = None,
        *,
        last_committed_mean_ratios: np.ndarray | None = None,
        rank_node_ids: np.ndarray | None = None,
    ) -> torch.Tensor:
        """Plan from upstream EPLB stats or Ascend's prepared load samples."""
        if isinstance(stats, EplbStats):
            if old_global_expert_indices is None:
                assert num_replicas is None or isinstance(num_replicas, torch.Tensor)
                old_global_expert_indices = num_replicas
            num_replicas, num_groups, num_nodes, num_ranks = (
                stats.num_replicas,
                stats.num_groups,
                stats.num_nodes,
                stats.num_gpus,
            )
            stats = stats.global_expert_load_window
        assert (
            isinstance(num_replicas, int) and num_nodes is not None and num_ranks is not None and num_groups is not None
        )
        assert isinstance(stats, (torch.Tensor, PreparedLoadStats))
        if num_ranks < 1 or num_replicas < 1 or num_replicas % num_ranks:
            raise ValueError("STAIR requires equal rank capacity")
        if old_global_expert_indices is None:
            raise ValueError("STAIR requires the current expert placement")

        current_map = old_global_expert_indices.cpu()
        if current_map.ndim != 2 or current_map.shape[1] != num_replicas:
            raise ValueError("current expert placement must be [layers, num_replicas]")
        if isinstance(stats, PreparedLoadStats):
            if stats.values.device.type != "cpu" or stats.sample_counts is None:
                raise ValueError("prepared STAIR statistics require CPU values and sample counts")
            logical_load_values = stats.values.to(dtype=torch.float64).numpy()
            sample_counts = stats.sample_counts
        else:
            logical_load_values = stats.to(device="cpu", dtype=torch.float64).numpy()
            if logical_load_values.ndim == 2:
                logical_load_values = logical_load_values[None, ...]
            sample_counts = None
        if logical_load_values.ndim != 3 or logical_load_values.shape[1] != current_map.shape[0]:
            raise ValueError("weight must be [samples, layers, logical_experts] and match the placement")

        current_placement = current_map.numpy().reshape(current_map.shape[0], num_ranks, num_replicas // num_ranks)
        if last_committed_mean_ratios is None:
            last_committed_mean_ratios = np.full(current_placement.shape[0], np.nan)
        if rank_node_ids is None:
            if num_ranks % num_nodes:
                raise ValueError("STAIR cannot infer topology with unequal ranks per node")
            node_ids: np.ndarray = np.arange(num_ranks, dtype=np.int64) // (num_ranks // num_nodes)
        else:
            node_ids = np.asarray(rank_node_ids)
            if node_ids.shape != (num_ranks,) or not np.issubdtype(node_ids.dtype, np.integer) or np.any(node_ids < 0):
                raise ValueError("rank_node_ids must contain one non-negative integer per rank")
            if len(np.unique(node_ids)) != num_nodes:
                raise ValueError("num_nodes must match the distinct rank_node_ids")
        cpu_group = get_eplb_group().cpu_group
        if cpu_group.size() != num_ranks:
            raise RuntimeError("STAIR topology does not match the stage-local EPLB group")

        plan = self.plan_sharded_rebalance(
            logical_load_values=logical_load_values,
            current_rank_expert_ids=current_placement,
            last_committed_mean_ratios=last_committed_mean_ratios,
            rank_node_ids=node_ids,
            config=self.config,
            sample_counts=sample_counts,
            cpu_group=cpu_group,
        )
        target = torch.from_numpy(plan.rank_expert_ids.reshape(current_map.shape)).to(dtype=current_map.dtype)
        target.source_rank_ids = plan.source_rank_ids
        target.source_slot_ids = plan.source_slot_ids
        target.predicted_mean_ratios = plan.predicted_mean_ratios

        if plan.imbalance_ratios is None:
            raise RuntimeError("STAIR planner returned no imbalance summary")
        target.predicted_imbalance_summary = tuple(np.mean(plan.imbalance_ratios, axis=0).tolist())
        return target

    @staticmethod
    def _load_bin_boundaries(num_samples: int, max_bins: int) -> tuple[np.ndarray, np.ndarray]:
        if num_samples < 1 or max_bins < 1:
            raise ValueError("load binning requires samples and a positive bin limit")
        num_bins = min(num_samples, max_bins)
        boundaries: npt.NDArray[np.intp] = np.arange(num_bins + 1) * num_samples // num_bins
        return boundaries, np.diff(boundaries).astype(np.int64)

    def prepare_local_load_stats(self, load_samples: torch.Tensor) -> PreparedLoadStats:
        """Compress local temporal samples into weighted STAIR bins."""
        boundaries, samples_per_bin = self._load_bin_boundaries(load_samples.shape[0], self.config.load_window_bins)
        load_sums_per_bin = torch.stack(
            [
                load_samples[start:end].sum(dim=0, dtype=load_samples.dtype)
                for start, end in zip(boundaries[:-1], boundaries[1:])
            ]
        )
        return PreparedLoadStats(load_sums_per_bin, samples_per_bin)

    @staticmethod
    def compress_load_window(load_samples: np.ndarray, max_bins: int) -> tuple[np.ndarray, np.ndarray]:
        """Compress [steps, layers, experts] into bin means and sample counts."""
        values = np.asarray(load_samples, dtype=np.float64)
        if values.ndim != 3 or values.shape[0] == 0 or not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("load_samples must be finite non-negative [steps, layers, experts]")
        boundaries, sample_counts = StairEplbPolicy._load_bin_boundaries(values.shape[0], max_bins)
        compressed = np.stack(
            [values[start:end].mean(axis=0, dtype=np.float64) for start, end in zip(boundaries[:-1], boundaries[1:])]
        )
        return compressed, sample_counts

    @staticmethod
    def weighted_moments(
        load_samples: np.ndarray, sample_counts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return frequency-weighted mean, sample variance, and covariance."""
        values = np.asarray(load_samples, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] == 0 or not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("load_samples must be finite non-negative [bins, experts]")
        counts = np.asarray(sample_counts)
        if counts.shape != (values.shape[0],) or not np.issubdtype(counts.dtype, np.integer) or np.any(counts <= 0):
            raise ValueError("sample_counts must contain one positive integer per bin")
        counts = counts.astype(np.int64, copy=False)
        total_sample_count = int(counts.sum())
        mean = np.sum(values * counts[:, None], axis=0, dtype=np.float64) / total_sample_count
        centered = values - mean
        if total_sample_count == 1:
            variance = np.zeros(values.shape[1], dtype=np.float64)
            return mean, variance, np.zeros((values.shape[1], values.shape[1]), dtype=np.float64)
        covariance = (centered * counts[:, None]).T @ centered / (total_sample_count - 1)
        covariance = (covariance + covariance.T) * 0.5
        return mean, np.diag(covariance).copy(), covariance

    @staticmethod
    def placement_replica_counts(rank_expert_ids: np.ndarray, num_experts: int) -> np.ndarray:
        """Validate [ranks, slots] expert IDs and count each expert's replicas."""
        placement = np.asarray(rank_expert_ids)
        if placement.ndim != 2 or not np.issubdtype(placement.dtype, np.integer):
            raise ValueError("rank_expert_ids must be an integer [ranks, slots] array")
        if num_experts < 1:
            raise ValueError("num_experts must be positive")
        if np.any(placement < 0) or np.any(placement >= num_experts):
            raise ValueError("rank_expert_ids contains an out-of-range expert")
        placement = placement.astype(np.int64, copy=False)
        replica_counts = np.bincount(placement.ravel(), minlength=num_experts)
        if np.any(replica_counts == 0) or any(len(set(rank)) != len(rank) for rank in placement.tolist()):
            raise ValueError("rank_expert_ids must cover every expert without rank-local duplicates")
        return replica_counts

    @classmethod
    def placement_imbalance(
        cls, load_samples: np.ndarray, sample_counts: np.ndarray, rank_expert_ids: np.ndarray
    ) -> PlacementImbalance:
        """Return weighted mean and nearest-rank p95 max-to-average ratios."""
        values = np.asarray(load_samples, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] == 0 or not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("load_samples must be finite non-negative [bins, experts]")
        counts = np.asarray(sample_counts)
        if counts.shape != (values.shape[0],) or not np.issubdtype(counts.dtype, np.integer) or np.any(counts <= 0):
            raise ValueError("sample_counts must contain one positive integer per bin")
        counts = counts.astype(np.int64, copy=False)
        placement = np.asarray(rank_expert_ids)
        replica_counts = cls.placement_replica_counts(placement, values.shape[1])
        # Gather [ranks, slots, bins] and reduce slots in the original order.
        per_copy = values.T / replica_counts[:, None]
        rank_loads = np.ascontiguousarray(per_copy[placement].sum(axis=1).T)
        sample_total_loads = rank_loads.sum(axis=1)
        imbalance_ratios = np.ones(values.shape[0], dtype=np.float64)
        nonzero_load_samples = sample_total_loads > 0
        imbalance_ratios[nonzero_load_samples] = rank_loads[nonzero_load_samples].max(axis=1) / (
            sample_total_loads[nonzero_load_samples] / placement.shape[0]
        )
        # Roundoff on equal loads must not produce an invalid anchor for the next window.
        np.maximum(imbalance_ratios, 1.0, out=imbalance_ratios)
        imbalance_order = np.argsort(imbalance_ratios, kind="stable")
        cumulative_sample_counts = np.cumsum(counts[imbalance_order])
        p95_rank = max(1, int(np.ceil(0.95 * int(cumulative_sample_counts[-1]))))
        p95_index = np.searchsorted(cumulative_sample_counts, p95_rank, side="left")
        p95_ratio = imbalance_ratios[imbalance_order[p95_index]]
        mean_ratio = np.sum(imbalance_ratios * counts, dtype=np.float64) / counts.sum()
        return PlacementImbalance(float(mean_ratio), float(p95_ratio))

    @staticmethod
    def expert_risk(expert_means: np.ndarray, expert_variances: np.ndarray, z_score: float) -> np.ndarray:
        """Return ``mean + z_score * sqrt(variance)`` for each expert."""
        averages = np.asarray(expert_means, dtype=np.float64)
        variances = np.asarray(expert_variances, dtype=np.float64)
        if (
            averages.ndim != 1
            or variances.shape != averages.shape
            or not np.all(np.isfinite(averages))
            or not np.all(np.isfinite(variances))
            or np.any(averages < 0)
            or np.any(variances < 0)
            or not np.isfinite(z_score)
            or z_score < 0
        ):
            raise ValueError("STAIR expert moments and z-score must be finite and non-negative")
        return averages + z_score * np.sqrt(variances)

    @classmethod
    def gated_layer_imbalance(
        cls,
        load_samples: np.ndarray,
        sample_counts: np.ndarray,
        current_rank_expert_ids: np.ndarray,
        last_committed_mean_ratio: float | None,
        config: StairConfig,
        current_imbalance: PlacementImbalance | None = None,
    ) -> PlacementImbalance | None:
        """Return current imbalance when a layer passes load and hysteresis gates.

        Loads are ``[bins, experts]``, counts are ``[bins]``, and placement is
        ``[ranks, slots]``. ``last_committed_mean_ratio`` is the prediction saved
        only after a real placement commit; ``None`` or NaN means no anchor yet.
        Return the current imbalance for a nonzero window without an anchor or
        when either threshold fires; return ``None`` for an all-zero window or
        when neither threshold fires.
        """
        values = np.asarray(load_samples, dtype=np.float64)
        if current_imbalance is None:
            current_imbalance = cls.placement_imbalance(values, sample_counts, current_rank_expert_ids)
        if not np.any(values):
            return None
        if last_committed_mean_ratio is None or np.isnan(last_committed_mean_ratio):
            return current_imbalance
        if not np.isfinite(last_committed_mean_ratio) or last_committed_mean_ratio < 1:
            raise ValueError("last_committed_mean_ratio must be NaN or a finite ratio no smaller than one")

        current_balance = 1.0 / current_imbalance.mean_ratio
        committed_balance = 1.0 / last_committed_mean_ratio
        if (
            current_balance / committed_balance <= config.relative_balance_threshold
            or current_balance <= config.absolute_balance_threshold
        ):
            return current_imbalance
        return None

    # FlashTree-style search over per-expert replica counts.
    @staticmethod
    def _allocate_extra_replicas(
        expert_risks: np.ndarray,
        replica_counts: np.ndarray,
        extra_slots: int,
        num_ranks: int,
        eligible_experts: tuple[int, ...],
    ) -> np.ndarray | None:
        """Greedily allocate slots by descending risk per existing replica."""
        allocated_counts = replica_counts.copy()
        candidates = [
            (-(expert_risks[expert] / allocated_counts[expert]), expert)
            for expert in eligible_experts
            if allocated_counts[expert] < num_ranks
        ]
        heapify(candidates)
        for _ in range(extra_slots):
            if not candidates:
                return None
            _, expert = heappop(candidates)
            allocated_counts[expert] += 1
            if allocated_counts[expert] < num_ranks:
                heappush(
                    candidates,
                    (-(expert_risks[expert] / allocated_counts[expert]), expert),
                )
        return allocated_counts

    @staticmethod
    def _candidate_group_budgets(center_budget: int, min_budget: int, max_budget: int, budget_radius: int) -> list[int]:
        """Enumerate valid budgets from nearest to farthest from the center."""
        budgets: list[int] = []
        for distance in range(budget_radius + 1):
            values = (center_budget,) if distance == 0 else (center_budget - distance, center_budget + distance)
            budgets.extend(value for value in values if min_budget <= value <= max_budget)
        return budgets

    @classmethod
    def _expand_replica_search_stage(
        cls,
        expert_risks: np.ndarray,
        search_beam: list[_ReplicaSearchState],
        current_experts: tuple[int, ...],
        later_experts: tuple[int, ...],
        *,
        num_ranks: int,
        budget_radius: int,
        beam_size: int,
    ) -> list[_ReplicaSearchState]:
        """Expand and prune one stage using a cheap replica-risk score."""
        stage_expansions = []
        eligible_experts = current_experts + later_experts
        for replica_counts, unallocated_slots in search_beam:
            baseline_completion = cls._allocate_extra_replicas(
                expert_risks, replica_counts, unallocated_slots, num_ranks, eligible_experts
            )
            if baseline_completion is None:
                continue
            center_budget = int(
                np.sum(baseline_completion[list(current_experts)] - replica_counts[list(current_experts)])
            )
            current_capacity = sum(num_ranks - replica_counts[expert] for expert in current_experts)
            later_capacity = sum(num_ranks - replica_counts[expert] for expert in later_experts)
            min_budget = max(0, unallocated_slots - later_capacity)
            max_budget = min(unallocated_slots, current_capacity)
            for budget in cls._candidate_group_budgets(center_budget, min_budget, max_budget, budget_radius):
                stage_replica_counts = cls._allocate_extra_replicas(
                    expert_risks, replica_counts, budget, num_ranks, current_experts
                )
                if stage_replica_counts is None:
                    continue
                candidate_completion = cls._allocate_extra_replicas(
                    expert_risks,
                    stage_replica_counts,
                    unallocated_slots - budget,
                    num_ranks,
                    later_experts,
                )
                if candidate_completion is not None:
                    stage_expansions.append((stage_replica_counts, unallocated_slots - budget, candidate_completion))

        unique_expansions = {
            tuple(stage_counts): (stage_counts, unallocated_slots, completion)
            for stage_counts, unallocated_slots, completion in stage_expansions
        }

        def screening_key(expansion):
            stage_counts, _, candidate_completion = expansion
            max_per_replica_risk = float(np.max(expert_risks / candidate_completion))
            # Lexicographic vectors make equal-risk screening deterministic.
            return max_per_replica_risk, tuple(candidate_completion), tuple(stage_counts)

        ranked_expansions = sorted(unique_expansions.values(), key=screening_key)
        return [
            (stage_counts, unallocated_slots) for stage_counts, unallocated_slots, _ in ranked_expansions[:beam_size]
        ]

    @classmethod
    def replica_candidates(
        cls,
        expert_risks: np.ndarray,
        total_slots: int,
        num_ranks: int,
        *,
        num_stages: int,
        budget_radius: int,
        beam_size: int,
        candidate_score: Callable[[np.ndarray], float],
    ) -> list[np.ndarray]:
        """Return at most ``beam_size`` unique candidates, best score first.

        ``candidate_score`` is lower-is-better and runs only on final candidates.
        """
        risks = np.asarray(expert_risks, dtype=np.float64)
        num_experts = risks.size
        if risks.ndim != 1 or num_experts == 0 or not np.all(np.isfinite(risks)) or np.any(risks < 0):
            raise ValueError("expert_risks must be a finite non-negative vector")
        integer_controls = (
            ("total_slots", total_slots),
            ("num_ranks", num_ranks),
            ("num_stages", num_stages),
            ("budget_radius", budget_radius),
            ("beam_size", beam_size),
        )
        for name, value in integer_controls:
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer")
        if num_ranks < 1 or num_stages < 1 or budget_radius < 0 or beam_size < 1:
            raise ValueError("num_ranks, num_stages, and beam_size must be positive; budget_radius cannot be negative")
        if not num_experts <= total_slots <= num_experts * num_ranks or total_slots % num_ranks != 0:
            raise ValueError("total_slots must form an equal-capacity rank placement")
        if not callable(candidate_score):
            raise ValueError("candidate_score must be callable")

        experts_by_descending_risk = sorted(range(num_experts), key=lambda expert: (-risks[expert], expert))
        stage_count = min(num_stages, num_experts)
        expert_groups = [tuple(group) for group in np.array_split(experts_by_descending_risk, stage_count)]
        search_beam: list[_ReplicaSearchState] = [(np.ones(num_experts, dtype=np.int64), total_slots - num_experts)]

        for group_index, current_experts in enumerate(expert_groups[:-1]):
            later_experts = tuple(expert for later_group in expert_groups[group_index + 1 :] for expert in later_group)
            search_beam = cls._expand_replica_search_stage(
                risks,
                search_beam,
                current_experts,
                later_experts,
                num_ranks=num_ranks,
                budget_radius=budget_radius,
                beam_size=beam_size,
            )

        final_candidates_by_counts = {}
        for replica_counts, unallocated_slots in search_beam:
            candidate = cls._allocate_extra_replicas(
                risks, replica_counts, unallocated_slots, num_ranks, expert_groups[-1]
            )
            if candidate is not None:
                final_candidates_by_counts[tuple(candidate)] = candidate
        return sorted(
            final_candidates_by_counts.values(),
            key=lambda candidate: (candidate_score(candidate), tuple(candidate)),
        )[:beam_size]

    @classmethod
    def incremental_replica_candidates(
        cls,
        risks: np.ndarray,
        current_placement: np.ndarray,
        num_ranks: int,
        max_replica_changes: int,
        *,
        num_stages: int,
        budget_radius: int,
        beam_size: int,
    ) -> list[np.ndarray]:
        """Move current replica counts toward FlashTree candidates."""
        current = cls.placement_replica_counts(current_placement, len(risks))
        score = lambda replicas: float(np.max(risks / replicas))
        targets = cls.replica_candidates(
            risks,
            current_placement.size,
            num_ranks,
            num_stages=num_stages,
            budget_radius=budget_radius,
            beam_size=beam_size,
            candidate_score=score,
        )
        candidates = {tuple(current): current.copy()}
        for target in targets:
            candidate = current.copy()
            for _ in range(max_replica_changes):
                receivers = np.flatnonzero(candidate < target)
                donors = np.flatnonzero(candidate > target)
                if not receivers.size or not donors.size:
                    break
                receiver = min(receivers, key=lambda expert: (-risks[expert] / candidate[expert], expert))
                donor = min(donors, key=lambda expert: (risks[expert] / (candidate[expert] - 1), expert))
                candidate = candidate.copy()
                candidate[receiver] += 1
                candidate[donor] -= 1
                candidates[tuple(candidate)] = candidate
        ordered = sorted(candidates.values(), key=lambda replicas: (score(replicas), tuple(replicas)))
        selected = ordered[:beam_size]
        if not any(np.array_equal(candidate, current) for candidate in selected):
            selected[-1] = current
        return selected

    @staticmethod
    def _updated_rank_variance(
        expert: int,
        rank_experts: np.ndarray,
        current_variance: float,
        current_scale: float,
        expert_variances: np.ndarray,
        expert_covariance: np.ndarray,
        replica_counts: np.ndarray,
    ) -> tuple[float, float]:
        """Add one replica's scaled variance and covariance to a rank.

        ``rank_experts`` contains expert IDs already placed on that rank. The
        result uses total replica counts for load splitting and clips only
        floating-point roundoff below zero.
        """
        expert_replica_count = replica_counts[expert]
        variance_increment = expert_variances[expert] / expert_replica_count**2
        updated_scale = current_scale + abs(variance_increment)
        for existing_expert in rank_experts:
            covariance_increment = (
                2
                * expert_covariance[expert, existing_expert]
                / (expert_replica_count * replica_counts[existing_expert])
            )
            variance_increment += covariance_increment
            updated_scale += abs(covariance_increment)
        updated_variance = current_variance + variance_increment
        roundoff_tolerance = _variance_roundoff_tolerance(len(rank_experts) + 1, updated_scale)
        if updated_variance < -roundoff_tolerance:
            raise ValueError("expert covariance produces a negative rank variance")
        return max(float(updated_variance), 0.0), updated_scale

    @staticmethod
    def _match_local_sources(
        choices: list[tuple[int, ...]], num_ranks: int, limit: int, *, ordered: bool
    ) -> list[int] | None:
        """Find a feasible sender for each demand, or return None.

        Feasibility checks can use any matching. Final plans preserve the original DFS order.
        """
        remaining = [limit] * num_ranks
        matched = [-1] * len(choices)
        flexible = []
        # Reserve forced sends first. Even a late demand can rule out a sender.
        for index, sources in enumerate(choices):
            if not sources:
                return None
            if len(sources) == 1:
                src = sources[0]
                remaining[src] -= 1
                if remaining[src] < 0:
                    return None
                matched[index] = src
            else:
                flexible.append(index)
        if not flexible:
            return matched

        owners: list[list[int]] = [[] for _ in remaining]

        def augment(index: int, seen: set[int]) -> bool:
            # Move only provisional assignments. Visit each sender at most once per search.
            for src in choices[index]:
                if src in seen or not remaining[src]:
                    continue
                seen.add(src)
                assigned = owners[src]
                if len(assigned) < remaining[src]:
                    assigned.append(index)
                else:
                    for pos, other in enumerate(assigned):
                        if augment(other, seen):
                            assigned[pos] = index
                            break
                    else:
                        continue
                matched[index] = src
                return True
            return False

        # A feasibility check can stop at any complete matching.
        for index in flexible:
            if not augment(index, set()):
                return None
        if not ordered:
            return matched

        # Freeze one choice at a time. Reassign only the still-flexible suffix.
        for index in flexible:
            owners[matched[index]].remove(index)
            if not augment(index, set()):
                return None
            src = matched[index]
            owners[src].remove(index)
            remaining[src] -= 1
        return matched

    @staticmethod
    def _has_feasible_migration_sources(
        constraints: _MigrationConstraints,
        rank_transfer_limit: int,
        cross_node_transfer_limit: int,
    ) -> bool:
        """Check source feasibility for ``(destination rank, expert)`` demands."""
        demands = constraints.incoming_demands
        migration_key = tuple(sorted(demands))
        cached = constraints.feasibility_cache.get(migration_key)
        if cached is not None:
            return cached
        compact_node_ids = constraints.compact_node_ids
        num_nodes = constraints.num_nodes
        candidates = [constraints.source_candidates[dst_rank][expert] for dst_rank, expert in demands]
        if num_nodes == 1 and rank_transfer_limit > 0:
            # lpt_placement already enforces the receiver limit.
            sources = StairEplbPolicy._match_local_sources(
                candidates, len(compact_node_ids), rank_transfer_limit, ordered=False
            )
            constraints.feasibility_cache[migration_key] = sources is not None
            return sources is not None
        if rank_transfer_limit == -1:
            rank_transfer_limit = len(demands)
        if cross_node_transfer_limit == -1:
            cross_node_transfer_limit = len(demands)
        source_usage = [0] * len(compact_node_ids)
        cross_out = [0] * num_nodes
        cross_in = [0] * num_nodes
        max_cross_transfers = min(len(demands), num_nodes * cross_node_transfer_limit)
        failed_states: set[tuple[int, int, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = set()

        def assign(demand_index: int, remaining_cross_transfers: int) -> bool:
            if demand_index == len(demands):
                return True
            state = (
                demand_index,
                remaining_cross_transfers,
                tuple(source_usage),
                tuple(cross_out),
                tuple(cross_in),
            )
            if state in failed_states:
                return False
            dst_rank, _ = demands[demand_index]
            dst_node = compact_node_ids[dst_rank]
            for src_rank in candidates[demand_index]:
                src_node = compact_node_ids[src_rank]
                crosses_node = src_node != dst_node
                if source_usage[src_rank] >= rank_transfer_limit or crosses_node > remaining_cross_transfers:
                    continue
                if crosses_node and (
                    cross_out[src_node] >= cross_node_transfer_limit or cross_in[dst_node] >= cross_node_transfer_limit
                ):
                    continue
                source_usage[src_rank] += 1
                cross_out[src_node] += crosses_node
                cross_in[dst_node] += crosses_node
                if assign(demand_index + 1, remaining_cross_transfers - crosses_node):
                    return True
                cross_in[dst_node] -= crosses_node
                cross_out[src_node] -= crosses_node
                source_usage[src_rank] -= 1
            failed_states.add(state)
            return False

        feasible = assign(0, max_cross_transfers)
        constraints.feasibility_cache[migration_key] = feasible
        return feasible

    @staticmethod
    def _migration_sources(
        current_placement: np.ndarray,
        target_placement: np.ndarray,
        rank_transfer_limit: int,
        cross_node_transfer_limit: int,
        expert_sources: list[list[int]],
        rank_node_ids: np.ndarray,
    ) -> np.ndarray | None:
        """Globally assign sources within per-rank and cross-node budgets."""
        source_rank_ids = np.full_like(target_placement, -1)
        node_ids = np.asarray(rank_node_ids)
        unique_nodes, compact_node_ids = np.unique(node_ids, return_inverse=True)
        assigned = target_placement >= 0
        retained = assigned & np.any(target_placement[:, :, None] == current_placement[:, None, :], axis=2)
        destination_ranks = np.broadcast_to(np.arange(current_placement.shape[0])[:, None], target_placement.shape)
        source_rank_ids[retained] = destination_ranks[retained]
        incoming_mask = assigned & ~retained
        incoming = incoming_mask.sum(axis=1)
        demands = [
            (int(dst_rank), int(slot), int(target_placement[dst_rank, slot]))
            for dst_rank, slot in np.argwhere(incoming_mask)
        ]
        if rank_transfer_limit == -1 and cross_node_transfer_limit == -1:
            source_usage: npt.NDArray[np.int64] = np.zeros(len(compact_node_ids), dtype=np.int64)
            for dst_rank, slot, expert in demands:
                dst_node = compact_node_ids[dst_rank]
                candidates = expert_sources[expert]
                if not candidates:
                    return None
                src_rank = min(
                    candidates,
                    key=lambda src_rank: (
                        compact_node_ids[src_rank] != dst_node,
                        source_usage[src_rank],
                        src_rank,
                    ),
                )
                source_rank_ids[dst_rank, slot] = src_rank
                source_usage[src_rank] += 1
            return source_rank_ids
        bounded_single_node = rank_transfer_limit > 0 and len(unique_nodes) == 1
        if rank_transfer_limit == -1:
            rank_transfer_limit = len(demands)
        if cross_node_transfer_limit == -1:
            cross_node_transfer_limit = len(demands)
        if np.any(incoming > rank_transfer_limit):
            return None
        if bounded_single_node:
            choices = [tuple(sorted(expert_sources[expert])) for _, _, expert in demands]
            matched = StairEplbPolicy._match_local_sources(
                choices, len(current_placement), rank_transfer_limit, ordered=True
            )
            if matched is None:
                return None
            source_rank_ids[incoming_mask] = matched
            return source_rank_ids

        source_usage = np.zeros(current_placement.shape[0], dtype=np.int64)
        cross_out: npt.NDArray[np.int64] = np.zeros(len(unique_nodes), dtype=np.int64)
        cross_in: npt.NDArray[np.int64] = np.zeros(len(unique_nodes), dtype=np.int64)
        max_cross_transfers = min(len(demands), len(unique_nodes) * cross_node_transfer_limit)
        candidates_by_demand = [
            sorted(
                expert_sources[expert],
                key=lambda src_rank: (
                    compact_node_ids[src_rank] != compact_node_ids[dst_rank],
                    src_rank,
                ),
            )
            for dst_rank, _, expert in demands
        ]
        failed_states: set[tuple[int, int, bytes, bytes, bytes]] = set()

        def assign(demand_index: int, remaining_cross_transfers: int) -> bool:
            if demand_index == len(demands):
                return True
            state = (
                demand_index,
                remaining_cross_transfers,
                source_usage.tobytes(),
                cross_out.tobytes(),
                cross_in.tobytes(),
            )
            if state in failed_states:
                return False
            dst_rank, slot, _ = demands[demand_index]
            dst_node = compact_node_ids[dst_rank]
            for src_rank in candidates_by_demand[demand_index]:
                src_node = compact_node_ids[src_rank]
                crosses_node = src_node != dst_node
                if source_usage[src_rank] >= rank_transfer_limit or crosses_node > remaining_cross_transfers:
                    continue
                if crosses_node and (
                    cross_out[src_node] >= cross_node_transfer_limit or cross_in[dst_node] >= cross_node_transfer_limit
                ):
                    continue
                source_usage[src_rank] += 1
                cross_out[src_node] += crosses_node
                cross_in[dst_node] += crosses_node
                source_rank_ids[dst_rank, slot] = src_rank
                if assign(demand_index + 1, remaining_cross_transfers - crosses_node):
                    return True
                source_rank_ids[dst_rank, slot] = -1
                cross_in[dst_node] -= crosses_node
                cross_out[src_node] -= crosses_node
                source_usage[src_rank] -= 1
            failed_states.add(state)
            return False

        for cross_budget in range(max_cross_transfers + 1):
            if assign(0, cross_budget):
                return source_rank_ids
        return None

    @staticmethod
    def _match_placement_ranks(
        current_has_expert: np.ndarray,
        placement: np.ndarray,
        placed_has_expert: np.ndarray,
        compact_node_ids: np.ndarray,
        num_nodes: int,
        cross_node_transfer_limit: int,
        node_has_expert: np.ndarray | None = None,
    ) -> np.ndarray:
        """Permute homogeneous ranks to maximize expert overlap with current placement.

        Preserves every rank's exact planned expert set and ``(mean, variance,
        risk)`` profile. When ``cross_node_transfer_limit`` is finite, ranks are
        matched independently within each node so cross-node transfer budgets
        remain invariant. When unlimited, ranks are matched globally to minimize
        cross-node transfers first, then total remote transfers, preferring the
        identity permutation on exact ties.
        """
        num_ranks, slots_per_rank = placement.shape
        if num_ranks <= 1:
            return placement

        current_int: npt.NDArray[np.int64] = current_has_expert.astype(np.int64)
        placed_int: npt.NDArray[np.int64] = placed_has_expert.astype(np.int64)

        if cross_node_transfer_limit != -1:
            matched = placement.copy()
            for node_id in range(num_nodes):
                node_ranks = np.flatnonzero(compact_node_ids == node_id)
                if node_ranks.size <= 1:
                    continue
                local_overlap = current_int[node_ranks] @ placed_int[node_ranks].T
                remote_transfers = slots_per_rank - local_overlap
                n_local = node_ranks.size
                not_identity = (np.arange(n_local)[:, None] != np.arange(n_local)[None, :]).astype(np.int64)
                cost = (n_local + 1) * remote_transfers + not_identity
                _, col_ind = linear_sum_assignment(cost)
                matched[node_ranks] = placement[node_ranks[col_ind]]
            return matched

        local_overlap = current_int @ placed_int.T
        remote_transfers = slots_per_rank - local_overlap
        not_identity = (np.arange(num_ranks)[:, None] != np.arange(num_ranks)[None, :]).astype(np.int64)
        w_remote = num_ranks + 1
        if num_nodes > 1:
            if node_has_expert is None:
                node_has_expert = np.zeros((num_nodes, current_has_expert.shape[1]), dtype=bool)
                np.logical_or.at(node_has_expert, compact_node_ids, current_has_expert)
            same_node_overlap = (node_has_expert.astype(np.int64) @ placed_int.T)[compact_node_ids]
            cross_transfers = slots_per_rank - same_node_overlap
            w_cross = (num_ranks * slots_per_rank + 1) * w_remote
            cost = w_cross * cross_transfers + w_remote * remote_transfers + not_identity
        else:
            cost = w_remote * remote_transfers + not_identity
        _, col_ind = linear_sum_assignment(cost)
        return placement[col_ind]

    @staticmethod
    def _align_target_slots(current_placement: np.ndarray, target_placement: np.ndarray) -> np.ndarray:
        """Keep retained experts in their slots and fill gaps by expert ID."""
        aligned = np.full_like(target_placement, -1)
        for rank_id, target_experts in enumerate(target_placement):
            target_set = set(map(int, target_experts))
            retained_experts = set()
            for slot, expert in enumerate(current_placement[rank_id]):
                if int(expert) in target_set:
                    aligned[rank_id, slot] = expert
                    retained_experts.add(int(expert))
            empty_slots = np.flatnonzero(aligned[rank_id] < 0)
            for slot, expert in zip(empty_slots, sorted(target_set - retained_experts)):
                aligned[rank_id, slot] = expert
        return aligned

    @staticmethod
    def _source_slots(
        current_placement: np.ndarray,
        target_placement: np.ndarray,
        source_rank_ids: np.ndarray,
    ) -> np.ndarray:
        """Return the unique current source slot for every target expert."""
        source_slot_ids = np.empty_like(target_placement)
        for dst_rank, target_experts in enumerate(target_placement):
            for dst_slot, expert in enumerate(target_experts):
                src_rank = source_rank_ids[dst_rank, dst_slot]
                source_slots = np.flatnonzero(current_placement[src_rank] == expert)
                assert source_slots.size == 1
                source_slot_ids[dst_rank, dst_slot] = source_slots[0]
        return source_slot_ids

    @staticmethod
    def _prepare_lpt_moments(
        expert_means: np.ndarray, expert_variances: np.ndarray, expert_covariance: np.ndarray, z_score: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        means = np.asarray(expert_means, dtype=np.float64)
        variances = np.asarray(expert_variances, dtype=np.float64)
        covariance = np.asarray(expert_covariance, dtype=np.float64)
        num_experts = means.size
        if means.ndim != 1 or num_experts == 0:
            raise ValueError("expert_means must be a non-empty vector")
        if variances.shape != means.shape or covariance.shape != (num_experts, num_experts):
            raise ValueError("STAIR LPT variance, covariance, and replica-count shapes must match expert_means")
        if (
            not np.all(np.isfinite(means))
            or not np.all(np.isfinite(variances))
            or not np.all(np.isfinite(covariance))
            or not np.isfinite(z_score)
        ):
            raise ValueError("STAIR LPT moments and z_score must be finite")
        if np.any(means < 0) or np.any(variances < 0) or z_score < 0:
            raise ValueError("expert means, variances, and z_score must be non-negative")
        if not np.allclose(covariance, covariance.T):
            raise ValueError("expert_covariance must be symmetric")
        if not np.allclose(np.diag(covariance), variances):
            raise ValueError("expert_covariance diagonal must match expert_variances")
        covariance = (covariance + covariance.T) * 0.5
        return means, variances, covariance

    @staticmethod
    def _prepare_lpt_replicas(
        replica_counts: np.ndarray, num_experts: int, num_ranks: int, total_slots: int
    ) -> np.ndarray:
        replicas = np.asarray(replica_counts)
        if replicas.shape != (num_experts,):
            raise ValueError("STAIR LPT variance, covariance, and replica-count shapes must match expert_means")
        if not np.issubdtype(replicas.dtype, np.integer):
            raise ValueError("replica_counts must contain integers")
        replicas = replicas.astype(np.int64, copy=False)
        if np.any(replicas < 1) or np.any(replicas > num_ranks) or int(replicas.sum()) != total_slots:
            raise ValueError("replica_counts must fit an equal-capacity rank placement")
        return replicas

    @staticmethod
    def _validate_lpt_controls(
        num_ranks: int,
        node_ids: np.ndarray,
        rank_transfer_limit: int,
        cross_node_transfer_limit: int,
        backtrack_limit: int,
    ) -> None:
        if not isinstance(num_ranks, int) or isinstance(num_ranks, bool) or num_ranks < 1:
            raise ValueError("num_ranks must be a positive integer")
        controls = rank_transfer_limit, cross_node_transfer_limit, backtrack_limit
        invalid_type = any(isinstance(value, bool) or not isinstance(value, int) for value in controls)
        invalid_limits = rank_transfer_limit < -1 or rank_transfer_limit == 0 or cross_node_transfer_limit < -1
        if invalid_type or invalid_limits or backtrack_limit < 0:
            raise ValueError("STAIR transfer limits and backtrack_limit must be valid integers")
        if node_ids.shape != (num_ranks,) or not np.issubdtype(node_ids.dtype, np.integer) or np.any(node_ids < 0):
            raise ValueError("rank_node_ids must contain one non-negative integer per rank")

    @classmethod
    def _resolve_placement_sources(
        cls,
        current_placement: np.ndarray,
        aligned_ids: np.ndarray,
        rank_transfer_limit: int,
        cross_node_transfer_limit: int,
        expert_sources: list[list[int]],
        node_ids: np.ndarray,
    ) -> PlacementPlan:
        sources = cls._migration_sources(
            current_placement, aligned_ids, rank_transfer_limit, cross_node_transfer_limit, expert_sources, node_ids
        )
        assert sources is not None
        return PlacementPlan(aligned_ids, sources, cls._source_slots(current_placement, aligned_ids, sources))

    @classmethod
    def lpt_placement(
        cls,
        expert_means: np.ndarray,
        expert_variances: np.ndarray,
        expert_covariance: np.ndarray,
        replica_counts: np.ndarray,
        num_ranks: int,
        z_score: float,
        *,
        current_rank_expert_ids: np.ndarray,
        rank_node_ids: np.ndarray,
        rank_transfer_limit: int,
        cross_node_transfer_limit: int,
        backtrack_limit: int,
        migration_feasibility_cache: _MigrationFeasibilityCache | None = None,
    ) -> PlacementPlan | None:
        """Place replicas with deterministic covariance-aware greedy LPT.

        Mean, variance, and replica counts are ``[experts]``; covariance is
        ``[experts, experts]``. Experts are processed by descending per-replica
        risk. Each replica chooses the legal rank with the lowest updated risk,
        breaking ties by rank ID (or, when ``rank_transfer_limit == -1``, by
        preferring ranks and nodes that already hold that expert before rank ID,
        followed by maximum-overlap bipartite rank matching against the current
        placement). Each partial placement must have a source
        assignment within the per-rank and cross-node limits. ``None`` means bounded
        backtracking found no legal placement. The first source-feasible choice
        is free; each accepted alternative choice consumes one backtrack.
        ``rank_node_ids`` contains one non-negative node ID per rank; equal IDs
        mean that two ranks share a node. Final source assignment first minimizes
        cross-node transfers, then source rank IDs in target-slot order.
        Retained experts keep their current slots; incoming experts fill the
        remaining slots by expert ID. Returned source coordinates align with
        these final target slots.
        """
        means, variances, covariance = cls._prepare_lpt_moments(
            expert_means, expert_variances, expert_covariance, z_score
        )
        num_experts = means.size
        node_ids = np.asarray(rank_node_ids)
        cls._validate_lpt_controls(num_ranks, node_ids, rank_transfer_limit, cross_node_transfer_limit, backtrack_limit)
        current_placement = np.asarray(current_rank_expert_ids)
        if current_placement.ndim != 2 or current_placement.shape[0] != num_ranks or current_placement.shape[1] < 1:
            raise ValueError("current_rank_expert_ids must match the target rank capacity")
        cls.placement_replica_counts(current_placement, num_experts)
        current_placement = current_placement.astype(np.int64, copy=False)
        slots_per_rank = current_placement.shape[1]
        replicas = cls._prepare_lpt_replicas(replica_counts, num_experts, num_ranks, current_placement.size)
        expert_sources = [np.where(current_placement == expert)[0].tolist() for expert in range(num_experts)]
        constraints = None
        if rank_transfer_limit != -1 or cross_node_transfer_limit != -1:
            constraints = _MigrationConstraints(
                current_placement, node_ids, expert_sources, migration_feasibility_cache
            )
        current_has_expert: npt.NDArray[np.bool_] | None = None
        compact_node_ids: npt.NDArray[np.intp] | None = None
        num_nodes = 1
        node_has_expert: npt.NDArray[np.bool_] | None = None
        if rank_transfer_limit == -1:
            if constraints is not None:
                current_has_expert = constraints.current_has_expert
                compact_node_ids = constraints.compact_node_ids
                num_nodes = constraints.num_nodes
            else:
                current_has_expert = np.zeros((num_ranks, num_experts), dtype=bool)
                current_has_expert[np.arange(num_ranks)[:, None], current_placement] = True
                _, compact_node_ids = np.unique(node_ids, return_inverse=True)
                num_nodes = int(compact_node_ids.max()) + 1
            if num_nodes > 1:
                node_has_expert = np.zeros((num_nodes, num_experts), dtype=bool)
                np.logical_or.at(node_has_expert, compact_node_ids, current_has_expert)

        placed_has_expert: npt.NDArray[np.bool_] = np.zeros((num_ranks, num_experts), dtype=bool)
        placement: npt.NDArray[np.int64] = np.full((num_ranks, slots_per_rank), -1, dtype=np.int64)
        rank_sizes: npt.NDArray[np.int64] = np.zeros(num_ranks, dtype=np.int64)
        rank_means: npt.NDArray[np.float64] = np.zeros(num_ranks, dtype=np.float64)
        rank_variances: npt.NDArray[np.float64] = np.zeros(num_ranks, dtype=np.float64)
        rank_variance_scales: npt.NDArray[np.float64] = np.zeros(num_ranks, dtype=np.float64)
        scaled_variances = variances / replicas**2
        scaled_covariance = 2 * covariance / (replicas[:, None] * replicas[None, :])
        slot_ids = np.arange(slots_per_rank)
        per_replica_risks = cls.expert_risk(means, variances, z_score) / replicas
        experts_by_descending_replica_risk = sorted(
            range(num_experts), key=lambda expert: (-per_replica_risks[expert], expert)
        )

        replica_order = [expert for expert in experts_by_descending_replica_risk for _ in range(replicas[expert])]
        decisions: list[_PlacementDecision] = []
        replica_index = 0
        backtracks_used = 0

        def undo_placement(rank_id: int, slot: int, previous_state: tuple[float, float, float]) -> None:
            expert = placement[rank_id, slot]
            if constraints is not None:
                constraints.undo(rank_id, expert)
            placed_has_expert[rank_id, expert] = False
            placement[rank_id, slot] = -1
            rank_sizes[rank_id] -= 1
            rank_means[rank_id] = previous_state[0]
            rank_variances[rank_id] = previous_state[1]
            rank_variance_scales[rank_id] = previous_state[2]

        while replica_index < len(replica_order):
            expert = replica_order[replica_index]
            if len(decisions) == replica_index:
                valid_ranks = (rank_sizes < slots_per_rank) & ~placed_has_expert[:, expert]
                if constraints is not None and rank_transfer_limit != -1:
                    valid_ranks &= constraints.current_has_expert[:, expert] | (
                        constraints.incoming_counts < rank_transfer_limit
                    )
                rank_ids = np.flatnonzero(valid_ranks)
                existing_mask = slot_ids[None, :] < rank_sizes[rank_ids, None]
                existing_experts = np.where(existing_mask, placement[rank_ids], 0)
                covariance_increments = scaled_covariance[expert, existing_experts] * existing_mask
                variance_increments = scaled_variances[expert] + covariance_increments.sum(axis=1)
                updated_variances = rank_variances[rank_ids] + variance_increments
                updated_scales = (
                    rank_variance_scales[rank_ids]
                    + abs(scaled_variances[expert])
                    + np.abs(covariance_increments).sum(axis=1)
                )
                roundoff_tolerances = _variance_roundoff_tolerance(rank_sizes[rank_ids] + 1, updated_scales)
                if np.any(updated_variances < -roundoff_tolerances):
                    raise ValueError("expert covariance produces a negative rank variance")
                updated_variances = np.maximum(updated_variances, 0.0)
                updated_means = rank_means[rank_ids] + means[expert] / replicas[expert]
                updated_risks = updated_means + z_score * np.sqrt(updated_variances)
                if current_has_expert is not None and updated_risks.size:
                    min_risk = float(updated_risks.min())
                    risk_tie_limit = min_risk + _RISK_TIE_TOLERANCE * max(1.0, abs(min_risk))
                    rank_choices = sorted(
                        (
                            (
                                float(risk),
                                int(rank_id),
                                float(updated_mean),
                                float(updated_variance),
                                float(updated_scale),
                            )
                            for risk, rank_id, updated_mean, updated_variance, updated_scale in zip(
                                updated_risks, rank_ids, updated_means, updated_variances, updated_scales
                            )
                        ),
                        key=lambda choice: (
                            0 if choice[0] <= risk_tie_limit else 1,
                            0.0 if choice[0] <= risk_tie_limit else choice[0],
                            not current_has_expert[choice[1], expert],
                            False
                            if node_has_expert is None or compact_node_ids is None
                            else not node_has_expert[compact_node_ids[choice[1]], expert],
                            choice[0],
                            choice[1],
                        ),
                    )
                else:
                    rank_choices = sorted(
                        (
                            float(risk),
                            int(rank_id),
                            float(updated_mean),
                            float(updated_variance),
                            float(updated_scale),
                        )
                        for risk, rank_id, updated_mean, updated_variance, updated_scale in zip(
                            updated_risks, rank_ids, updated_means, updated_variances, updated_scales
                        )
                    )
                decisions.append(_PlacementDecision(rank_choices))

            decision = decisions[replica_index]
            advanced = False
            while decision.next_choice < len(decision.choices):
                _, rank_id, updated_mean, updated_variance, updated_scale = decision.choices[decision.next_choice]
                decision.next_choice += 1
                slot = rank_sizes[rank_id]
                previous_state = rank_means[rank_id], rank_variances[rank_id], rank_variance_scales[rank_id]
                placement[rank_id, slot] = expert
                placed_has_expert[rank_id, expert] = True
                rank_sizes[rank_id] += 1
                rank_means[rank_id] = updated_mean
                rank_variances[rank_id] = updated_variance
                rank_variance_scales[rank_id] = updated_scale
                sources_are_feasible = True
                if constraints is not None and constraints.record_incoming(rank_id, expert):
                    sources_are_feasible = cls._has_feasible_migration_sources(
                        constraints, rank_transfer_limit, cross_node_transfer_limit
                    )
                budget_exhausted = (
                    sources_are_feasible and decision.tried_feasible_choice and backtracks_used == backtrack_limit
                )
                if not sources_are_feasible or budget_exhausted:
                    undo_placement(rank_id, slot, previous_state)
                    if budget_exhausted:
                        return None
                    continue
                if decision.tried_feasible_choice:
                    backtracks_used += 1
                else:
                    decision.tried_feasible_choice = True
                decision.undo_state = rank_id, slot, previous_state
                replica_index += 1
                advanced = True
                break
            if advanced:
                continue
            decisions.pop()
            if replica_index == 0:
                return None
            replica_index -= 1
            undo_state = decisions[replica_index].undo_state
            assert undo_state is not None
            rank_id, slot, previous_state = undo_state
            undo_placement(rank_id, slot, previous_state)

        if current_has_expert is not None and compact_node_ids is not None:
            placement = cls._match_placement_ranks(
                current_has_expert,
                placement,
                placed_has_expert,
                compact_node_ids,
                num_nodes,
                cross_node_transfer_limit,
                node_has_expert=node_has_expert,
            )
        aligned_ids = cls._align_target_slots(current_placement, placement)
        return cls._resolve_placement_sources(
            current_placement, aligned_ids, rank_transfer_limit, cross_node_transfer_limit, expert_sources, node_ids
        )

    @classmethod
    def _batched_lpt_placements_unlimited(
        cls,
        expert_means: np.ndarray,
        expert_variances: np.ndarray,
        expert_covariance: np.ndarray,
        replica_candidates: Sequence[np.ndarray],
        num_ranks: int,
        z_score: float,
        *,
        slots_per_rank: int,
        current_rank_expert_ids: np.ndarray | None = None,
        rank_node_ids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Batch greedy LPT placement across replica candidates with unlimited budgets.

        Preserves exact full-width slot reductions and rank tie-breaking of
        :meth:`lpt_placement`. Returns ``(placements, dead_end_mask)`` where
        any candidate with ``dead_end_mask[k]`` must be replayed through scalar
        :meth:`lpt_placement` with backtracking. Return ``None`` on invalid
        variance or non-finite risk to replay all candidates in scalar order.

        K candidates, E experts, R ranks and S slots per rank. Replica counts
        are [K, E], placement is [K, R, S], rank statistics are [K, R] and
        the expert membership mask is [K, R, E].
        """
        means, variances, covariance = cls._prepare_lpt_moments(
            expert_means, expert_variances, expert_covariance, z_score
        )
        num_experts = means.size
        num_candidates = len(replica_candidates)
        total_slots = num_ranks * slots_per_rank
        replicas = np.stack(
            [cls._prepare_lpt_replicas(counts, num_experts, num_ranks, total_slots) for counts in replica_candidates]
        )

        two_covariance = 2.0 * covariance
        scaled_variances = variances[None, :] / (replicas**2)
        base_risks = cls.expert_risk(means, variances, z_score)
        per_replica_risks = base_risks[None, :] / replicas
        expert_orders = np.argsort(-per_replica_risks, axis=1, kind="stable")
        current_has_expert: npt.NDArray[np.bool_] | None = None
        compact_node_ids: npt.NDArray[np.intp] | None = None
        num_nodes = 1
        node_has_expert: npt.NDArray[np.bool_] | None = None
        rank_node_has_expert: npt.NDArray[np.bool_] | None = None
        if current_rank_expert_ids is not None:
            current_placement = np.asarray(current_rank_expert_ids, dtype=np.int64)
            current_has_expert = np.zeros((num_ranks, num_experts), dtype=bool)
            current_has_expert[np.arange(num_ranks)[:, None], current_placement] = True
            if rank_node_ids is not None:
                _, compact_node_ids = np.unique(np.asarray(rank_node_ids), return_inverse=True)
                num_nodes = int(compact_node_ids.max()) + 1
                if num_nodes > 1:
                    node_has_expert = np.zeros((num_nodes, num_experts), dtype=bool)
                    np.logical_or.at(node_has_expert, compact_node_ids, current_has_expert)
                    rank_node_has_expert = node_has_expert[compact_node_ids]
            else:
                compact_node_ids = np.zeros(num_ranks, dtype=np.intp)
        ordered_replicas = np.take_along_axis(replicas, expert_orders, axis=1)
        replica_order: np.ndarray = np.repeat(expert_orders.ravel(), ordered_replicas.ravel()).reshape(
            num_candidates, total_slots
        )

        # Zero-initialized so unplaced slots read index 0 before masking, matching scalar np.where(..., 0).
        placement: npt.NDArray[np.int64] = np.zeros((num_candidates, num_ranks, slots_per_rank), dtype=np.int64)
        rank_sizes: npt.NDArray[np.int64] = np.zeros((num_candidates, num_ranks), dtype=np.int64)
        rank_means: npt.NDArray[np.float64] = np.zeros((num_candidates, num_ranks), dtype=np.float64)
        rank_variances: npt.NDArray[np.float64] = np.zeros((num_candidates, num_ranks), dtype=np.float64)
        rank_variance_scales: npt.NDArray[np.float64] = np.zeros((num_candidates, num_ranks), dtype=np.float64)
        placed_has_expert: npt.NDArray[np.bool_] = np.zeros((num_candidates, num_ranks, num_experts), dtype=bool)
        dead_end: npt.NDArray[np.bool_] = np.zeros(num_candidates, dtype=bool)

        candidate_ids = np.arange(num_candidates)
        candidate_ids_2d = candidate_ids[:, None]
        rank_ids_2d = np.arange(num_ranks)[None, :]
        slot_ids = np.arange(slots_per_rank)[None, None, :]

        for step in range(total_slots):
            experts = replica_order[:, step]
            valid = (rank_sizes < slots_per_rank) & ~placed_has_expert[candidate_ids_2d, rank_ids_2d, experts[:, None]]
            has_valid = valid.any(axis=1)
            if not has_valid.all():
                dead_end |= ~has_valid
                if dead_end.all():
                    break

            expert_variances_scaled = scaled_variances[candidate_ids, experts][:, None]
            # Keep full slot width S for bit-exact NumPy pairwise reduction order.
            existing_mask = slot_ids < rank_sizes[:, :, None]
            expert_replicas = replicas[candidate_ids, experts][:, None]
            scaled_covariance_rows = two_covariance[experts] / (expert_replicas * replicas)
            covariance_increments = np.take_along_axis(
                scaled_covariance_rows,
                placement.reshape(num_candidates, total_slots),
                axis=1,
            ).reshape(num_candidates, num_ranks, slots_per_rank)
            covariance_increments *= existing_mask
            variance_increments = expert_variances_scaled + covariance_increments.sum(axis=2)
            updated_variances = rank_variances + variance_increments
            updated_scales = (
                rank_variance_scales + np.abs(expert_variances_scaled) + np.abs(covariance_increments).sum(axis=2)
            )
            roundoff_tolerances = _variance_roundoff_tolerance(rank_sizes + 1, updated_scales)
            if np.any(valid & ~dead_end[:, None] & (updated_variances < -roundoff_tolerances)):
                return None

            np.maximum(updated_variances, 0.0, out=updated_variances)
            updated_means = rank_means + (means[experts] / replicas[candidate_ids, experts])[:, None]
            updated_risks = np.where(valid, updated_means + z_score * np.sqrt(updated_variances), np.inf)
            if np.any(valid & ~dead_end[:, None] & ~np.isfinite(updated_risks)):
                return None
            if current_has_expert is not None:
                min_risks = np.where(dead_end[:, None], 0.0, updated_risks.min(axis=1, keepdims=True))
                risk_tie_limits = min_risks + _RISK_TIE_TOLERANCE * np.maximum(1.0, np.abs(min_risks))
                in_tie = valid & (updated_risks <= risk_tie_limits)
                owns_expert = current_has_expert[:, experts].T
                has_local = (in_tie & owns_expert).any(axis=1, keepdims=True)
                if rank_node_has_expert is not None:
                    node_owns_expert = rank_node_has_expert[:, experts].T
                    has_same_node = (in_tie & node_owns_expert).any(axis=1, keepdims=True)
                    eligible = np.where(
                        has_local,
                        in_tie & owns_expert,
                        np.where(has_same_node, in_tie & node_owns_expert, in_tie),
                    )
                else:
                    eligible = np.where(has_local, in_tie & owns_expert, in_tie)
                chosen_ranks = np.argmin(np.where(eligible, updated_risks, np.inf), axis=1)
            else:
                chosen_ranks = np.argmin(updated_risks, axis=1)

            if dead_end.any():
                active = ~dead_end
                active_candidates = candidate_ids[active]
                active_ranks = chosen_ranks[active]
                active_experts = experts[active]
            else:
                active_candidates = candidate_ids
                active_ranks = chosen_ranks
                active_experts = experts
            active_pairs = active_candidates, active_ranks
            active_slots = rank_sizes[active_pairs]
            placement[active_candidates, active_ranks, active_slots] = active_experts
            placed_has_expert[active_candidates, active_ranks, active_experts] = True
            rank_sizes[active_pairs] = active_slots + 1
            rank_means[active_pairs] = updated_means[active_pairs]
            rank_variances[active_pairs] = updated_variances[active_pairs]
            rank_variance_scales[active_pairs] = updated_scales[active_pairs]

        if current_has_expert is not None and compact_node_ids is not None and num_ranks > 1:
            for candidate_idx in range(num_candidates):
                if not dead_end[candidate_idx]:
                    placement[candidate_idx] = cls._match_placement_ranks(
                        current_has_expert,
                        placement[candidate_idx],
                        placed_has_expert[candidate_idx],
                        compact_node_ids,
                        num_nodes,
                        -1,
                        node_has_expert=node_has_expert,
                    )

        return placement, dead_end

    @staticmethod
    def _risk_traces(values: np.ndarray, counts: np.ndarray, z_score: float) -> np.ndarray:
        """Encode each expert as its mean followed by scaled, centered bin loads.

        Traces add linearly. Taking the norm after summing a rank's deviations
        includes the covariance terms without constructing an expert covariance
        matrix. Use the same frequency weights and sample variance as LPT.
        """
        total = int(counts.sum())
        means = np.sum(values * counts[:, None], axis=0, dtype=np.float64) / total
        scale = z_score * np.sqrt(counts / max(total - 1, 1))
        return np.column_stack((means, (values.T - means[:, None]) * scale))

    @staticmethod
    def _rank_risk(traces: np.ndarray) -> np.ndarray:
        """Return the mean plus the norm of each trace's scaled deviations."""
        deviations = traces[..., 1:]
        squared = np.einsum("...i,...i->...", deviations, deviations)
        return traces[..., 0] + np.sqrt(squared)

    @staticmethod
    def _combined_risk(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Pair each row of left (optionally batched) with the same set of right rows."""
        left_dev, right_dev = left[..., 1:], right[:, 1:]
        left_sq = np.einsum("...i,...i->...", left_dev, left_dev)
        right_sq = np.einsum("ij,ij->i", right_dev, right_dev)
        squares = left_sq[..., None] + right_sq
        variance = squares + 2 * (left_dev @ right_dev.T)

        # Opposite deviations can cancel in the dot product expansion.
        # Recompute only pairs within the roundoff margin of zero.
        margin = 8 * left_dev.shape[-1] * np.finfo(float).eps * squares
        indices = np.nonzero((squares > 0) & (variance <= margin))
        if indices[-1].size:
            residual = left_dev[indices[:-1]] + right_dev[indices[-1]]
            variance[indices] = np.einsum("ij,ij->i", residual, residual)
        return left[..., 0, None] + right[:, 0] + np.sqrt(variance)

    @classmethod
    def _replica_move(
        cls,
        source: _PairSide,
        destination: _PairSide,
        retire_slots: np.ndarray,
        owners: np.ndarray,
        copies: np.ndarray,
        loads: np.ndarray,
        risks: np.ndarray,
    ) -> _Exchange:
        """Score direct copies and return transfers for a batch of retirement choices."""
        src, dst = source.rank, destination.rank
        retired_ids = source.experts[retire_slots]
        retired = source.traces[retire_slots]
        # Each batch row retires just one copy and redistributes its load independently.
        extra = retired / (copies[retired_ids, None] - 1)
        retired_holders = owners[:, retired_ids].T
        adjusted = loads + retired_holders[..., None] * extra[:, None, :]
        adjusted[:, src] = loads[src] - retired
        src_load = adjusted[:, src, None, :]
        dst_load = adjusted[:, dst, None, :]

        # Score other holders once for both kinds of transfer. The first half of
        # the columns splits a destination expert, the second splits a source expert.
        width = len(destination.experts)
        ids = np.concatenate((destination.experts, source.experts))
        traces = np.concatenate((destination.traces, source.traces))
        drop = traces / (copies[ids, None] + 1)
        before = np.full((len(retire_slots), len(ids)), max(risks[src], risks[dst]))
        after = np.zeros_like(before)
        holders = owners[:, ids]
        absorbing = retired_holders & (retired[:, 0, None] > 0)
        affected = absorbing[:, :, None] | (holders & (traces[:, 0] > 0))
        affected[:, [src, dst]] = False
        batch, ranks, slots = np.nonzero(affected)
        if ranks.size:
            reduction = holders[ranks, slots, None] * drop[slots]
            other = adjusted[batch, ranks] - reduction
            np.maximum.at(before, (batch, slots), risks[ranks])
            np.maximum.at(after, (batch, slots), cls._rank_risk(other))

        # Copy the peer's expert directly into the vacant slot.
        src_risk = cls._rank_risk(src_load + destination.traces - drop[:width])
        dst_risk = cls._rank_risk(dst_load - drop[:width])
        direct = before[:, :width] - np.maximum(after[:, :width], np.maximum(src_risk, dst_risk))

        # Or move that expert and send a different copy back to the peer.
        src_risk = cls._combined_risk(src_load - drop[width:], destination.traces)
        dst_risk = cls._combined_risk(dst_load + source.traces - drop[width:], -destination.traces)
        pair_risk = np.maximum(src_risk, dst_risk)
        scores = before[:, width:, None] - np.maximum(after[:, width:, None], pair_risk)
        scores[:, ~source.transferable] = -np.inf
        scores[np.arange(len(retire_slots)), retire_slots] = -np.inf

        # On ties, prefer the earlier retirement, then a direct copy (send_slot = -1).
        gains = np.concatenate((direct[:, None, :], scores), axis=1)
        gains[:, :, ~destination.transferable] = -np.inf
        batch, send, receive = np.unravel_index(gains.argmax(), gains.shape)
        gain = float(gains[batch, send, receive])
        return _Exchange(gain, src, dst, int(send) - 1, int(receive), int(retire_slots[batch]))

    @classmethod
    def _swap_gains(cls, x: np.ndarray, y: np.ndarray, left: np.ndarray, right: np.ndarray, peak: float) -> np.ndarray:
        """Return the drop in peak risk for each swap of x[i] and y[j].

        Transpose the second matrix so both risks use row i for x and column j for y.
        """
        left_risk = cls._combined_risk(left - x, y)
        right_risk = cls._combined_risk(right - y, x).T
        return peak - np.maximum(left_risk, right_risk)

    @staticmethod
    def _pair_distances(loads: np.ndarray) -> np.ndarray:
        """Return pairwise distances in mean load and fluctuations."""
        means, deviations = loads[:, 0], loads[:, 1:]
        squares = np.einsum("ij,ij->i", deviations, deviations)
        variance = squares[:, None] + squares - 2 * (deviations @ deviations.T)
        mean_gap = np.abs(means[:, None] - means)
        return mean_gap + np.sqrt(np.maximum(variance, 0.0))

    @classmethod
    def _best_exchange(
        cls,
        left: _PairSide,
        right: _PairSide,
        target: np.ndarray,
        owners: np.ndarray | None,
        copies: np.ndarray,
        loads: np.ndarray,
        risks: np.ndarray,
        peak: float,
    ) -> _Exchange:
        """Score both directions, preferring swaps on equal gain."""
        gains = cls._swap_gains(left.traces, right.traces, loads[left.rank], loads[right.rank], peak)
        gains[~left.transferable, :] = gains[:, ~right.transferable] = -np.inf
        send, receive = divmod(int(gains.argmax()), gains.shape[1])
        best = _Exchange(gains[send, receive], left.rank, right.rank, send, receive, send)
        if owners is None:
            return best
        for src, dst in ((left, right), (right, left)):
            if not dst.transferable.any():
                continue
            slots = np.flatnonzero((target[src.rank] == src.experts) & (copies[src.experts] > 1))
            # Other holders absorb the retired load. Use copy risk only to break ties.
            if slots.size > 1:
                copy_risks = cls._rank_risk(src.traces[slots])
                slots = slots[np.argsort(copy_risks, kind="stable")]
            # Bound temporary storage for the [retirements, sends, receives] scores.
            batch_size = 8
            for start in range(0, len(slots), batch_size):
                batch = slots[start : start + batch_size]
                option = cls._replica_move(src, dst, batch, owners, copies, loads, risks)
                if option.gain > best.gain:
                    best = option
        return best

    @classmethod
    def _exchange_pairs(
        cls,
        current: np.ndarray,
        plan: PlacementPlan,
        traces: np.ndarray,
        copies: np.ndarray,
        blocked: np.ndarray,
        redirect: bool,
        budget: _CrossNodeBudget | None,
    ) -> tuple[bool, bool]:
        """Apply disjoint exchanges in place, reserving ranks only after a gain.

        Update the plan, blocked experts, replica counts and shared transfer budget.
        Return whether any exchange succeeded and whether replica counts changed.
        """
        target = plan.rank_expert_ids
        unit = traces / copies[:, None]
        loads = unit[target].sum(axis=1)
        if redirect and np.all(loads == loads[0]):
            return False, False
        risks = cls._rank_risk(loads)
        distances = cls._pair_distances(loads)
        np.fill_diagonal(distances, -np.inf)
        if budget is not None and budget.limit == 0:
            distances[~budget.local] = -np.inf
            budget = None  # Only local pairs remain.

        def pair_side(rank: int, peer: int) -> _PairSide:
            """Exclude forwarded copies and experts already held by the peer."""
            experts = current[rank]
            valid = (experts == target[rank]) & ~blocked[peer, experts]
            if budget is not None:
                valid &= budget.allowed[rank, peer]
            return _PairSide(rank, experts, unit[experts], valid)

        owners = None
        if redirect:
            owners = np.zeros_like(blocked)
            owners[np.arange(len(target))[:, None], target] = True
        moved = redirected = False
        while True:
            if budget is not None:
                distances[~budget.eligible_pairs(redirect)] = -np.inf
            left, right = divmod(int(distances.argmax()), len(loads))
            # Even an equal-load pair can reduce the peak on a third holder.
            distance = distances[left, right]
            if distance == -np.inf or (not redirect and distance <= 1e-14):
                break
            peak = float(max(risks[left], risks[right]))
            move = cls._best_exchange(
                pair_side(left, right), pair_side(right, left), target, owners, copies, loads, risks, peak
            )
            if move.gain <= 1e-14 * max(1.0, peak):
                # Reject only this pair. Both ranks can try other partners.
                distances[left, right] = distances[right, left] = -np.inf
                continue
            distances[[left, right], :] = distances[:, [left, right]] = -np.inf
            removed, incoming = move.apply(current, plan, blocked, budget, owners)
            moved = True
            if owners is None:
                # A swap leaves every unpaired rank's load unchanged.
                continue
            src, dst = move.src, move.dst
            if move.send_slot != move.retire_slot:
                added = incoming if move.send_slot < 0 else current[src, move.send_slot]
                copies[removed] -= 1
                copies[added] += 1
                unit[removed] = traces[removed] / copies[removed]
                unit[added] = traces[added] / copies[added]
                loads = unit[target].sum(axis=1)
                risks = cls._rank_risk(loads)
                # Other holders may still be waiting for a partner.
                # Refresh their priorities without reviving masked pairs.
                updated = cls._pair_distances(loads)
                distances = np.where(np.isfinite(distances), updated, -np.inf)
                redirected = True
            else:
                loads[src] += unit[incoming] - unit[removed]
                loads[dst] += unit[removed] - unit[incoming]
                risks[[src, dst]] = cls._rank_risk(loads[[src, dst]])
        return moved, redirected

    @classmethod
    def _bounded_candidates(
        cls,
        values: np.ndarray,
        counts: np.ndarray,
        current: np.ndarray,
        node_ids: np.ndarray,
        config: StairConfig,
    ) -> Iterator[PlacementPlan]:
        """Yield a snapshot after each successful pass.

        With extra copies, also try a single swap-only pass from the original placement.
        """
        ranks, width = current.shape
        copies = cls.placement_replica_counts(current, values.shape[1])
        traces = cls._risk_traces(values, counts, config.z_score)
        has_extras = current.size > len(copies)
        limit = min(config.rank_transfer_limit, width)
        cross_limit = config.cross_node_transfer_limit
        if cross_limit >= 0:
            _, node_ids, sizes = np.unique(node_ids, return_inverse=True, return_counts=True)
            # Each pair uses one rank on either side of a node boundary per pass.
            max_pairs = np.minimum(sizes, ranks - sizes).max()
            if cross_limit >= limit * max_pairs:
                cross_limit = -1
        modes = (False, True) if has_extras else (False,)
        for redirect in modes:
            budget = _CrossNodeBudget(node_ids, cross_limit) if cross_limit >= 0 else None
            replicas = copies.copy()
            plan = PlacementPlan(current.copy(), *np.indices(current.shape))
            blocked = np.zeros((ranks, len(copies)), dtype=bool)
            blocked[plan.source_rank_ids, current] = True
            passes = 1 if has_extras and not redirect else limit
            for depth in range(passes):
                moved, redirected = cls._exchange_pairs(current, plan, traces, replicas, blocked, redirect, budget)
                if not moved:
                    break
                yield PlacementPlan(
                    plan.rank_expert_ids.copy(), plan.source_rank_ids.copy(), plan.source_slot_ids.copy()
                )
                # After the first few passes, refine placement without further copy churn.
                redirect = redirected and depth < 2

    @classmethod
    def _placement_candidates(
        cls,
        load_samples: np.ndarray,
        sample_counts: np.ndarray,
        current_placement: np.ndarray,
        node_ids: np.ndarray,
        config: StairConfig,
        *,
        stop_lpt: Callable[[], bool],
    ) -> Iterator[tuple[np.ndarray, PlacementPlan | None]]:
        """Yield aligned targets and their sources. Batched LPT defers source selection."""
        num_ranks, slots_per_rank = current_placement.shape
        if config.rank_transfer_limit > 0:
            values = np.asarray(load_samples, dtype=np.float64)
            for plan in cls._bounded_candidates(values, np.asarray(sample_counts), current_placement, node_ids, config):
                yield plan.rank_expert_ids, plan
            if config.rank_transfer_limit < slots_per_rank:
                return

        means, variances, covariance = cls.weighted_moments(load_samples, sample_counts)
        z_score = config.z_score
        risks = cls.expert_risk(means, variances, z_score)

        max_replica_changes = current_placement.size - len(risks)
        if config.rank_transfer_limit != -1:
            max_replica_changes = min(max_replica_changes, num_ranks * config.rank_transfer_limit)
        replica_candidates = cls.incremental_replica_candidates(
            risks,
            current_placement,
            num_ranks,
            max_replica_changes,
            num_stages=config.replica_search_num_stages,
            budget_radius=config.replica_search_radius,
            beam_size=config.replica_search_beam_size,
        )

        unlimited_transfers = config.rank_transfer_limit == -1 and config.cross_node_transfer_limit == -1
        migration_feasibility_cache: _MigrationFeasibilityCache | None = None if unlimited_transfers else {(): True}
        batched_result = None
        if unlimited_transfers and len(replica_candidates) > 1:
            batched_result = cls._batched_lpt_placements_unlimited(
                means,
                variances,
                covariance,
                replica_candidates,
                num_ranks,
                z_score,
                slots_per_rank=slots_per_rank,
                current_rank_expert_ids=current_placement,
                rank_node_ids=node_ids,
            )
            if batched_result is not None:
                batched_placements, dead_end = batched_result

        for idx, replicas in enumerate(replica_candidates):
            # Always try the first global candidate, even if an exchange already met the target.
            if idx and stop_lpt():
                break
            if batched_result is not None and not dead_end[idx]:
                placement = None
                aligned_ids = cls._align_target_slots(current_placement, batched_placements[idx])
            else:
                placement = cls.lpt_placement(
                    means,
                    variances,
                    covariance,
                    replicas,
                    num_ranks,
                    z_score,
                    current_rank_expert_ids=current_placement,
                    rank_node_ids=node_ids,
                    rank_transfer_limit=config.rank_transfer_limit,
                    cross_node_transfer_limit=config.cross_node_transfer_limit,
                    backtrack_limit=config.placement_search_backtrack_limit,
                    migration_feasibility_cache=migration_feasibility_cache,
                )
                if placement is None:
                    continue
                aligned_ids = placement.rank_expert_ids
            yield aligned_ids, placement

    @classmethod
    def plan_layer(
        cls,
        load_samples: np.ndarray,
        sample_counts: np.ndarray,
        current_rank_expert_ids: np.ndarray,
        rank_node_ids: np.ndarray,
        config: StairConfig,
        current_imbalance: PlacementImbalance | None = None,
    ) -> LayerPlan | None:
        """Return the best mean- and p95-non-regressing placement for one layer.

        Candidates may not regress mean or p95 imbalance. The lowest predicted
        mean ratio wins; ratios within the internal absolute tolerance are tied.
        Ties minimize cross-node migrations, same-node remote migrations,
        target expert IDs, source rank IDs, then source slot IDs. Return ``None``
        when no candidate is accepted or the winner keeps the current placement.
        A positive rank limit requires a strict mean improvement.
        If a positive budget covers all slots, try at least one global placement
        after incremental exchanges. Stop once an accepted plan exceeds the
        absolute balance threshold. Unlimited ranks keep the full LPT search.
        Batched LPT requires both limits to be unlimited.
        """
        current_placement = np.asarray(current_rank_expert_ids)
        if current_imbalance is None:
            current_imbalance = cls.placement_imbalance(load_samples, sample_counts, current_placement)
        node_ids = np.asarray(rank_node_ids)
        current_placement = current_placement.astype(np.int64, copy=False)
        num_ranks = current_placement.shape[0]
        cls._validate_lpt_controls(
            num_ranks,
            node_ids,
            config.rank_transfer_limit,
            config.cross_node_transfer_limit,
            config.placement_search_backtrack_limit,
        )
        bounded = config.rank_transfer_limit > 0
        target_met = False
        accepted: list[tuple[PlacementImbalance, np.ndarray, PlacementPlan | None]] = []
        candidates = cls._placement_candidates(
            load_samples, sample_counts, current_placement, node_ids, config, stop_lpt=lambda: target_met
        )
        for aligned_ids, placement in candidates:
            predicted_imbalance = cls.placement_imbalance(load_samples, sample_counts, aligned_ids)
            if bounded:
                # Require an actual gain. Ignore roundoff on mathematically tied p95 values.
                if predicted_imbalance.mean_ratio >= current_imbalance.mean_ratio - _MEAN_RATIO_TIE_TOLERANCE:
                    continue
                if predicted_imbalance.p95_ratio > current_imbalance.p95_ratio + 1e-12:
                    continue
            elif (
                predicted_imbalance.mean_ratio > current_imbalance.mean_ratio
                or predicted_imbalance.p95_ratio > current_imbalance.p95_ratio
            ):
                continue
            accepted.append((predicted_imbalance, aligned_ids, placement))
            if bounded and 1.0 / predicted_imbalance.mean_ratio > config.absolute_balance_threshold:
                target_met = True

        if not accepted:
            return None

        # Batched candidates only need sources when they can still win the mean-ratio tie.
        minimum_mean_ratio = min(imbalance.mean_ratio for imbalance, _, _ in accepted)
        tie_limit = minimum_mean_ratio + _MEAN_RATIO_TIE_TOLERANCE
        tied = (candidate for candidate in accepted if candidate[0].mean_ratio <= tie_limit)
        expert_sources = None
        tied_plans = []
        for imbalance, aligned_ids, placement in tied:
            if placement is None:
                if expert_sources is None:
                    num_experts = np.asarray(load_samples).shape[1]
                    expert_sources = [
                        np.where(current_placement == expert)[0].tolist() for expert in range(num_experts)
                    ]
                placement = cls._resolve_placement_sources(
                    current_placement,
                    aligned_ids,
                    config.rank_transfer_limit,
                    config.cross_node_transfer_limit,
                    expert_sources,
                    node_ids,
                )
            tied_plans.append(LayerPlan(placement, imbalance))

        dst_rank_ids = np.arange(num_ranks)[:, None]

        def migration_key(plan: LayerPlan) -> tuple:
            placement = plan.placement
            remote = placement.source_rank_ids != dst_rank_ids
            cross_node = remote & (node_ids[placement.source_rank_ids] != node_ids[:, None])
            cross_node_migrations = int(cross_node.sum())
            same_node_remote_migrations = int(remote.sum() - cross_node_migrations)
            # The remaining fields make equal-cost plans deterministic.
            return (
                cross_node_migrations,
                same_node_remote_migrations,
                tuple(placement.rank_expert_ids.ravel()),
                tuple(placement.source_rank_ids.ravel()),
                tuple(placement.source_slot_ids.ravel()),
            )

        selected_plan = tied_plans[0] if len(tied_plans) == 1 else min(tied_plans, key=migration_key)
        if np.array_equal(selected_plan.placement.rank_expert_ids, current_placement):
            return None
        return selected_plan

    @classmethod
    def plan_rebalance(
        cls,
        logical_load_values: np.ndarray,
        current_rank_expert_ids: np.ndarray,
        last_committed_mean_ratios: np.ndarray,
        rank_node_ids: np.ndarray,
        config: StairConfig,
        sample_counts: np.ndarray | None = None,
    ) -> StairPlan:
        """Plan every eligible layer from raw samples or pre-binned sums.

        ``logical_load_values`` contains raw ``[steps, layers, experts]``
        samples when ``sample_counts`` is absent, otherwise ``[bins, layers,
        experts]`` pre-binned sums. Current placement is ``[layers, ranks,
        slots]``.
        """
        if sample_counts is None:
            load_bins, bin_sample_counts = cls.compress_load_window(logical_load_values, config.load_window_bins)
        else:
            load_sums = np.asarray(logical_load_values, dtype=np.float64)
            bin_sample_counts = np.asarray(sample_counts)
            if (
                load_sums.ndim != 3
                or load_sums.shape[0] == 0
                or not np.all(np.isfinite(load_sums))
                or np.any(load_sums < 0)
            ):
                raise ValueError("prepared loads must be finite non-negative [bins, layers, experts]")
            if (
                bin_sample_counts.shape != (load_sums.shape[0],)
                or not np.issubdtype(bin_sample_counts.dtype, np.integer)
                or np.any(bin_sample_counts <= 0)
            ):
                raise ValueError("sample_counts must contain one positive integer per bin")
            load_bins = load_sums / bin_sample_counts[:, None, None]
        current = np.asarray(current_rank_expert_ids)
        if current.ndim != 3 or 0 in current.shape or not np.issubdtype(current.dtype, np.integer):
            raise ValueError("current_rank_expert_ids must be a non-empty integer [layers, ranks, slots] array")
        if load_bins.shape[1] != current.shape[0]:
            raise ValueError("logical load and current placement layer counts must match")
        current = current.astype(np.int64, copy=False)

        anchors = np.asarray(last_committed_mean_ratios, dtype=np.float64)
        if anchors.shape != (current.shape[0],):
            raise ValueError("last_committed_mean_ratios must contain one value per layer")
        if np.any(~np.isnan(anchors) & (~np.isfinite(anchors) | (anchors < 1))):
            raise ValueError("committed mean ratios must be NaN or finite values no smaller than one")
        node_ids = np.asarray(rank_node_ids)
        if (
            node_ids.shape != (current.shape[1],)
            or not np.issubdtype(node_ids.dtype, np.integer)
            or np.any(node_ids < 0)
        ):
            raise ValueError("rank_node_ids must contain one non-negative integer per rank")
        rank_expert_ids = current.copy()
        source_rank_ids = np.broadcast_to(np.arange(current.shape[1])[None, :, None], current.shape).copy()
        source_slot_ids = np.broadcast_to(np.arange(current.shape[2])[None, None, :], current.shape).copy()
        predicted_mean_ratios = np.full(current.shape[0], np.nan, dtype=np.float64)
        imbalance_ratios = np.empty((current.shape[0], 4), dtype=np.float64)
        layer_priority_keys = []
        for layer_id in range(current.shape[0]):
            current_imbalance = cls.placement_imbalance(load_bins[:, layer_id], bin_sample_counts, current[layer_id])
            imbalance_ratios[layer_id] = (
                current_imbalance.mean_ratio,
                current_imbalance.p95_ratio,
                current_imbalance.mean_ratio,
                current_imbalance.p95_ratio,
            )
            gated_imbalance = cls.gated_layer_imbalance(
                load_bins[:, layer_id],
                bin_sample_counts,
                current[layer_id],
                anchors[layer_id],
                config,
                current_imbalance,
            )
            if gated_imbalance is None:
                continue
            relative_deterioration = (
                0.0 if np.isnan(anchors[layer_id]) else gated_imbalance.mean_ratio / anchors[layer_id] - 1.0
            )
            layer_priority_keys.append(
                (-gated_imbalance.mean_ratio, -relative_deterioration, layer_id, gated_imbalance)
            )

        for _, _, layer_id, current_imbalance in sorted(layer_priority_keys):
            layer_plan = cls.plan_layer(
                load_bins[:, layer_id], bin_sample_counts, current[layer_id], node_ids, config, current_imbalance
            )
            if layer_plan is None:
                continue
            rank_expert_ids[layer_id] = layer_plan.placement.rank_expert_ids
            source_rank_ids[layer_id] = layer_plan.placement.source_rank_ids
            source_slot_ids[layer_id] = layer_plan.placement.source_slot_ids
            predicted_mean_ratios[layer_id] = layer_plan.predicted_imbalance.mean_ratio
            imbalance_ratios[layer_id, 2:] = (
                layer_plan.predicted_imbalance.mean_ratio,
                layer_plan.predicted_imbalance.p95_ratio,
            )

        return StairPlan(
            rank_expert_ids=rank_expert_ids,
            source_rank_ids=source_rank_ids,
            source_slot_ids=source_slot_ids,
            predicted_mean_ratios=predicted_mean_ratios,
            imbalance_ratios=imbalance_ratios,
        )

    @staticmethod
    def _gather_layer_shard(local_values: torch.Tensor, num_layers: int, cpu_group) -> torch.Tensor:
        """Gather round-robin layer shards into stage-local layer order."""
        group_size = cpu_group.size()
        if group_size == 1:
            return local_values.clone()
        shard_capacity = (num_layers + group_size - 1) // group_size
        padded = local_values.new_zeros((shard_capacity, *local_values.shape[1:]))
        padded[: local_values.shape[0]].copy_(local_values)
        shards = [torch.empty_like(padded) for _ in range(group_size)]
        torch.distributed.all_gather(shards, padded, group=cpu_group)
        merged = local_values.new_empty((num_layers, *local_values.shape[1:]))
        for owner_rank, shard in enumerate(shards):
            merged[owner_rank::group_size].copy_(shard[: len(range(owner_rank, num_layers, group_size))])
        return merged

    def plan_sharded_rebalance(
        self,
        logical_load_values: np.ndarray,
        current_rank_expert_ids: np.ndarray,
        last_committed_mean_ratios: np.ndarray,
        rank_node_ids: np.ndarray,
        config: StairConfig,
        cpu_group: torch.distributed.ProcessGroup,
        sample_counts: np.ndarray | None = None,
    ) -> StairPlan:
        """Plan round-robin layer shards and gather one stage-local plan.

        Every rank in ``cpu_group`` must call this method with identical model
        inputs and configuration. The group must contain only the current PP
        stage's EPLB ranks. All ranks receive and validate the same complete
        plan; no coordinator rank assembles the result. Input and result shapes
        follow :meth:`plan_rebalance` and :class:`StairPlan`.
        """
        group_size = cpu_group.size()
        local_error: Exception | None = None
        local_plan_fields: tuple[torch.Tensor, ...] | None = None
        current: np.ndarray | None = None
        try:
            current_array = np.asarray(current_rank_expert_ids)
            if current_array.ndim != 3:
                raise ValueError("current_rank_expert_ids must be a [layers, ranks, slots] array")
            current = current_array
            num_layers = current_array.shape[0]
            owned_indices = np.arange(cpu_group.rank(), num_layers, group_size)
            if owned_indices.size:
                local_plan = self._plan_in_subprocess(
                    np.asarray(logical_load_values)[:, owned_indices],
                    current_array[owned_indices],
                    np.asarray(last_committed_mean_ratios)[owned_indices],
                    rank_node_ids,
                    config,
                    sample_counts=sample_counts,
                )
                if local_plan.imbalance_ratios is None:
                    raise RuntimeError("STAIR planner returned no layer imbalance ratios")
                local_plan_fields = (
                    torch.from_numpy(
                        np.stack(
                            (
                                local_plan.rank_expert_ids,
                                local_plan.source_rank_ids,
                                local_plan.source_slot_ids,
                            ),
                            axis=1,
                        )
                    ),
                    torch.from_numpy(np.column_stack((local_plan.predicted_mean_ratios, local_plan.imbalance_ratios))),
                )
            else:
                layer_shape = current_array.shape[1:]
                local_plan_fields = (
                    torch.empty((0, 3, *layer_shape), dtype=torch.int64),
                    torch.empty((0, 5), dtype=torch.float64),
                )
            num_experts = np.asarray(logical_load_values).shape[2]
        except Exception as error:
            local_error = error

        planning_succeeded = torch.tensor(local_error is None, dtype=torch.int32)
        if group_size > 1:
            torch.distributed.all_reduce(
                planning_succeeded,
                op=torch.distributed.ReduceOp.MIN,
                group=cpu_group,
            )
        if not planning_succeeded.item():
            if local_error is not None:
                raise local_error
            raise RuntimeError("STAIR layer shard planning failed on another EPLB rank")
        if current is None or local_plan_fields is None:
            raise RuntimeError("STAIR layer shard planning produced no local plan")

        integer_fields = self._gather_layer_shard(local_plan_fields[0], num_layers, cpu_group).numpy()
        float_fields = self._gather_layer_shard(local_plan_fields[1], num_layers, cpu_group).numpy()
        plan = StairPlan(
            rank_expert_ids=integer_fields[:, 0],
            source_rank_ids=integer_fields[:, 1],
            source_slot_ids=integer_fields[:, 2],
            predicted_mean_ratios=float_fields[:, 0],
            imbalance_ratios=float_fields[:, 1:],
        )
        self.validate_plan(
            current,
            plan,
            num_experts,
            rank_node_ids,
            config.rank_transfer_limit,
            config.cross_node_transfer_limit,
        )
        return plan

    @classmethod
    def validate_plan(
        cls,
        current_rank_expert_ids: np.ndarray,
        plan: StairPlan,
        num_experts: int,
        rank_node_ids: np.ndarray,
        rank_transfer_limit: int,
        cross_node_transfer_limit: int,
    ) -> None:
        """Validate a fixed-shape plan against its current placement.

        Current and planned arrays are ``[layers, ranks, slots]``. Every source
        coordinate must own its target expert in the current placement;
        retained experts must keep their rank and slot. Rank and cross-node
        transfer usage is counted independently for each layer. Predicted mean
        ratios are ``[layers]``: changed layers require a finite value and
        unchanged layers require NaN.
        """
        current = np.asarray(current_rank_expert_ids)
        target = np.asarray(plan.rank_expert_ids)
        source_ranks = np.asarray(plan.source_rank_ids)
        source_slots = np.asarray(plan.source_slot_ids)
        if current.ndim != 3 or 0 in current.shape or not np.issubdtype(current.dtype, np.integer):
            raise ValueError("current_rank_expert_ids must be a non-empty integer [layers, ranks, slots] array")
        if target.shape != current.shape or source_ranks.shape != current.shape or source_slots.shape != current.shape:
            raise ValueError("STAIR plan placement and source arrays must match the current placement shape")
        if not all(np.issubdtype(values.dtype, np.integer) for values in (target, source_ranks, source_slots)):
            raise ValueError("STAIR plan placement and source arrays must contain integers")
        node_ids = np.asarray(rank_node_ids)
        if node_ids.shape != (current.shape[1],) or not np.issubdtype(node_ids.dtype, np.integer):
            raise ValueError("rank_node_ids must contain one integer per rank")
        controls = num_experts, rank_transfer_limit, cross_node_transfer_limit
        invalid_type = any(isinstance(value, bool) or not isinstance(value, int) for value in controls)
        invalid_limits = rank_transfer_limit < -1 or rank_transfer_limit == 0 or cross_node_transfer_limit < -1
        if invalid_type or num_experts < 1 or invalid_limits:
            raise ValueError("STAIR expert count and transfer limits are invalid")

        ratios = np.asarray(plan.predicted_mean_ratios)
        if ratios.shape != (current.shape[0],) or not np.issubdtype(ratios.dtype, np.floating):
            raise ValueError("predicted_mean_ratios must be a floating-point value per layer")
        ratios = ratios.astype(np.float64, copy=False)
        if np.any(~np.isnan(ratios) & (~np.isfinite(ratios) | (ratios < 1))):
            raise ValueError("predicted mean ratios must be NaN or finite values no smaller than one")
        if (
            np.any(source_ranks < 0)
            or np.any(source_ranks >= current.shape[1])
            or np.any(source_slots < 0)
            or np.any(source_slots >= current.shape[2])
        ):
            raise ValueError("STAIR plan contains an out-of-range source coordinate")

        num_layers, num_ranks, num_slots = current.shape
        layer_idx = np.arange(num_layers)[:, None, None]
        rank_idx = np.arange(num_ranks)[None, :, None]
        slot_idx = np.arange(num_slots)[None, None, :]

        # Vectorized placement_replica_counts for current and target.
        for placement, label in ((current, "current"), (target, "target")):
            if np.any(placement < 0) or np.any(placement >= num_experts):
                raise ValueError("rank_expert_ids contains an out-of-range expert")
            placement = placement.astype(np.int64, copy=False)
            counts = np.bincount(
                (placement.reshape(num_layers, -1) + np.arange(num_layers)[:, None] * num_experts).ravel(),
                minlength=num_layers * num_experts,
            ).reshape(num_layers, num_experts)
            if np.any(counts == 0):
                raise ValueError("rank_expert_ids must cover every expert without rank-local duplicates")
            sorted_placement = np.sort(placement, axis=2)
            if np.any(sorted_placement[:, :, 1:] == sorted_placement[:, :, :-1]):
                raise ValueError("rank_expert_ids must cover every expert without rank-local duplicates")

        # Changed-layer / ratio consistency.
        changed = np.any(target != current, axis=(1, 2))
        has_candidate = ~np.isnan(ratios)
        if np.any(changed != has_candidate):
            raise ValueError("predicted_mean_ratios must be finite for changed layers and NaN for unchanged layers")

        # Source ownership: current[src_rank, src_slot] must equal target[dst_rank, dst_slot].
        source_owned = current[layer_idx, source_ranks, source_slots] == target
        if not np.all(source_owned):
            raise ValueError("STAIR source does not own the target expert")

        # Retained experts: if the expert already sits on dst_rank, it must keep its rank and slot.
        slot_map = np.full((num_layers, num_ranks, num_experts), -1, dtype=np.int64)
        slot_map[layer_idx, rank_idx, current] = slot_idx
        retained_slot = slot_map[layer_idx, rank_idx, target]
        is_retained = retained_slot >= 0
        retained_ok = (source_ranks == rank_idx) & (source_slots == retained_slot) & (slot_idx == retained_slot)
        if np.any(is_retained & ~retained_ok):
            raise ValueError("retained experts must keep their current rank and slot")

        # Transfer accounting (moved entries only).
        is_moved = ~is_retained
        dst_ranks = np.broadcast_to(rank_idx, current.shape)
        moved_layer = np.broadcast_to(layer_idx, current.shape)[is_moved]
        moved_src = source_ranks[is_moved].astype(np.int64)
        moved_dst = dst_ranks[is_moved].astype(np.int64)

        outgoing = np.bincount(moved_layer * num_ranks + moved_src, minlength=num_layers * num_ranks).reshape(
            num_layers, num_ranks
        )
        incoming = np.bincount(moved_layer * num_ranks + moved_dst, minlength=num_layers * num_ranks).reshape(
            num_layers, num_ranks
        )
        if rank_transfer_limit != -1 and (
            np.any(outgoing > rank_transfer_limit) or np.any(incoming > rank_transfer_limit)
        ):
            raise ValueError("STAIR plan exceeds a per-rank transfer limit")

        unique_nodes, compact_node_ids = np.unique(node_ids, return_inverse=True)
        num_nodes = unique_nodes.size
        moved_src_node = compact_node_ids[moved_src]
        moved_dst_node = compact_node_ids[moved_dst]
        cross_mask = moved_src_node != moved_dst_node
        if np.any(cross_mask):
            cross_out = np.bincount(
                moved_layer[cross_mask] * num_nodes + moved_src_node[cross_mask],
                minlength=num_layers * num_nodes,
            ).reshape(num_layers, num_nodes)
            cross_in = np.bincount(
                moved_layer[cross_mask] * num_nodes + moved_dst_node[cross_mask],
                minlength=num_layers * num_nodes,
            ).reshape(num_layers, num_nodes)
            if cross_node_transfer_limit != -1 and (
                np.any(cross_out > cross_node_transfer_limit) or np.any(cross_in > cross_node_transfer_limit)
            ):
                raise ValueError("STAIR plan exceeds a per-node cross-node transfer limit")
