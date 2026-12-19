# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
# SPDX-FileCopyrightText: Copyright contributors to the DeepInfer project

"""CPU adaptation of DeepInfer's temporal-peak EPLB placement policy.

Reference: DeepInfer cdd32f0ce5827ccdb817745d961d27c5353ec61e,
``model_executor/eplb/policy.py`` and the Torch references in
``model_executor/layers/tilelang_ops/eplb_schedule.py`` (Apache-2.0).

Replica selection minimizes the sum of per-step expert peaks. Placement then
minimizes per-step rank peaks, rather than balancing a window's summed load.
Ascend adaptations use float64 CPU arithmetic, retain the current layout on
zero or non-improving load, and preserve existing slots within each rank.
Weights and routing-table commits remain owned by the existing EPLB runtime.
"""

from collections import Counter

import numpy as np

_EXPERT_TIE_OFFSET = 1e-4
_COST_RELATIVE_TOLERANCE = 1e-12


def _replicate(load: np.ndarray, num_physical: int) -> tuple[np.ndarray, np.ndarray]:
    """Allocate replicas using DeepInfer's per-step peak-reduction objective."""
    _, num_experts = load.shape
    physical = np.empty(num_physical, dtype=np.int64)
    physical[:num_experts] = np.arange(num_experts)
    counts = np.ones(num_experts, dtype=np.int64)
    biased = load + np.arange(num_experts) * _EXPERT_TIE_OFFSET
    rows = np.arange(load.shape[0])
    for slot in range(num_experts, num_physical):
        scores = biased / counts
        winners = scores.argmax(axis=-1)
        peak = scores.max(axis=-1)
        scores[rows, winners] = load[rows, winners] / (counts[winners] + 1)
        # Every candidate starts at the old peak, except a step's winner,
        # whose replication can reduce that step's peak.
        trials = np.broadcast_to(peak[:, None], load.shape).copy()
        trials[rows, winners] = scores.max(axis=-1)
        expert = int(trials.sum(axis=0).argmin())
        physical[slot] = expert
        counts[expert] += 1
    return physical, counts


def _place(load: np.ndarray, physical: np.ndarray, counts: np.ndarray, capacity: int) -> np.ndarray:
    """Greedily place heavy copies by the sum of each step's rank peak."""
    num_ranks = physical.size // capacity
    vectors = load.T / counts[:, None]
    order = np.argsort(-vectors.sum(axis=-1)[physical], kind="stable")
    rank_loads = np.zeros((num_ranks, load.shape[0]), dtype=np.float64)
    peaks = np.zeros(load.shape[0], dtype=np.float64)
    occupancy = np.zeros(num_ranks, dtype=np.int64)
    destinations = np.empty(physical.size, dtype=np.int64)
    for position, slot in enumerate(order):
        vector = vectors[physical[slot]]
        scores = np.maximum(rank_loads + vector, peaks).sum(axis=-1)
        scores[occupancy == capacity] = np.inf
        rank = int(scores.argmin())
        destinations[position] = rank
        rank_loads[rank] += vector
        occupancy[rank] += 1
        peaks = rank_loads.max(axis=0)
    return physical[order[np.argsort(destinations, kind="stable")]]


def temporal_peak_cost(load: np.ndarray, mapping: np.ndarray, num_ranks: int) -> float:
    """Sum per-step maximum rank loads, assuming evenly routed replicas."""
    counts = np.bincount(mapping, minlength=load.shape[-1])
    physical_load = (load / counts)[..., mapping]
    rank_load = physical_load.reshape(load.shape[0], num_ranks, -1).sum(axis=-1)
    return float(rank_load.max(axis=-1).sum())


def _align_local_slots(target: np.ndarray, current: np.ndarray, num_ranks: int) -> np.ndarray:
    """Keep matching copies in their current slots without changing rank sets."""
    result = target.copy().reshape(num_ranks, -1)
    previous = current.reshape(num_ranks, -1)
    for rank, row in enumerate(result):
        remaining = Counter(row.tolist())
        keep = np.zeros(row.size, dtype=bool)
        for slot, expert in enumerate(previous[rank]):
            if remaining[expert]:
                row[slot] = expert
                remaining[expert] -= 1
                keep[slot] = True
        replacements = iter(expert for expert in target.reshape(num_ranks, -1)[rank] if remaining[expert] > 0)
        for slot in np.flatnonzero(~keep):
            # Consume multiplicities when filling holes, including duplicate
            # replicas of the same logical expert on a destination rank.
            for expert in replacements:
                if remaining[expert] > 0:
                    row[slot] = expert
                    remaining[expert] -= 1
                    break
    return result.reshape(-1)


def plan_deepinfer_placement(
    load_samples: np.ndarray,
    num_physical: int,
    num_ranks: int,
    current_mapping: np.ndarray | None = None,
) -> np.ndarray:
    """Return fully populated ``[layers, physical experts]`` logical IDs.

    Input samples are ``[steps, layers, logical experts]``; a 2-D input is a
    single sample. There must be at least one copy of every logical expert
    and an equal physical-slot capacity on every rank. The planner neither
    mutates input history nor changes the number of allocated physical slots.
    """
    samples = np.asarray(load_samples, dtype=np.float64)
    if samples.ndim == 2:
        samples = samples[None, ...]
    if samples.ndim != 3 or samples.shape[0] == 0 or samples.shape[-1] == 0:
        raise ValueError("DeepInfer EPLB requires non-empty [steps, layers, logical experts] load")
    if not np.all(np.isfinite(samples)) or np.any(samples < 0):
        raise ValueError("DeepInfer EPLB load must be finite and non-negative")
    if not isinstance(num_ranks, int) or isinstance(num_ranks, bool) or num_ranks < 1:
        raise ValueError("DeepInfer EPLB requires a positive integer rank count")
    if not isinstance(num_physical, int) or isinstance(num_physical, bool):
        raise ValueError("DeepInfer EPLB requires an integer physical expert count")
    _, layers, experts = samples.shape
    if num_physical < experts or num_physical % num_ranks:
        raise ValueError("DeepInfer EPLB requires every logical expert and equal rank capacity")
    if current_mapping is None:
        current = np.broadcast_to(np.arange(num_physical) % experts, (layers, num_physical)).copy()
    else:
        current = np.asarray(current_mapping)
        if current.shape != (layers, num_physical) or not np.issubdtype(current.dtype, np.integer):
            raise ValueError("current mapping must be integer [layers, physical experts]")
        if np.any(current < 0) or np.any(current >= experts):
            raise ValueError("current mapping contains an invalid logical expert")
        if any(np.count_nonzero(np.bincount(row, minlength=experts)) != experts for row in current):
            raise ValueError("current mapping must retain every logical expert")
    result = current.astype(np.int64, copy=True)
    capacity = num_physical // num_ranks
    for layer in range(layers):
        load = samples[:, layer]
        if not np.any(load):
            continue
        physical, counts = _replicate(load, num_physical)
        candidate = _place(load, physical, counts, capacity)
        old_cost = temporal_peak_cost(load, current[layer], num_ranks)
        new_cost = temporal_peak_cost(load, candidate, num_ranks)
        tolerance = _COST_RELATIVE_TOLERANCE * max(1.0, old_cost)
        if new_cost < old_cost - tolerance:
            result[layer] = _align_local_slots(candidate, current[layer], num_ranks)
    return result
