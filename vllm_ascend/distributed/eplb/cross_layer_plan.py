# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Cross-layer replication planning on STAIR temporal load bins."""

from typing import NamedTuple

import numpy as np


class SharedPlan(NamedTuple):
    layout: np.ndarray  # [layer, rank, primaries + 1]. -1 marks an unrouted suffix.
    budget: int  # Physical suffix addresses per rank, separate from the transfer buffers.


def _loads(values: np.ndarray, ranks: int) -> np.ndarray:
    if values.ndim != 3 or not values.size or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Expected nonempty, finite and non-negative [bins, layers, experts] statistics")
    if not isinstance(ranks, int) or ranks < 2 or values.shape[2] % ranks:
        raise ValueError("Each rank must hold an equal primary partition")
    return np.ascontiguousarray(values.transpose(1, 2, 0), dtype=np.float64)


def _place(history: np.ndarray, ranks: int, extras: np.ndarray, z_score: float) -> np.ndarray:
    """Reserve distinct receivers before packing each expert's primary."""
    layers, experts, bins = history.shape
    rows = np.arange(layers)
    width = experts // ranks
    copies = np.ones((layers, experts), dtype=np.int64)
    demand = history.mean(2) + z_score * history.std(2)
    for i in range(int(extras.max())):
        # A single rank may never own two instances of the same expert.
        best = np.where(copies < ranks, demand / copies, -np.inf).argmax(1)
        selected = rows[extras > i]
        copies[selected, best[selected]] += 1

    order = np.argsort(-demand / copies, axis=1, kind="stable")
    share = history / copies[..., None]
    table = np.full((layers, ranks, width + 1), -1, dtype=np.int64)
    size = np.zeros((layers, ranks), dtype=np.int64)
    load = np.zeros((layers, ranks, bins))
    failed = np.zeros(layers, dtype=bool)
    for expert in order.T:
        need = copies[rows, expert]
        qty = share[rows, expert]
        after = load + qty[:, None]
        # The variance of the sum includes co-activation with already placed experts.
        cost = after.mean(2) + z_score * after.std(2)
        for i in range(1, int(need.max())):
            active = rows[need > i]
            dest = np.where(table[:, :, -1] < 0, cost, np.inf).argmin(1)
            index = active, dest[active]
            table[index[0], index[1], -1] = expert[active]
            load[index] += qty[active]
            cost[index] = np.inf
        score = np.where(size < width, cost, np.inf)
        target = score.argmin(axis=1)
        # A late split can collide with the last free primary rank.
        # Finish the greedy pass without letting that layer limit all others.
        stuck = ~np.isfinite(score[rows, target])
        failed |= stuck
        target[stuck] = size[stuck].argmin(1)
        table[rows, target, size[rows, target]] = expert
        size[rows, target] += 1
        load[rows, target] += qty
    for layer in np.flatnonzero(failed):
        # At most ranks extra copies. Consecutive receivers and the rank
        # just after each group are disjoint for that expert. Group ends
        # are distinct, even if only one primary fits on each rank.
        target_table = table[layer]
        target_table.fill(-1)
        offset = 0
        for expert_id in np.flatnonzero(copies[layer] > 1):
            end = offset + int(copies[layer, expert_id]) - 1
            target_table[offset:end, -1] = expert_id
            target_table[end % ranks, 0] = expert_id
            offset = end
        base = target_table[:, :-1]
        base[base < 0] = np.flatnonzero(copies[layer] == 1)
    return table


def _peak(history: np.ndarray, table: np.ndarray) -> np.ndarray:
    layers, experts, bins = history.shape
    rows = np.arange(layers)[:, None, None]
    copies = np.zeros((layers, experts + 1), dtype=np.int64)
    np.add.at(copies, (rows, table), 1)
    if not copies[:, :-1].all():
        raise ValueError("Missing primary")
    divided = np.zeros((layers, experts + 1, bins))
    divided[:, :-1] = history / copies[:, :-1, None]
    work = divided[rows, table].sum(2)
    return work.max(1).sum(1)


def _quotas(cost: np.ndarray, ranks: int) -> np.ndarray:
    """Find the fewest slots near the best attainable two-window peak sum."""
    layers = cost.shape[1]
    # Two scratch buffers and live replicas must fit in less space than a
    # full per-layer suffix. At least one live slot is needed for feedback.
    cap = max(layers - 3, 1) * ranks
    best = np.full(cap + 1, np.inf)
    best[0] = 0
    choice = np.zeros((layers, cap + 1), dtype=np.int64)
    for layer in range(layers):
        nxt = np.full_like(best, np.inf)
        for n, loss in enumerate(cost[:, layer]):
            trial = best[: cap + 1 - n] + loss
            better = trial < nxt[n:]
            nxt[n:][better] = trial[better]
            choice[layer, n:][better] = n
        best = nxt
    total = int(np.flatnonzero(best <= 1.01 * best.min())[0])
    out = np.zeros(layers, dtype=np.int64)
    for layer in reversed(range(layers)):
        out[layer] = choice[layer, total]
        total -= out[layer]
    return out


def _spread(table: np.ndarray) -> SharedPlan:
    """Relabel complete rank rows to use consecutive receivers, wrapping across layers."""
    result = np.empty_like(table)
    layers, ranks, _ = table.shape
    offset = 0
    for layer in range(layers):
        used = table[layer, :, -1] >= 0
        ordered = np.argsort(~used, kind="stable")
        result[layer, (offset + np.arange(ranks)) % ranks] = table[layer, ordered]
        offset += int(used.sum())
    return SharedPlan(result, max(1, (offset + ranks - 1) // ranks))


def graph_slots(plan: SharedPlan) -> np.ndarray:
    """Bind one fixed suffix address per layer and rank before graph capture."""
    active = plan.layout[:, :, -1] >= 0
    if plan.budget < 1 or (active.sum(0) > plan.budget).any():
        raise ValueError("Insufficient storage for shared expert slots")
    # Unused suffixes still need a valid address. They have no incoming routes.
    return np.where(active, active.cumsum(0) - 1, np.arange(len(active))[:, None] % plan.budget)


def _refine(table: np.ndarray, history: np.ndarray) -> None:
    """Try each pair of ranks once. Keep receivers and all replicated primaries fixed."""
    layers, ranks, width = table.shape
    ids = np.arange(layers)
    width -= 1
    copies = np.zeros((layers, history.shape[1] + 1), dtype=np.int64)
    np.add.at(copies, (ids[:, None, None], table), 1)
    weights = np.zeros((layers, history.shape[1] + 1, history.shape[-1]))
    weights[:, :-1] = history / copies[:, :-1, None]
    work = weights[ids[:, None, None], table].sum(2)
    attempted = np.broadcast_to(np.eye(ranks, dtype=bool), (layers, ranks, ranks)).copy()
    for _ in range(ranks * (ranks - 1) // 2):
        dev = work - work.mean(1, keepdims=True)
        squared = (dev**2).sum(-1)
        distance = squared[:, :, None] + squared[:, None, :] - 2 * np.einsum("lrs,lks->lrk", dev, dev)
        impact = ((work == work.max(1, keepdims=True)) * dev).sum(-1)
        priority = distance * (impact[:, :, None] + impact[:, None, :])
        priority[attempted] = -np.inf
        a, b = np.divmod(priority.reshape(layers, -1).argmax(1), ranks)
        attempted[ids, a, b] = attempted[ids, b, a] = True
        left, right = (ids, a), (ids, b)
        x, y = table[left][:, :width], table[right][:, :width]
        u, v = weights[ids[:, None], x], weights[ids[:, None], y]
        center = (work[left] + work[right]) / 2
        gap = (work[left] - work[right]) / 2
        rest = work.copy()
        rest[left] = rest[right] = 0
        floor = rest.max(1) - center
        before = np.maximum(np.abs(gap), floor).sum(-1)
        # Swapping a primary preserves the pair's mean. Only the half-difference changes.
        diff = np.abs((gap[:, None, :] - u)[:, :, None, :] + v[:, None, :, :])
        after = np.maximum(diff, floor[:, None, None, :]).sum(-1)
        linked = (copies[ids[:, None], x] != 1)[:, :, None] | (copies[ids[:, None], y] != 1)[:, None, :]
        after[linked] = np.inf
        i, j = np.divmod(after.reshape(layers, -1).argmin(1), width)
        keep = after[ids, i, j] < before - 1e-6
        delta = (u[ids, i] - v[ids, j]) * keep[:, None]
        work[left] -= delta
        work[right] += delta
        chosen = ids[keep]
        src, dst = (chosen, a[chosen], i[chosen]), (chosen, b[chosen], j[chosen])
        table[src], table[dst] = table[dst], table[src]


def initial_batches(plan: SharedPlan) -> list[list[tuple[int, int, int]]]:
    """Schedule (layer, receiver, expert) without using a layer or a rank twice per batch."""
    table = plan.layout
    graph_slots(plan)
    batches: list[list[tuple[int, int, int]]] = []
    endpoints: list[set[int]] = []
    changed: list[set[int]] = []
    for layer, dest in zip(*np.nonzero(table[:, :, -1] >= 0)):
        expert = int(table[layer, dest, -1])
        (source,) = np.flatnonzero((table[layer, :, :-1] == expert).any(1))
        if source == dest:
            raise ValueError("A rank cannot receive its own primary")
        for idx, busy in enumerate(endpoints):
            if layer not in changed[idx] and source not in busy and dest not in busy:
                break
        else:
            idx = len(batches)
            batches.append([])
            endpoints.append(set())
            changed.append(set())
        endpoints[idx].update((int(source), int(dest)))
        changed[idx].add(int(layer))
        batches[idx].append((int(layer), int(dest), expert))
    return batches


def calibrate(first: np.ndarray, second: np.ndarray, ranks: int, z_score: float) -> SharedPlan:
    """Fit on each real window and score on the opposite one. Never mix EP ranks."""
    a, b = _loads(first, ranks), _loads(second, ranks)
    if a.shape[:2] != b.shape[:2] or not np.isfinite(z_score) or z_score < 0:
        raise ValueError("Incompatible warmup windows or risk coefficient")
    if not a.any() or not b.any():
        raise ValueError("Calibration requires two nonempty windows")
    layers = len(a)
    losses = []
    for train, test in ((a, b), (b, a)):
        costs = []
        for n in range(ranks + 1):
            place = _place(train, ranks, np.full(layers, n), z_score)
            costs.append(_peak(test, place))
        losses.append(np.stack(costs) / test.sum())
    quotas = _quotas(np.maximum(*losses), ranks)
    history = np.concatenate((a, b), axis=2)
    plan = _spread(_place(history, ranks, quotas, z_score))
    # Bound calibration scratch even for wider models. Process layers in groups.
    width = history.shape[1] // ranks
    group = max(1, (4 * 1024 * 1024) // (history.shape[-1] * width * width))
    for start in range(0, layers, group):
        _refine(plan.layout[start : start + group], history[start : start + group])
    return plan
