# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Share a bounded pool of extra experts across MoE layers on each EP rank."""

import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
import torch.distributed as dist
from vllm.logger import logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from vllm_ascend.distributed.eplb.cross_layer_plan import graph_slots, initial_batches
from vllm_ascend.distributed.eplb.eplb_communicator import (
    AscendGlooEplbCommunicator,
    _allocate_receive_buffer,
    _view_layout,
)
from vllm_ascend.distributed.eplb.placement import _bcast_rank0

if TYPE_CHECKING:
    from vllm_ascend.distributed.eplb.replica_budget import WarmupBudget


class ReplicaMove(NamedTuple):
    rank: int
    donor: int
    layer: int
    expert: int


class PrimarySwap(NamedTuple):
    layer: int
    left: int  # logical expert IDs, resolved against the live primary map
    right: int


class _Scores(NamedTuple):
    gain: np.ndarray
    experts: np.ndarray
    donors: np.ndarray
    busiest: np.ndarray
    work: np.ndarray
    share: np.ndarray


def _score_moves(table: np.ndarray, counts: np.ndarray, budget: int = 1, *, slots: np.ndarray | None = None) -> _Scores:
    """Score each destination and identify donors and peak ranks."""
    layers, ranks, width = table.shape
    logical = ranks * (width - 1)
    if counts.shape != (layers, logical) or not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Invalid logical loads")
    # Validate before indexing on the planner rank. Peers are waiting for its broadcast.
    if not layers or ranks < 2 or width < 2 or np.any(table < -1) or np.any(table >= logical):
        raise ValueError("Inconsistent online replica layout")
    occupied = table[:, :, -1] >= 0
    owners = np.zeros((layers, logical + 1, ranks), dtype=bool)
    owners[np.arange(layers)[:, None, None], table, np.arange(ranks)[None, :, None]] = True
    owners = owners[:, :-1]
    copies = owners.sum(axis=-1)
    if not copies.all() or budget < 1 or (occupied.sum(axis=0) > budget).any():
        raise ValueError("Inconsistent online replica layout")
    share = counts / copies
    work = np.einsum("le,ler->lr", share, owners)
    peak = work.max(axis=1)
    # A useful copy must relieve a peak rank. For tied peaks it must help
    # every one of them, so one peak rank still gives a complete shortlist.
    rows = np.arange(layers)
    busiest = work.argmax(axis=1)
    hot = np.sort(table[rows, busiest], axis=1)
    ids = rows[:, None], hot
    holders = owners[ids]
    relief = holders * (share[ids] / (copies[ids] + 1))[:, :, None]
    residual = (work[:, None, :] - relief).max(axis=2)
    incoming = counts[ids] / (copies[ids] + 1)
    gain = peak[:, None, None] - np.maximum(residual[:, :, None], work[:, None, :] + incoming[:, :, None])
    gain[holders | (hot < 0)[:, :, None]] = -np.inf
    experts = gain.argmax(axis=1)
    gross = gain[rows[:, None], experts, np.arange(ranks)]
    choices = hot[rows[:, None], experts]
    benefit = gross.copy()
    # One suffix per layer and rank. Multiple slots on the same rank must
    # belong to different layers. A same-layer replacement always retires
    # that exact suffix, even if another layer is cheaper to evict.
    # Capture fixes every layer's destination address. In graph mode a
    # candidate can only retire the current owner of its own storage bucket.
    if slots is not None and (slots.shape != (layers, ranks) or (slots < 0).any() or (slots >= budget).any()):
        raise ValueError("Invalid captured slot assignment")
    buckets = slots if slots is not None else np.zeros((layers, ranks), dtype=int)
    eviction = np.zeros((budget if slots is not None else 1, ranks))
    if slots is None:
        eviction[0, occupied.sum(axis=0) == budget] = np.inf
    cheapest = np.full(eviction.shape, -1)
    for donor, rank in zip(*occupied.nonzero()):
        old = table[donor, rank, -1]
        after = work[donor] + owners[donor, old] * (share[donor, old] / (copies[donor, old] - 1))
        after[rank] = work[donor, rank] - share[donor, old]
        penalty = after.max() - peak[donor]
        bucket = buckets[donor, rank]
        if slots is not None and cheapest[bucket, rank] >= 0:
            raise ValueError("Multiple active layers share a captured EPLB slot")
        if slots is not None or penalty < eviction[bucket, rank]:
            eviction[bucket, rank] = penalty
            cheapest[bucket, rank] = donor

        # Eviction can change the busiest rank. Consider all experts for
        # this same-layer replacement, including those outside the shortlist.
        relieved = owners[donor] * (share[donor] / (copies[donor] + 1))[:, None]
        remaining = (after - relieved).max(axis=1)
        same = peak[donor] - np.maximum(remaining, after[rank] + counts[donor] / (copies[donor] + 1))
        same[owners[donor, :, rank]] = -np.inf
        expert = int(same.argmax())
        choices[donor, rank] = expert
        gross[donor, rank] = benefit[donor, rank] = same[expert]

    donors = np.where(occupied, rows[:, None], cheapest[buckets, np.arange(ranks)])
    benefit -= np.where(occupied, 0, eviction[buckets, np.arange(ranks)])
    benefit[np.minimum(gross, benefit) <= 0.01 * peak[:, None]] = -np.inf
    return _Scores(benefit, choices, donors, busiest, work, share)


def _primary_candidates(table: np.ndarray, scores: _Scores) -> Iterator[tuple[float, PrimarySwap]]:
    """Exchange two primaries in one layer, keeping every replica and its address."""
    for layer, hot in enumerate(scores.busiest):
        work = scores.work[layer]
        peak = work[hot]
        # Any improving swap must involve the unique peak. Even swapping
        # with the runner-up cannot lower both ranks below the old runner-up.
        second = np.partition(work, -2)[-2]
        threshold = 0.01 * peak
        if peak - second <= threshold:
            continue
        ids = table[layer, :, :-1]
        suffix = table[layer, :, -1]
        load = scores.share[layer, ids]
        # [destination, outgoing slot, returning slot]. Copies elsewhere
        # keep their share. Neither receiver can already hold the arrival.
        delta = load[hot, :, None] - load[:, None, :]
        after = np.maximum(peak - delta, work[:, None, None] + delta)
        after[hot] = np.inf
        after[ids[hot] == suffix[:, None]] = np.inf
        after = np.where((ids == suffix[hot])[:, None, :], np.inf, after)
        dst, i, j = np.unravel_index(after.argmin(), after.shape)
        gain = peak - max(second, after[dst, i, j])
        if gain > threshold:
            yield float(gain / 2), PrimarySwap(layer, int(ids[hot, i]), int(ids[dst, j]))


def _scope(table: np.ndarray, move: ReplicaMove | PrimarySwap) -> tuple[set[int], set[int]]:
    """Resolve endpoints against the live primaries, never the replica suffix."""
    rows = table[move.layer, :, :-1]
    if isinstance(move, PrimarySwap):
        (src,) = np.nonzero(rows == move.left)[0]
        (dst,) = np.nonzero(rows == move.right)[0]
        return {int(src), int(dst)}, {move.layer}
    (src,) = np.nonzero(rows == move.expert)[0]
    layers = {move.layer}
    if move.donor >= 0:
        layers.add(move.donor)
    return {int(src), move.rank}, layers


def _projected_peak(table: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Compute a rank peak for each layer, with equal routing across copies."""
    rows = np.arange(len(table))[:, None, None]
    copies = np.zeros((len(table), counts.shape[1] + 1), dtype=np.int64)
    np.add.at(copies, (rows, table), 1)
    share = np.zeros_like(copies, dtype=np.float64)
    share[:, :-1] = counts / copies[:, :-1]
    return share[rows, table].sum(axis=2).max(axis=1)


class _Reference(NamedTuple):
    counts: np.ndarray
    ceiling: np.ndarray
    remaining: float


def _remember_window(
    prior: _Reference | None, table: np.ndarray, counts: np.ndarray
) -> tuple[_Reference | None, _Reference | None]:
    """Protect a larger window until another window's worth of routes has arrived."""
    volume = float(counts.sum())
    if not np.isfinite(volume) or volume < 0 or (counts < 0).any():
        raise ValueError("Invalid reference counts")
    if volume == 0:
        return prior, None
    # Renew on a comparable window too. Otherwise a slightly smaller
    # prefill can consume nearly all the reference just before decoding.
    if prior is None or volume >= prior.remaining or volume >= 0.99 * prior.counts.sum():
        # Reuse the existing one percent move threshold as a per-layer
        # envelope. It is relative to one fixed layout, not to each new move.
        peak = _projected_peak(table, counts)
        return _Reference(counts, 1.01 * peak, volume), None
    return prior._replace(remaining=prior.remaining - volume), prior


def _preserves_reference(
    table: np.ndarray, item: ReplicaMove | PrimarySwap, reference: _Reference, layers: set[int]
) -> bool:
    # A donor and its destination may be in different layers. Both matter.
    affected = sorted(layers)
    proposal = table[affected]
    layer = proposal[affected.index(item.layer)]
    if isinstance(item, PrimarySwap):
        primaries = layer[:, :-1]
        left, right = primaries == item.left, primaries == item.right
        primaries[left], primaries[right] = item.right, item.left
    else:
        if item.donor >= 0:
            proposal[affected.index(item.donor), item.rank, -1] = -1
        layer[item.rank, -1] = item.expert
    after = _projected_peak(proposal, reference.counts[affected])
    return bool((after <= reference.ceiling[affected]).all())


def choose_batch(
    table: np.ndarray,
    counts: np.ndarray,
    budget: int = 1,
    *,
    slots: np.ndarray | None = None,
    allow_primary_migration: bool = False,
    reference: _Reference | None = None,
) -> list[ReplicaMove | PrimarySwap]:
    """Pack independent moves in score order, respecting the previous high-volume window."""
    scores = _score_moves(table, counts, budget, slots=slots)
    candidates: list[tuple[float, ReplicaMove | PrimarySwap]] = []
    # Preserve tie order: replicas before swaps, then receiver and layer.
    for dest, layer in zip(*np.isfinite(scores.gain.T).nonzero()):
        move = ReplicaMove(int(dest), int(scores.donors[layer, dest]), int(layer), int(scores.experts[layer, dest]))
        candidates.append((float(scores.gain[layer, dest]), move))
    if allow_primary_migration:
        candidates.extend(_primary_candidates(table, scores))
    busy: set[int] = set()
    touched: set[int] = set()
    selected = []
    for _, item in sorted(candidates, key=lambda x: -x[0]):
        if item.layer in touched:
            continue
        pair, layers = _scope(table, item)
        if len(pair) != 2 or pair & busy or layers & touched:
            continue
        if reference is not None and not _preserves_reference(table, item, reference, layers):
            continue
        selected.append(item)
        busy.update(pair)
        touched.update(layers)
        if len(busy) + 2 > table.shape[1]:
            break
    return selected


def _default_slots(table: np.ndarray, budget: int) -> np.ndarray:
    return np.broadcast_to((np.arange(len(table)) % budget)[:, None], table.shape[:2])


def choose_move(
    table: np.ndarray,
    counts: np.ndarray,
    budget: int = 1,
    *,
    graph: bool = False,
    allow_primary_migration: bool = False,
) -> ReplicaMove | PrimarySwap | None:
    slots = _default_slots(table, budget) if graph else None
    moves = choose_batch(table, counts, budget, slots=slots, allow_primary_migration=allow_primary_migration)
    return moves[0] if moves else None


def initial_moves(table: np.ndarray, counts: np.ndarray) -> list[ReplicaMove]:
    """Fill disjoint pairs on the first update without reusing a rank or layer."""
    if (table[:, :, -1] >= 0).any():
        raise ValueError("Initial placement requires unused replica slots")
    scores = _score_moves(table, counts)
    benefit, choices, sources = scores.gain, scores.experts, scores.busiest
    # On ties, prefer a receiver with less potential benefit as a sender.
    outgoing = np.zeros(table.shape[1])
    np.maximum.at(outgoing, sources, benefit.max(axis=1))
    order = np.lexsort((np.repeat(outgoing, len(table)), -benefit.T.ravel()))
    used: set[int] = set()
    assigned: set[int] = set()
    moves = []
    # A cold layer has exactly one owner per expert. Independent layers
    # have additive savings and disjoint endpoints need just one buffer.
    for index in order:
        dest, layer = divmod(int(index), len(table))
        if benefit[layer, dest] <= 0:
            break
        if layer in assigned or dest in used:
            continue
        expert = int(choices[layer, dest])
        source = int(sources[layer])
        if source in used:
            continue
        moves.append(ReplicaMove(dest, -1, layer, expert))
        used.update((source, dest))
        if len(used) + 2 > len(outgoing):
            break
        assigned.add(layer)
    return moves


def initial_online_layout(layers: int, logical: int, ranks: int) -> list[list[int]]:
    """Each rank starts with only its equal primary partition and an unrouted suffix."""
    if ranks < 2 or layers < 1 or logical < ranks or logical % ranks:
        raise ValueError("Online EPLB requires an equal primary partition and at least two EP ranks")
    primary = np.arange(logical).reshape(ranks, -1)
    row = np.pad(primary, ((0, 0), (0, 1)), constant_values=-1).reshape(-1).tolist()
    return [row.copy() for _ in range(layers)]


class _Staged(NamedTuple):
    transport: AscendGlooEplbCommunicator
    table: np.ndarray
    changed: list[int]
    target: list[torch.Tensor] | None
    incoming: ReplicaMove | None
    before: dict[int, list[torch.Tensor]]


@dataclass
class _InFlight:
    staged: _Staged
    future: Future[float]
    moves: list[ReplicaMove | PrimarySwap]
    start: float
    submit_ms: float
    steps: int = 0
    poll_ms: float = 0.0

    @property
    def pending_result(self) -> Future[float] | None:
        # The STAIR readiness pipeline must also see failures as completed.
        return self.future if self.future.done() else None


class OnlineReplicas:
    """Publish replica transfers between forwards while keeping primaries readable."""

    def __init__(
        self,
        model_state: Any,
        rows: list[list[int]],
        group: Any,
        *,
        budget: int = 1,
        warmup: "WarmupBudget | None" = None,
        allow_primary_migration: bool = False,
    ):
        self.state = model_state
        self.group = group
        self.warmup = warmup
        self.graph = getattr(warmup, "graph", False) is True
        self.allow_primary_migration = allow_primary_migration
        self.staging = 2 if self.graph or self.allow_primary_migration else 1
        self.budget = warmup.restore(group, len(rows)) if warmup is not None else budget
        self.rank = group.rank()
        self.table = np.asarray(rows, dtype=np.int64).reshape(len(rows), group.size(), -1)
        self.base = model_state.model.num_logical_experts // group.size()
        # _init_views includes the mandatory receive buffers. Gather any
        # setup error (including OOM) before voting on optional pool growth.
        try:
            schema: tuple[Any, ...] | str = self._init_views()
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            schema = str(exc)
        formats: list[Any] = [None] * group.size()
        dist.all_gather_object(formats, schema, group=group)
        for rank, other in enumerate(formats):
            if isinstance(other, str):
                raise ValueError(f"Cross-layer EPLB setup failed on rank {rank}: {other}")
        if any(other != schema for other in formats):
            raise ValueError("Online EPLB requires identical layouts across ranks")
        staging = self.staging
        if self.warmup is not None and self.budget > 1 and not self._agree(len(self.spares) == self.budget + staging):
            del self.spares[staging + 1 :]
            self.budget = 1
            logger.warning("Cross-layer warmup pool did not fit on every rank, using one live slot per rank")
        plan = warmup.plan if warmup is not None else None
        # If optional growth failed, keep the already loaded primaries. No
        # replica is routed until its storage is available on every rank.
        if plan is not None and plan.budget != self.budget:
            plan = None
        self._initial_batches = initial_batches(plan) if plan is not None else []
        self.slots = None
        if self.graph:
            self.slots = graph_slots(plan) if plan is not None else _default_slots(self.table, self.budget)
            # Bind only after all ranks agree on the final size, before capture.
            # Neither publication nor rollback may replace any captured address.
            self.buckets = self.spares[2:]
            del self.spares[2:]
            for i, views in enumerate(self.views):
                for view, weight in zip(views, self.buckets[self.slots[i, self.rank]]):
                    view[-1] = weight
        self.generation = 0
        self._transport: AscendGlooEplbCommunicator | None = None

        self._reference: _Reference | None = None
        self.pending: _InFlight | None = None
        self._worker: ThreadPoolExecutor | None = None
        self._stream: torch.Stream | None = None

    def install(self) -> None:
        """Fill the restored suffixes once, before graph capture and serving."""
        for batch in self._initial_batches:
            moves = [ReplicaMove(dest, -1, layer, expert) for layer, dest, expert in batch]
            if not self._apply(*moves):
                raise RuntimeError("Could not install calibrated cross-layer replicas")
        self._initial_batches.clear()

    def start_async(self) -> None:
        if self._worker is not None:
            raise RuntimeError("Cross-layer transfers already started")
        device = self.state.physical_to_logical_map.device
        if device.type != "cpu":
            self._stream = torch.Stream(device=device)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cross-layer-eplb")

    def _transfer(self, transport: AscendGlooEplbCommunicator) -> float:
        start = time.monotonic()
        with torch.inference_mode(), gpu_sync_allowed():
            if self._stream is not None:
                torch.accelerator.set_device_index(self._stream.device.index)
            transport.set_stream(self._stream)
            transport.execute()
            if self._stream is not None:
                # execute() submits the final H2D copy non-blocking.
                self._stream.synchronize()
        return (time.monotonic() - start) * 1000

    def drain(self, timeout: float) -> None:
        # During suspension/teardown discard the unpublished staging buffer.
        pending = self.pending
        if pending is not None:
            work = getattr(pending, "_eplb_ready_work", None)
            if work is not None:
                work.wait(timeout=timedelta(seconds=timeout))
            pending.future.result(timeout=timeout)
            self.pending = None

    def close(self, timeout: float) -> None:
        self.drain(timeout)
        if self._worker is not None:
            self._worker.shutdown()
            self._worker = None

    def _init_views(self) -> tuple[Any, ...]:
        active = (self.table[:, self.rank, self.base :] >= 0).sum()
        if self.budget < 1 or active > self.budget or (self.warmup is not None and active):
            raise ValueError("Invalid per-rank replica budget")
        self.layers = [getattr(layer, "routed_experts", layer) for layer in self.state.model.moe_layers]
        # These are the actual operator lists. get_expert_weights() wraps them
        # in new lists, so replacing one of those entries would go unnoticed.
        self.views = [layer.quant_method.get_eplb_weight_views(layer) for layer in self.layers]
        schema = None
        for layer, views in zip(self.layers, self.views):
            # Some quantizers recreate per-expert wrappers on each call. A
            # slot swap on a wrapper would leave the operator using old data.
            current = layer.quant_method.get_eplb_weight_views(layer)
            if (
                not views
                or len(current) != len(views)
                or any(
                    not isinstance(v, list)
                    or v is not other
                    or getattr(v, "nz_cast_spec", None) is not None
                    or len(v) != self.table.shape[2]
                    for v, other in zip(views, current)
                )
            ):
                raise ValueError("Online EPLB requires stable operator lists without parameterized NZ casts")
            layout = tuple(_view_layout(v) for v in views)
            if schema is not None and schema != layout:
                raise ValueError("Online EPLB requires matching weight layouts across MoE layers")
            schema = layout
        sample = [view[0] for view in self.views[0]]
        # Primary weights and captured replicas need an in-place rollback buffer.
        base_capacity = 1 if self.warmup is not None else self.budget
        size = self.staging + base_capacity - int(active)
        self.spares = [_allocate_receive_buffer(sample) for _ in range(size)]
        if self.budget > base_capacity:
            # Ranks vote on optional growth after exchanging setup errors.
            # Never mask a base allocation failure or a layout error.
            with suppress(torch.OutOfMemoryError):
                self.spares.extend([_allocate_receive_buffer(sample) for _ in range(self.budget - base_capacity)])
        if self.graph:
            # Keep even inactive weights and their quantization metadata valid.
            for slot in self.spares[2:]:
                self._copy_slot(slot, sample)
        return self.table.shape, self.budget, self.graph, self.allow_primary_migration, schema

    @staticmethod
    def _copy_slot(dst: list[torch.Tensor], src: list[torch.Tensor]) -> None:
        for target, weight in zip(dst, src):
            target.copy_(weight)

    def _agree(self, ok: bool) -> bool:
        vote = torch.tensor([int(ok)], dtype=torch.int32, device="cpu")
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.group)
        return bool(vote.item())

    def _prepare(self, table: np.ndarray, move: ReplicaMove) -> tuple[int, int]:
        rank, donor, layer, expert = move
        layers, ranks = self.table.shape[:2]
        if not (0 <= rank < ranks and -1 <= donor < layers and 0 <= layer < layers and 0 <= expert < self.base * ranks):
            raise ValueError("Invalid replica move")
        current = table[:, rank]
        active = np.flatnonzero(current[:, -1] >= 0)
        if (
            (donor < 0 and active.size >= self.budget)
            or (donor >= 0 and donor not in active)
            or (current[layer, -1] >= 0 and donor != layer)
        ):
            raise ValueError("Invalid donor for online EPLB")
        if self.slots is not None:
            owners = active[self.slots[active, rank] == self.slots[layer, rank]]
            if owners.tolist() != ([] if donor < 0 else [donor]):
                raise ValueError("Invalid donor for a captured EPLB slot")
        if expert in current[layer]:
            raise ValueError("Expert is already present on the target rank")
        if donor >= 0:
            current[donor, -1] = -1
        (owner,) = np.argwhere(table[layer, :, : self.base] == expert)
        source, slot = map(int, owner)
        current[layer, -1] = expert
        return source, slot

    def _publish(self, table: np.ndarray, changed: list[int]) -> None:
        from vllm_ascend.distributed.eplb.eplb_state import refresh_model_routing_tables
        from vllm_ascend.patch.platform.patch_eplb import _commit_ascend_maps_for_layer, _prepare_commit_maps

        for i in changed:
            row = table[i, self.rank].tolist()
            layer = self.layers[i]
            layer._static_logical_to_local_slot = {eid: pos for pos, eid in enumerate(row) if eid >= 0}
            layer._cross_layer_padding = row.count(-1)
            maps = _prepare_commit_maps(self.state, torch.from_numpy(table[i].reshape(-1)))
            _commit_ascend_maps_for_layer(self.state, *maps, i)
            refresh_model_routing_tables(self.state, i)
        self._sync()

    def _sync(self) -> None:
        if self.state.physical_to_logical_map.device.type != "cpu":
            torch.accelerator.current_stream().synchronize()

    def _stage_swap(
        self, table: np.ndarray, swap: PrimarySwap, transport: AscendGlooEplbCommunicator
    ) -> list[torch.Tensor] | None:
        layer, left, right = swap
        if not self.allow_primary_migration or not 0 <= layer < len(table) or left == right:
            raise ValueError("Invalid primary exchange")
        rows = table[layer]
        (a,) = np.argwhere(rows[:, : self.base] == left)
        (b,) = np.argwhere(rows[:, : self.base] == right)
        src, i = map(int, a)
        dst, j = map(int, b)
        if src == dst or left in rows[dst] or right in rows[src]:
            raise ValueError("Primary exchange would duplicate an expert")
        rows[src, i], rows[dst, j] = right, left
        if self.rank not in (src, dst):
            return None
        peer, slot, sent, received = (dst, i, left, right) if self.rank == src else (src, j, right, left)
        target = [view[slot] for view in self.views[layer]]
        transport.add_send(target, peer, sent)
        transport.add_recv(self.spares[-1], peer, received)
        return target

    def _stage(self, move: ReplicaMove | PrimarySwap, *others: ReplicaMove | PrimarySwap) -> _Staged | None:
        if self.pending is not None:
            raise RuntimeError("Cross-layer transfer already in flight")
        table = self.table.copy()
        changed: list[int] = []
        endpoints: set[int] = set()
        incoming = None
        target = None
        before = {}
        accepted = False
        try:
            # Validate the whole batch before enqueuing any point-to-point transfer.
            touched: set[int] = set()
            for item in (move, *others):
                pair, layers = _scope(self.table, item)
                if len(pair) != 2 or pair & endpoints or layers & touched:
                    raise ValueError("Overlapping cross-layer moves")
                endpoints.update(pair)
                touched.update(layers)
            # Keep pinned CPU buffers across moves. A failed prepare vote
            # must discard this queue, including any send or receive already added.
            transport = self._transport or AscendGlooEplbCommunicator(self.group)
            self._transport = None
            for item in (move, *others):
                if isinstance(item, PrimarySwap):
                    local = self._stage_swap(table, item, transport)
                    if local is not None:
                        target = local
                    changed.append(item.layer)
                    continue
                rank, donor, layer, expert = item
                source, slot = self._prepare(table, item)
                if donor >= 0 and donor != layer:
                    changed.append(donor)
                changed.append(layer)
                if self.rank == source:
                    transport.add_send([view[slot] for view in self.views[layer]], rank, expert)
                if self.rank == rank:
                    transport.add_recv(self.spares[-1], source, expert)
                    incoming = item
                    if self.slots is not None:
                        target = self.buckets[self.slots[layer, self.rank]]
                    else:
                        for i in (donor, layer):
                            if i >= 0:
                                before[i] = [view[-1] for view in self.views[i]]
            if target is not None:
                self._copy_slot(self.spares[0], target)
            accepted = True
        except (ValueError, IndexError, RuntimeError) as exc:
            logger.warning("Cross-layer EPLB rejected transfer on rank %d: %s", self.rank, exc)
        if not self._agree(accepted):
            return None
        return _Staged(transport, table, changed, target, incoming, before)

    def _apply(self, move: ReplicaMove | PrimarySwap, *others: ReplicaMove | PrimarySwap) -> bool:
        staged = self._stage(move, *others)
        if staged is None:
            return False
        error = None
        try:
            staged.transport.execute()
            self._sync()
        except Exception as exc:
            error = exc
        return self._commit(staged, error)

    def _commit(self, staged: _Staged, transfer_error: BaseException | None) -> bool:
        # Both installation and online transfers must succeed on every rank
        # before any rank can reuse the transport or change a live slot.
        if not self._agree(transfer_error is None):
            raise RuntimeError("Cross-layer weight transfer failed") from transfer_error
        self._transport, table, changed, target, incoming, before = staged
        applied = False
        try:
            if target is not None:
                self._copy_slot(target, self.spares[-1])
            elif incoming is not None:
                if incoming.donor >= 0:
                    for view in self.views[incoming.donor]:
                        view[-1] = view[0]
                for view, weight in zip(self.views[incoming.layer], self.spares[-1]):
                    view[-1] = weight
            self._publish(table, changed)
            applied = True
        except (ValueError, RuntimeError) as exc:
            logger.warning("Cross-layer EPLB publication failed on rank %d: %s", self.rank, exc)
        if not self._agree(applied):
            if target is not None:
                self._copy_slot(target, self.spares[0])
            for i, saved in before.items():
                for view, prior in zip(self.views[i], saved):
                    view[-1] = prior
            self._publish(self.table, changed)
            dist.barrier(group=self.group)
            return False
        if incoming is not None and not self.graph:
            self.spares.pop()
            if incoming.donor >= 0:
                self.spares.append(before[incoming.donor])
        self.table = table
        self.generation += 1
        return True

    def rebalance(self, bins: torch.Tensor, sample_counts: np.ndarray | None = None) -> None:
        if self.pending is not None:
            return
        start = time.monotonic()
        proposal: list[ReplicaMove | PrimarySwap] | None = None
        with gpu_sync_allowed():
            if self.rank == 0:
                try:
                    counts = bins.sum(dim=0).cpu().numpy()
                    if self.allow_primary_migration and self._worker is not None:
                        if counts.shape != (len(self.table), self.base * self.table.shape[1]):
                            raise ValueError("Invalid cross-layer load shape")
                        updated, reference = _remember_window(self._reference, self.table, counts)
                        proposal = choose_batch(
                            self.table,
                            counts,
                            self.budget,
                            slots=self.slots,
                            allow_primary_migration=True,
                            reference=reference,
                        )
                        self._reference = updated
                    elif (self.table[:, :, -1] < 0).all() and not self.allow_primary_migration:
                        proposal = list(initial_moves(self.table, counts))
                    else:
                        move = choose_move(
                            self.table,
                            counts,
                            self.budget,
                            graph=self.graph,
                            allow_primary_migration=self.allow_primary_migration,
                        )
                        proposal = [move] if move is not None else []
                    if self.warmup is not None and not self.warmup.finished:
                        samples = bins.cpu().numpy() if self.warmup.z_score is not None else counts
                        self.warmup.observe(self.table, samples, sample_counts)
                except (ValueError, IndexError, FloatingPointError, TypeError) as exc:
                    # Peers still need a decision for this interval.
                    logger.warning("Skipping cross-layer EPLB update: %s", exc)
            moves = _bcast_rank0(proposal, self.group)
            if not moves:
                return
            if self._worker is None:
                committed = self._apply(*moves)
            else:
                staged = self._stage(*moves)
                if staged is not None:
                    if self._stream is not None:
                        self._stream.wait_stream(torch.accelerator.current_stream())
                    future = self._worker.submit(self._transfer, staged.transport)
                    self.pending = _InFlight(staged, future, moves, start, (time.monotonic() - start) * 1000)
                    return
                committed = False
        self._log_result(start, moves, committed)

    def poll(self, ready_group: Any) -> bool:
        from vllm_ascend.distributed.eplb.eplb_state import AscendEplbState

        pending = self.pending
        if pending is None:
            return False
        started = time.monotonic()
        pending.steps += 1
        with gpu_sync_allowed():
            if not AscendEplbState._poll_pipelined_readiness(pending, ready_group):
                pending.poll_ms += (time.monotonic() - started) * 1000
                return False
            # Only the foreground enters collectives or changes a live slot.
            committed = self._commit(pending.staged, pending.future.exception())
            self.pending = None
        if self.rank == 0:
            logger.info(
                "Cross-layer async generation=%d polls=%d submit_ms=%.2f transfer_ms=%.2f poll_ms=%.2f finish_ms=%.2f",
                self.generation,
                pending.steps,
                pending.submit_ms,
                pending.future.result(),
                pending.poll_ms,
                (time.monotonic() - started) * 1000,
            )
        self._log_result(pending.start, pending.moves, committed)
        return True

    def _log_result(self, start: float, moves: list[ReplicaMove | PrimarySwap], committed: bool) -> None:
        if self.rank == 0:
            elapsed_ms = (time.monotonic() - start) * 1000
            logger.info(
                "Cross-layer EPLB generation=%d committed=%s moves=%s elapsed_ms=%.2f",
                self.generation,
                committed,
                moves,
                elapsed_ms,
            )
