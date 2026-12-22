# SPDX-License-Identifier: Apache-2.0
"""EP16 control fields for one real, ordered CPU DP exchange per step.

Each rank writes its own column and resolves the identical gathered matrix.
No rank may skip the exchange, including an idle rank. Recreate Consensus
after draining and revalidating a rebuilt group or graph registry.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

SIZE = 16
VERSION = 1
_BITS = {20: 1, 24: 2, 28: 4}
_ALL = (1 << SIZE) - 1


class ProtocolError(RuntimeError):
    """Stop the replica group. A unilateral retry or graph fallback is unsafe."""


def core_mask(cores: Iterable[int]) -> int:
    mask = 0
    for core in cores:
        if core not in _BITS:
            raise ValueError(f"unsupported MegaMoE core count: {core}")
        mask |= _BITS[core]
    return mask


def validate_startup(dp_ranks: Sequence[int], ep_ranks: Sequence[int], manifests: Sequence) -> None:
    """Compare ordered global ranks and gathered, address-independent manifests."""
    if len(set(dp_ranks)) != SIZE or len(dp_ranks) != SIZE or tuple(dp_ranks) != tuple(ep_ranks):
        raise ProtocolError("EP16 requires identical DP and EP group membership and order")
    if len(manifests) != SIZE or not manifests[0] or any(m != manifests[0] for m in manifests[1:]):
        raise ProtocolError("EP16 configuration or graph registry mismatch")


def eligible_batch(
    *,
    requests: int,
    rows: int,
    drafts: Sequence[int],
    pure_decode: bool,
    graph_ready: bool,
    dummy: bool = False,
    skip_drafts: bool = False,
    compressed: bool = False,
    lora: bool = False,
    overlap: bool = False,
) -> bool:
    """Use unpadded counts and *valid* drafts per request, excluding -1 slots."""
    return bool(
        pure_decode
        and graph_ready
        and not (dummy or skip_drafts or compressed or lora or overlap)
        and requests == 64
        and rows == 256
        and len(drafts) == 64
        and all(n == 3 for n in drafts)
    )


class _Column(NamedTuple):
    version: int
    rank: int
    group_epoch: int
    graph_epoch: int
    step_id: int
    policy_epoch: int
    cores: int
    observed: int
    pending: int
    due: int
    holding: int
    graph_id: int
    mapping_epoch: int
    eligible: int
    ready: int
    completed: int
    proposal: int
    apply_at: int
    cancel: int
    ack: int
    hold: int


WIDTH = len(_Column._fields)


@dataclass(frozen=True)
class Plan:
    step_id: int
    policy_epoch: int
    graph_id: int
    cores: int  # 0 selects the unchanged native path
    eligible: bool
    reason: str
    ready_mask: int
    completed: int
    applied: bool
    pending_cores: int
    apply_at: int
    ack_mask: int


class Consensus:
    width = WIDTH

    def __init__(
        self, rank: int, initial_cores: int = 20, *, group_epoch: int = 1, graph_epoch: int = 1, lead_steps: int = 2
    ):
        if rank not in range(SIZE) or initial_cores not in _BITS or lead_steps < 2:
            raise ValueError("invalid EP16 rank, initial cores or commit lead")
        self.rank = rank
        self.group_epoch = group_epoch
        self.graph_epoch = graph_epoch
        self.lead_steps = lead_steps
        self.step_id = self.policy_epoch = self.completed = 0
        self._watermarks = [0] * SIZE
        self.cores = initial_cores
        self._last_execution = 0
        self._mapping = None
        self._graph = None
        self._ready = core_mask(_BITS)
        self._clear_pending()

    def _clear_pending(self):
        self.pending_cores = self.apply_at = 0
        self._holding = False

    def encode_local(
        self,
        eligible: bool,
        ready_mask: int,
        *,
        graph_id: int = 1,
        mapping_epoch: int = 0,
        completed: int = 0,
        proposal: int | None = None,
        cancel: bool = False,
        ack: bool = True,
        observed_cores: int | None = None,
        hold: bool = False,
    ) -> list[int]:
        """Only rank zero proposes. observed_cores reports the *previous* step.

        ready_mask describes the registered variants independently of batch
        shape. ack includes the local buffer and graph lifetime check.
        """
        step = self.step_id + 1
        observed = self._last_execution if observed_cores is None else observed_cores
        can_ack = (
            ack
            and eligible
            and not cancel
            and self.pending_cores
            and step <= self.apply_at
            and self._mapping == mapping_epoch
            and self._graph == graph_id
            and ready_mask & _BITS[self.pending_cores]
        )
        return list(
            _Column(
                VERSION,
                self.rank,
                self.group_epoch,
                self.graph_epoch,
                step,
                self.policy_epoch,
                self.cores,
                observed,
                self.pending_cores,
                self.apply_at,
                int(self._holding),
                graph_id,
                mapping_epoch,
                int(eligible),
                ready_mask,
                completed,
                proposal or 0,
                step + self.lead_steps if proposal else 0,
                int(cancel),
                int(bool(can_ack)),
                int(hold),
            )
        )

    def resolve_group(self, columns: Sequence[Sequence[int]]) -> Plan:
        """Resolve an ordered (16, WIDTH) list, once, before any graph replay."""
        if len(columns) != SIZE or any(len(c) != WIDTH for c in columns):
            raise ProtocolError("incomplete DP control exchange")
        cols = [_Column(*c) for c in columns]
        step = self.step_id + 1
        leader = cols[0]
        ready = self._ready
        ack_mask = 0
        for rank, c in enumerate(cols):
            if (
                c.version != VERSION
                or c.rank != rank
                or c.group_epoch != self.group_epoch
                or c.graph_epoch != self.graph_epoch
                or c.step_id != step
                or c.policy_epoch != self.policy_epoch
                or c.cores != self.cores
                or c.observed != self._last_execution
                or c.pending != self.pending_cores
                or c.due != self.apply_at
                or c.holding != self._holding
                or (rank and (c.proposal or c.apply_at))
                or c.proposal not in (0, 20, 24, 28)
                or c.ready & ~7
                or c.completed < 0
                or c.completed >= step
                or any(b not in (0, 1) for b in (c.ack, c.hold, c.cancel, c.eligible))
            ):
                raise ProtocolError(f"EP16 control mismatch at step {step}, rank {rank}: {c}")
            ready &= c.ready
            ack_mask |= c.ack << rank

        self.step_id = step
        # A fast rank can regress without changing the group minimum.
        stale = any(c.completed < self._watermarks[c.rank] for c in cols)
        if not stale:
            self._watermarks = [c.completed for c in cols]
            self.completed = min(self._watermarks)
        applied = False
        reason = ""
        native = False
        hold = any(c.hold for c in cols)
        if not all(c.eligible for c in cols):
            native, reason = True, "ineligible"
        elif leader.graph_id <= 0 or any(c.graph_id != leader.graph_id for c in cols):
            native, reason = True, "graph_mismatch"
        elif any(c.mapping_epoch != leader.mapping_epoch for c in cols):
            native, reason = True, "mapping_mismatch"
        elif self._graph is not None and leader.graph_id != self._graph:
            native, reason = True, "graph_changed"
        elif self._mapping is not None and leader.mapping_epoch != self._mapping:
            self._mapping = leader.mapping_epoch
            native, reason = True, "mapping_changed"
        else:
            self._graph, self._mapping = leader.graph_id, leader.mapping_epoch
            # A failed registered variant requires revalidation before reuse.
            self._ready = ready
            if not ready & _BITS[20]:
                native, reason = True, "safe_unavailable"
            elif stale or any(c.cancel for c in cols):
                reason = "watermark_regressed" if stale else "cancelled"
            elif not ready & _BITS[self.cores] and (self.pending_cores or leader.proposal) != 20:
                native, reason = True, "current_unavailable"
            elif self.pending_cores:
                if ack_mask != _ALL or not ready & _BITS[self.pending_cores]:
                    reason = "nack"
                elif step > self.apply_at:
                    reason = "late"
                elif step == self.apply_at:
                    self.cores = self.pending_cores
                    self.policy_epoch += 1
                    self._clear_pending()
                    applied = True
            elif leader.proposal and leader.proposal != self.cores:
                if leader.apply_at != step + self.lead_steps:
                    reason = "late"
                elif not ready & _BITS[leader.proposal]:
                    reason = "candidate_unavailable"
                else:
                    self.pending_cores, self.apply_at = leader.proposal, leader.apply_at
                    self._holding = hold

        if (self._holding or hold) and not applied:
            native = True
            reason = reason or "holding"
        if reason and reason != "holding":
            self._clear_pending()
        if not ready & _BITS[self.cores]:
            native = True
            reason = reason or "current_unavailable"
        self._last_execution = 0 if native else self.cores
        return Plan(
            step,
            self.policy_epoch,
            0 if native else leader.graph_id,
            self._last_execution,
            not native,
            reason,
            ready,
            self.completed,
            applied,
            self.pending_cores,
            self.apply_at,
            ack_mask,
        )
