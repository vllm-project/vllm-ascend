# SPDX-License-Identifier: Apache-2.0
"""Host planning for contiguous MoE token groups with known future routes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .lrc_policy import LRCExpertCachePolicy


@dataclass(frozen=True)
class ResidentTransfer:
    slots: tuple[int, ...]
    loads: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class DecodeSplitPlan:
    ends: list[int]
    transfers: list[ResidentTransfer]


# Limit extra MoE launches even when a long split saves a few expert copies.
_MAX_EAGER_GROUPS = 4


# The MXFP grouped matmul tensor-list interface accepts at most 128 experts.
MAX_LIST_EXPERTS = 128


def plan_borrow(
    resident: tuple[int, ...], selected: set[int], *, lrc: LRCExpertCachePolicy | None = None
) -> tuple[ResidentTransfer, tuple[tuple[int, int], ...]]:
    """Keep hits, replace every unused slot, then fill the shared scratch prefix."""
    slots = list(resident)
    missing = sorted(selected.difference(resident))
    free = [i for i, expert in enumerate(resident) if expert not in selected]
    if lrc is not None and 0 < len(free) < len(missing):
        # Stable ties prefer lower IDs. Restore address order within each batch.
        missing.sort(key=lambda expert: lrc.hotness(0, expert), reverse=True)
        missing = sorted(missing[: len(free)]) + sorted(missing[len(free) :])
    fill = tuple(zip(missing[: len(free)], free, strict=True))
    for expert, slot in fill:
        slots[slot] = expert
    extra = tuple((expert, i) for i, expert in enumerate(missing[len(free) :]))
    return ResidentTransfer(tuple(slots), fill), extra


def plan_eager_split(
    rows: list[list[int]], resident: tuple[int, ...], policy: LRCExpertCachePolicy, budget: int
) -> DecodeSplitPlan | None:
    """Greedy longest prefixes minimize contiguous passes, not necessarily H2D."""
    ends: list[int] = []
    groups: list[set[int]] = [set()]
    for index, row in enumerate(rows):
        if len(groups[-1].union(row)) > len(resident):
            if len(groups) == _MAX_EAGER_GROUPS:
                return None
            ends.append(index)
            groups.append(set())
        groups[-1].update(row)

    transfers = []
    for transfer in plan_transfers(resident, groups, policy):
        budget -= len(transfer.loads)
        if budget <= 0:
            return None
        transfers.append(transfer)
    return DecodeSplitPlan([*ends, len(rows)], transfers)


def plan_transfers(
    resident: tuple[int, ...], groups: list[set[int]], policy: LRCExpertCachePolicy
) -> Iterator[ResidentTransfer]:
    """Protect nearer uses first. LRC breaks ties without advancing its history."""
    slots = list(resident)
    for index, required in enumerate(groups):
        missing = sorted(required.difference(slots))
        victims: list[int] = []
        if missing:
            # At most three future groups. Experts absent from all of them go first.
            next_use = {expert: i for i in reversed(range(index + 1, len(groups))) for expert in groups[i]}
            candidates: dict[int, dict[int, int]] = {}
            for slot, expert in enumerate(slots):
                if expert not in required:
                    candidates.setdefault(next_use.get(expert, len(groups)), {})[slot] = expert
            for distance in sorted(candidates, reverse=True):
                tied = candidates[distance]
                remaining = len(missing) - len(victims)
                if len(tied) <= remaining:
                    victims.extend(tied)
                else:
                    by_expert = {expert: slot for slot, expert in tied.items()}
                    victims.extend(by_expert[e] for e in policy.choose_victims(0, tied, set(), remaining))
                if len(victims) == len(missing):
                    break
        loads = tuple(zip(missing, victims, strict=True))
        for expert, slot in loads:
            slots[slot] = expert
        yield ResidentTransfer(tuple(slots), loads)
