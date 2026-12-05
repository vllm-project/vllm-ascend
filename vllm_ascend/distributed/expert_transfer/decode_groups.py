# SPDX-License-Identifier: Apache-2.0
"""Host planning for contiguous MoE token groups with known future routes."""

from __future__ import annotations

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


def group_ends(rows: list[list[int]], capacity: int) -> list[int]:
    ends = []
    current: set[int] = set()
    for index, row in enumerate(rows):
        if len(current.union(row)) > capacity:
            ends.append(index)
            current.clear()
        current.update(row)
    return [*ends, len(rows)]


def plan_transfers(
    resident: tuple[int, ...], groups: list[set[int]], policy: LRCExpertCachePolicy | None
) -> list[ResidentTransfer]:
    """Protect the current group. Evict farthest-next-use experts, breaking ties with LRC."""
    uses: dict[int, list[int]] = {}
    for index in reversed(range(len(groups))):
        for expert in groups[index]:
            uses.setdefault(expert, []).append(index)

    slots = list(resident)
    plans = []
    for required in groups:
        for expert in required:
            uses[expert].pop()
        missing = sorted(required.difference(slots))
        if len(required) > len(slots):
            raise ValueError("expert group exceeds resident slot capacity")
        victims: list[int] = []
        if missing:
            by_next_use: dict[int, dict[int, int]] = {}
            for slot, expert in enumerate(slots):
                if expert not in required:
                    future = uses.get(expert)
                    next_use = future[-1] if future else len(groups)
                    by_next_use.setdefault(next_use, {})[slot] = expert
            for next_use in sorted(by_next_use, reverse=True):
                remaining = len(missing) - len(victims)
                candidates = by_next_use[next_use]
                if len(candidates) <= remaining:
                    victims.extend(candidates)
                elif policy is None:
                    victims.extend(list(candidates)[:remaining])
                else:
                    chosen = policy.choose_victims(0, candidates, set(), remaining)
                    by_expert = {expert: slot for slot, expert in candidates.items()}
                    victims.extend(by_expert[expert] for expert in chosen)
                if len(victims) == len(missing):
                    break
        loads = tuple(zip(missing, victims, strict=True))
        for expert, slot in loads:
            slots[slot] = expert
        plans.append(ResidentTransfer(tuple(slots), loads))
    return plans
