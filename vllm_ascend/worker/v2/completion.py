# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded asynchronous completion with explicit graph-buffer leases.

Opt-in building block for runners that copy graph outputs asynchronously on a
copy stream while the replay stream keeps running. A completion slot owns a
pinned host buffer, the source graph output and the lease on the graph bank it
was copied from. Releasing a slot is what allows the bank to be reused by the
next replay; a stale completion must never release the lease of a newer
generation.

The pool only tracks ownership and backpressure. The caller performs the device
copy, records the completion event for the lease's slot, and waits or polls it
before releasing the lease.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass


class CompletionPoolExhausted(RuntimeError):
    """Raised when all completion slots are in flight and the caller must back off."""


@dataclass(frozen=True, slots=True)
class CompletionLease:
    """Identity of one in-flight asynchronous completion."""

    slot: int
    bank_id: int
    generation: int


class BoundedCompletionPool:
    """Fixed-capacity pool of completion slots with generation-checked leases."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self._capacity = capacity
        self._lock = threading.Lock()
        self._next_generation = [0] * capacity
        self._owners: list[CompletionLease | None] = [None] * capacity
        self._free = list(range(capacity - 1, -1, -1))
        self._high_watermark = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def high_watermark(self) -> int:
        """Maximum number of slots that have been in flight at the same time."""
        return self._high_watermark

    def occupancy(self) -> int:
        """Number of slots currently leased."""
        with self._lock:
            return self._capacity - len(self._free)

    def acquire(self, bank_id: int) -> CompletionLease:
        """Reserve a slot for ``bank_id``.

        Raises:
            CompletionPoolExhausted: No slot is free; the caller must drain
                completed leases before submitting more work.
        """
        with self._lock:
            if not self._free:
                raise CompletionPoolExhausted(
                    f"all {self._capacity} completion slots are in flight; "
                    "drain completed leases before submitting more work"
                )
            slot = self._free.pop()
            self._next_generation[slot] += 1
            lease = CompletionLease(slot=slot, bank_id=bank_id, generation=self._next_generation[slot])
            self._owners[slot] = lease
            in_flight = self._capacity - len(self._free)
            if in_flight > self._high_watermark:
                self._high_watermark = in_flight
            return lease

    def release(self, lease: CompletionLease) -> bool:
        """Release ``lease`` if it still owns its slot.

        Returns ``True`` when the slot was released. Returns ``False`` for an
        already released or stale lease (its generation is older than the slot's
        current generation), so an expired completion cannot release the lease
        of a newer generation.
        """
        if lease.slot < 0 or lease.slot >= self._capacity:
            return False
        with self._lock:
            if self._owners[lease.slot] != lease:
                return False
            self._owners[lease.slot] = None
            self._free.append(lease.slot)
            return True
