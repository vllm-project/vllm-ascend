# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import threading

import pytest

from vllm_ascend.worker.v2.completion import (
    BoundedCompletionPool,
    CompletionLease,
    CompletionPoolExhausted,
)


def test_capacity_and_backpressure():
    pool = BoundedCompletionPool(2)
    first = pool.acquire(bank_id=0)
    second = pool.acquire(bank_id=1)
    assert pool.occupancy() == 2
    assert pool.high_watermark == 2
    assert first.slot != second.slot
    with pytest.raises(CompletionPoolExhausted):
        pool.acquire(bank_id=0)

    assert pool.release(first)
    assert pool.occupancy() == 1
    third = pool.acquire(bank_id=0)
    # Slot reuse advances the generation so the old lease stays invalid.
    assert third.slot == first.slot
    assert third.generation == first.generation + 1


def test_stale_or_repeated_release_does_not_free_newer_generation():
    pool = BoundedCompletionPool(1)
    first = pool.acquire(bank_id=0)
    assert pool.release(first)
    second = pool.acquire(bank_id=0)
    assert second.slot == first.slot
    assert second.generation > first.generation

    # A delayed completion for the previous generation must not free the slot
    # now owned by the newer generation.
    assert not pool.release(first)
    assert pool.occupancy() == 1
    assert pool.release(second)
    assert not pool.release(second)
    assert pool.occupancy() == 0


def test_invalid_lease_and_capacity_validation():
    with pytest.raises(ValueError, match="capacity must be positive"):
        BoundedCompletionPool(0)
    pool = BoundedCompletionPool(1)
    lease = pool.acquire(bank_id=7)
    assert not pool.release(CompletionLease(slot=5, bank_id=7, generation=lease.generation))
    assert not pool.release(CompletionLease(slot=lease.slot, bank_id=7, generation=lease.generation + 1))
    assert pool.occupancy() == 1


def test_concurrent_acquire_never_exceeds_capacity():
    pool = BoundedCompletionPool(4)
    leases: list[CompletionLease] = []
    lock = threading.Lock()

    def worker():
        while True:
            try:
                lease = pool.acquire(bank_id=0)
            except CompletionPoolExhausted:
                return
            with lock:
                leases.append(lease)

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(leases) == 4
    assert len({lease.slot for lease in leases}) == 4
    assert pool.occupancy() == 4
    assert pool.high_watermark == 4
