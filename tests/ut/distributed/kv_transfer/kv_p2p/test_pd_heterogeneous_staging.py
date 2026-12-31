# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the heterogeneous staging pool."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.staging import (
    STAGING_ROW_BYTES,
    StagingPool,
    allocate_staging,
)


class _FakeEvent:
    def __init__(self) -> None:
        self.records = 0
        self.synced = 0
        self.completed = False

    def record(self, stream) -> None:
        self.records += 1
        self.completed = False

    def query(self) -> bool:
        return self.completed

    def synchronize(self) -> None:
        self.synced += 1
        self.completed = True


class _FakeStream:
    def __init__(self) -> None:
        self.synced = 0

    def synchronize(self) -> None:
        self.synced += 1


@pytest.fixture
def current_stream(monkeypatch):
    stream = _FakeStream()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(Stream=_FakeStream, Event=_FakeEvent, current_stream=lambda: stream),
        raising=False,
    )
    return stream


def _buffers(count: int, rows: int = 2) -> list[torch.Tensor]:
    return [torch.zeros(rows * STAGING_ROW_BYTES, dtype=torch.uint8) for _ in range(count)]


def test_allocate_staging_aligns_and_splits_the_pool():
    allocation = allocate_staging(torch.device("cpu"), 2 * STAGING_ROW_BYTES, 3)
    assert [buffer.numel() for buffer in allocation.buffers] == [2 * STAGING_ROW_BYTES] * 3
    assert allocation.registered_size_bytes == 6 * STAGING_ROW_BYTES
    assert allocation.registered_base_addr % (2 * 1024 * 1024) == 0


def test_allocate_staging_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        allocate_staging(torch.device("cpu"), 0, 1)


def test_pool_rejects_a_buffer_that_cannot_hold_one_batch():
    with pytest.raises(ValueError):
        StagingPool([torch.zeros(8, dtype=torch.uint8)], max_rows=1)


def test_single_buffer_release_waits_on_the_current_stream(current_stream):
    pool = StagingPool(_buffers(1), max_rows=2)
    state = pool.acquire()
    assert pool.release(state, writeback_submitted=True) is None
    assert current_stream.synced == 1
    assert pool.acquire() is state


def test_multi_buffer_prefers_a_ready_buffer_and_waits_when_all_are_busy(current_stream):
    pool = StagingPool(_buffers(2), max_rows=2)
    first = pool.acquire()
    second = pool.acquire()
    assert first is not second

    busy_event = pool.release(first, writeback_submitted=True)
    assert busy_event is first.event
    assert pool.release(second, writeback_submitted=False) is None

    assert pool.acquire() is second
    waited = pool.acquire()
    assert waited is first
    assert busy_event.synced == 1


def test_discard_quarantines_a_failed_buffer(current_stream):
    pool = StagingPool(_buffers(1), max_rows=2)
    pool.discard(pool.acquire())
    with pytest.raises(RuntimeError):
        pool.acquire()


def test_wait_only_blocks_on_incomplete_events(current_stream):
    pool = StagingPool(_buffers(2), max_rows=2)
    done = _FakeEvent()
    done.completed = True
    pending = _FakeEvent()
    pool.wait({id(done): done, id(pending): pending})
    assert done.synced == 0
    assert pending.synced == 1
