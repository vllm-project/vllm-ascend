# SPDX-License-Identifier: Apache-2.0
"""Save references shared by full-page and partial-boundary jobs."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.v1.core.block_pool import BlockPool

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.in_flight_save_blocks import (
    InFlightSaveBlockTracker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendStoreKVConnectorWorkerMetadata,
    BoundaryPut,
    ReqMeta,
)


def _pool():
    return SimpleNamespace(blocks=list(range(20)), touch=Mock(), free_blocks=Mock())


def test_duplicate_boundary_sources_take_one_reference():
    tracker = InFlightSaveBlockTracker(2)
    pool = _pool()
    meta = ReqMeta(
        "r",
        token_len_chunk=48,
        block_ids_by_group=[[0, 1, 2], [3, 4]],
        can_save=True,
        boundary_puts=[BoundaryPut(0, 2, 48), BoundaryPut(1, 5, 48), BoundaryPut(0, 2, 48)],
    )
    tracker.retain(meta, pool)
    pool.touch.assert_called_once_with([2, 5])
    tracker.retain(meta, pool)
    assert pool.touch.call_count == 1
    tracker.complete({meta.event_id: 1}, pool)
    pool.free_blocks.assert_not_called()
    assert tracker.has_pending_work()
    tracker.complete({meta.event_id: 1}, pool)
    pool.free_blocks.assert_called_once_with([5, 2])
    assert not tracker.has_pending_work()


@pytest.mark.parametrize(
    "token_len_chunk, boundary_puts, expected_sources",
    [
        pytest.param(0, [BoundaryPut(0, 2, 16), BoundaryPut(1, 5, 16)], [2, 5], id="boundary-only"),
        pytest.param(16, [BoundaryPut(1, 5, 16)], [5], id="full-page-with-mamba-checkpoint"),
    ],
)
def test_save_pins_only_exact_boundary_sources(token_len_chunk, boundary_puts, expected_sources):
    tracker = InFlightSaveBlockTracker(1)
    pool = _pool()
    meta = ReqMeta(
        "r",
        token_len_chunk=token_len_chunk,
        can_save=True,
        block_ids_by_group=[[1, 2], [3, 4]],
        boundary_puts=boundary_puts,
    )
    tracker.retain(meta, pool)
    pool.touch.assert_called_once_with(expected_sources)
    tracker.complete({meta.event_id: 1}, pool)
    pool.free_blocks.assert_called_once_with(expected_sources[::-1])
    assert not tracker.has_pending_work()


def test_normal_save_without_boundary_puts_does_not_pin_ordinary_tables():
    tracker = InFlightSaveBlockTracker(1)
    pool = _pool()
    meta = ReqMeta("r", token_len_chunk=16, can_save=True, block_ids_by_group=[[0, 1, 2], [3, 4]])
    tracker.retain(meta, pool)
    pool.touch.assert_not_called()
    assert meta.event_id is None
    assert not tracker.has_pending_work()


@pytest.mark.parametrize(("tokens", "expected"), [(0, [2, 5]), (48, [2, 5, 1])])
def test_boundary_and_swa_sources_share_one_event(tokens, expected):
    tracker = InFlightSaveBlockTracker(2, swa_group_ids={0})
    pool = _pool()
    meta = ReqMeta(
        "r",
        token_len_chunk=tokens,
        can_save=True,
        block_ids_by_group=[[0, 1, 2], [3, 4]],
        boundary_puts=[BoundaryPut(0, 2, 48), BoundaryPut(1, 5, 48)],
    )
    tracker.retain(meta, pool)
    tracker.retain(meta, pool)
    pool.touch.assert_called_once_with(expected)
    tracker.complete({meta.event_id: 1}, pool)
    pool.free_blocks.assert_not_called()
    tracker.complete({meta.event_id: 1}, pool)
    pool.free_blocks.assert_called_once_with(expected[::-1])


def test_out_of_order_completion_does_not_release_another_job():
    tracker = InFlightSaveBlockTracker(1)
    pool = _pool()
    first = ReqMeta("r", can_save=True, boundary_puts=[BoundaryPut(0, 1, 16)])
    second = ReqMeta("r", can_save=True, boundary_puts=[BoundaryPut(0, 2, 32)])
    tracker.retain(first, pool)
    tracker.retain(second, pool)
    tracker.complete({second.event_id: 1}, pool)
    assert tracker.sending_blocks == {first.event_id: [1]}
    tracker.complete({first.event_id: 1}, pool)
    assert not tracker.has_tracked_blocks()


def test_aggregated_worker_counts_release_source():
    tracker = InFlightSaveBlockTracker(2)
    pool = _pool()
    meta = ReqMeta("r", can_save=True, boundary_puts=[BoundaryPut(0, 1, 16)])
    tracker.retain(meta, pool)
    first = AscendStoreKVConnectorWorkerMetadata({meta.event_id: 1})
    second = AscendStoreKVConnectorWorkerMetadata({meta.event_id: 1})

    completed = first.aggregate(second)

    assert completed.completed_events == {meta.event_id: 2}
    tracker.complete(completed.completed_events, pool)
    pool.free_blocks.assert_called_once_with([1])
    assert not tracker.has_pending_work()


@pytest.mark.parametrize("copies", [1, 2, 4])
@pytest.mark.parametrize("workers", [1, 2, 4])
def test_bulk_save_reclaims_real_pool_references_after_block_reuse(copies, workers):
    """Repeated sources must not strand blocks after request teardown (#18030)."""
    pool = BlockPool(num_gpu_blocks=5, enable_caching=False, hash_block_size=16)
    initial_free = pool.get_num_free_blocks()
    tracker = InFlightSaveBlockTracker(workers, swa_group_ids={1})
    previous_ids = None

    for _ in range(3):
        # Exhaust the pool so the next iteration must recycle physical IDs.
        blocks = pool.get_new_blocks(initial_free)
        ids = [block.block_id for block in blocks]
        if previous_ids is not None:
            assert set(ids) == previous_ids
        previous_ids = set(ids)
        first = ReqMeta(
            "r",
            token_len_chunk=16,
            can_save=True,
            block_ids_by_group=[[], [0, ids[0], ids[1], ids[0]]],
            boundary_puts=[BoundaryPut(0, ids[0], 16)] * copies,
        )
        second = ReqMeta(
            "r",
            can_save=True,
            boundary_puts=[BoundaryPut(0, ids[0], 32), BoundaryPut(0, ids[2], 32)] * copies,
        )
        tracker.retain(first, pool)
        tracker.retain(first, pool)  # Finish-time metadata may be emitted again.
        tracker.retain(second, pool)
        assert [block.ref_cnt for block in blocks] == [3, 2, 2, 1]
        assert pool.null_block.ref_cnt == 0

        # Completion must use the retained snapshot, even if tables are reused.
        first.block_ids_by_group[1][:] = [ids[3]]
        pool.free_blocks(blocks)
        assert pool.get_num_free_blocks() == 1
        for worker in range(workers):
            tracker.complete({second.event_id: 1}, pool)
            if worker + 1 < workers:
                assert blocks[2].ref_cnt == 1
                assert pool.get_num_free_blocks() == 1
        assert [block.ref_cnt for block in blocks] == [1, 1, 0, 0]
        assert pool.get_num_free_blocks() == 2
        for worker in range(workers):
            tracker.complete({first.event_id: 1}, pool)
            if worker + 1 < workers:
                assert pool.get_num_free_blocks() == 2
        assert all(block.ref_cnt == 0 for block in blocks)
        assert pool.get_num_free_blocks() == initial_free
        assert not tracker.has_tracked_blocks()

        # A late report cannot release an already completed save a second time.
        tracker.complete({second.event_id: workers}, pool)
        assert pool.get_num_free_blocks() == initial_free
        assert all(block.ref_cnt == 0 for block in blocks)
