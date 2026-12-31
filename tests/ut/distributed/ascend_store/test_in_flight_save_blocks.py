# SPDX-License-Identifier: Apache-2.0
"""Save references shared by full-page and partial-boundary jobs."""

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from tests.ut.distributed.ascend_store.cache_config_helpers import make_save_manager
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.in_flight_save_blocks import (
    InFlightSaveBlockTracker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendStoreKVConnectorWorkerMetadata,
    BoundaryPut,
    ReqMeta,
)


def _assert_freed_once(manager, expected):
    manager.free_block_ids.assert_called_once()
    actual = manager.free_block_ids.call_args.args[0]
    assert list(actual) == expected


def test_duplicate_boundary_sources_take_one_reference():
    tracker = InFlightSaveBlockTracker(2)
    manager = make_save_manager(0, 0)
    meta = ReqMeta(
        "r",
        token_len_chunk=48,
        block_ids_by_group=[[0, 1, 2], [3, 4]],
        can_save=True,
        boundary_puts=[BoundaryPut(0, 2, 48), BoundaryPut(1, 5, 48), BoundaryPut(0, 2, 48)],
    )
    tracker.retain(meta, manager)
    assert tracker.sending_blocks == {meta.event_id: [(0, 2), (1, 5)]}
    manager.touch_block_ids.assert_called_once_with([2, 5])
    tracker.retain(meta, manager)
    assert manager.touch_block_ids.call_count == 1
    tracker.complete({meta.event_id: 1}, manager)
    manager.free_block_ids.assert_not_called()
    assert tracker.has_pending_work()
    tracker.complete({meta.event_id: 1}, manager)
    _assert_freed_once(manager, [5, 2])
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
    manager = make_save_manager(0, 0)
    meta = ReqMeta(
        "r",
        token_len_chunk=token_len_chunk,
        can_save=True,
        block_ids_by_group=[[1, 2], [3, 4]],
        boundary_puts=boundary_puts,
    )
    tracker.retain(meta, manager)
    manager.touch_block_ids.assert_called_once_with(expected_sources)
    tracker.complete({meta.event_id: 1}, manager)
    _assert_freed_once(manager, expected_sources[::-1])
    assert not tracker.has_pending_work()


def test_normal_save_without_boundary_puts_does_not_pin_ordinary_tables():
    tracker = InFlightSaveBlockTracker(1)
    manager = make_save_manager(0, 0)
    meta = ReqMeta("r", token_len_chunk=16, can_save=True, block_ids_by_group=[[0, 1, 2], [3, 4]])
    tracker.retain(meta, manager)
    manager.touch_block_ids.assert_not_called()
    assert meta.event_id is None
    assert not tracker.has_pending_work()


@pytest.mark.parametrize(("tokens", "expected"), [(0, [2, 5]), (48, [2, 5, 1])])
def test_boundary_and_swa_sources_share_one_event(tokens, expected):
    tracker = InFlightSaveBlockTracker(2, swa_group_ids={0})
    manager = make_save_manager(0, 0)
    meta = ReqMeta(
        "r",
        token_len_chunk=tokens,
        can_save=True,
        block_ids_by_group=[[0, 1, 2], [3, 4]],
        boundary_puts=[BoundaryPut(0, 2, 48), BoundaryPut(1, 5, 48)],
    )
    tracker.retain(meta, manager)
    tracker.retain(meta, manager)
    sources = [(0, 2), (1, 5)] + ([(0, 1)] if tokens else [])
    assert tracker.sending_blocks[meta.event_id] == sources
    manager.touch_block_ids.assert_called_once_with(expected)
    tracker.complete({meta.event_id: 1}, manager)
    manager.free_block_ids.assert_not_called()
    tracker.complete({meta.event_id: 1}, manager)
    _assert_freed_once(manager, expected[::-1])


def test_shared_device_block_keeps_both_sources_but_takes_one_pin():
    tracker = InFlightSaveBlockTracker(1)
    manager = make_save_manager(0, 0, 1)
    meta = ReqMeta("r", can_save=True, boundary_puts=[BoundaryPut(0, 3, 16), BoundaryPut(1, 3, 16)])

    tracker.retain(meta, manager)

    assert tracker.sending_blocks == {meta.event_id: [(0, 3), (1, 3)]}
    manager.touch_block_ids.assert_called_once_with([3])
    tracker.complete({meta.event_id: 1}, manager)
    _assert_freed_once(manager, [3])


@pytest.mark.parametrize(("group_id", "error"), [(1, NotImplementedError), (-1, ValueError), (2, ValueError)])
def test_invalid_or_non_device_source_cannot_partially_pin(group_id, error):
    tracker = InFlightSaveBlockTracker(1)
    manager = make_save_manager(0, 1)
    meta = ReqMeta("r", can_save=True, boundary_puts=[BoundaryPut(0, 3, 16), BoundaryPut(group_id, 3, 16)])

    with pytest.raises(error):
        tracker.retain(meta, manager)

    manager.touch_block_ids.assert_not_called()
    assert meta.event_id is None
    assert not tracker.has_tracked_blocks()


def test_out_of_order_completion_does_not_release_another_job():
    tracker = InFlightSaveBlockTracker(1)
    manager = make_save_manager(0, 0)
    first = ReqMeta("r", can_save=True, boundary_puts=[BoundaryPut(0, 1, 16)])
    second = ReqMeta("r", can_save=True, boundary_puts=[BoundaryPut(0, 2, 32)])
    tracker.retain(first, manager)
    tracker.retain(second, manager)
    tracker.complete({second.event_id: 1}, manager)
    assert tracker.sending_blocks == {first.event_id: [(0, 1)]}
    tracker.complete({first.event_id: 1}, manager)
    assert not tracker.has_tracked_blocks()


def test_aggregated_worker_counts_release_source():
    tracker = InFlightSaveBlockTracker(2)
    manager = make_save_manager(0, 0)
    meta = ReqMeta("r", can_save=True, boundary_puts=[BoundaryPut(0, 1, 16)])
    tracker.retain(meta, manager)
    first = AscendStoreKVConnectorWorkerMetadata({meta.event_id: 1})
    second = AscendStoreKVConnectorWorkerMetadata({meta.event_id: 1})

    completed = first.aggregate(second)

    assert completed.completed_events == {meta.event_id: 2}
    tracker.complete(completed.completed_events, manager)
    _assert_freed_once(manager, [1])
    assert not tracker.has_pending_work()


def test_late_completion_does_not_release_twice():
    tracker = InFlightSaveBlockTracker(1)
    manager = make_save_manager(0, 0)

    meta = ReqMeta(
        "r",
        can_save=True,
        boundary_puts=[BoundaryPut(0, 2, 16)],
    )

    tracker.retain(meta, manager)

    tracker.complete({meta.event_id: 1}, manager)
    tracker.complete({meta.event_id: 1}, manager)

    _assert_freed_once(manager, [2])
    assert not tracker.has_tracked_blocks()


def test_failed_release_keeps_save_tracked():
    tracker = InFlightSaveBlockTracker(1)
    manager = make_save_manager(0)
    meta = ReqMeta(
        "r", token_len_chunk=0, block_ids_by_group=[[2]], can_save=True, boundary_puts=[BoundaryPut(0, 2, 16)]
    )
    tracker.retain(meta, manager)
    manager.free_block_ids.side_effect = RuntimeError("release failed")

    with pytest.raises(RuntimeError, match="release failed"):
        tracker.complete({meta.event_id: 1}, manager)

    assert tracker.has_pending_work()
    assert tracker.sending_blocks == {meta.event_id: [(0, 2)]}
