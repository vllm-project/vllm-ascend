# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnectorScheduler,
    HiSparseConnectorWorkerMetadata,
)
from vllm.v1.hisparse.coordinator import HiSparseCoordinator
from vllm.v1.outputs import KVConnectorOutput

import vllm_ascend.patch.platform.patch_hisparse_restore as patch
from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(
    not vllm_version_is("0.34.0"),
    reason="the HiSparse restore patch is only installed on vLLM v0.34.0",
)

_BLOCK_SIZE = 16


class _State:
    def __init__(self):
        self.valid_pages: set[int] = set()
        self.ready_prefix_pages = 0
        self.copies_recorded_blocks = 0
        self.pending_pages: dict[int, int] = {}


def _make_coordinator(*, resident: bool = True):
    coordinator = object.__new__(HiSparseCoordinator)
    coordinator._pending_imports = {}
    coordinator.resident_managers = [SimpleNamespace(block_size=_BLOCK_SIZE)] if resident else []
    states: dict[str, _State] = {}
    coordinator._get_request_state = lambda request_id: states.setdefault(request_id, _State())
    plan_calls: list[tuple[str, int, bool]] = []
    publish_calls: list[str] = []

    def _plan_page_transfer(request_id: str, page_idx: int, *, restore: bool = False) -> bool:
        plan_calls.append((request_id, page_idx, restore))
        return True

    coordinator._plan_page_transfer = _plan_page_transfer
    coordinator._publish_host_blocks_if_ready = lambda request_id: (publish_calls.append(request_id))
    return coordinator, states, plan_calls, publish_calls


def test_cancelled_import_publishes_host_prefix_without_restore():
    coordinator, states, plan_calls, publish_calls = _make_coordinator()
    coordinator._pending_imports["req"] = 2 * _BLOCK_SIZE

    coordinator.finish_host_import("req", failed=False, restore=False)

    state = states["req"]
    assert state.valid_pages == {0, 1}
    assert state.ready_prefix_pages == 2
    assert state.copies_recorded_blocks == 2
    assert plan_calls == []
    assert publish_calls == ["req"]


def test_active_import_still_plans_the_last_page_restore():
    coordinator, states, plan_calls, publish_calls = _make_coordinator()
    coordinator._pending_imports["req"] = 2 * _BLOCK_SIZE

    coordinator.finish_host_import("req", failed=False)

    state = states["req"]
    assert state.valid_pages == {0, 1}
    assert state.ready_prefix_pages == 2
    assert state.copies_recorded_blocks == 0
    assert plan_calls == [("req", 1, True)]
    assert publish_calls == ["req"]


def test_cancelled_import_with_zero_tokens_does_not_plan():
    coordinator, states, plan_calls, publish_calls = _make_coordinator()
    coordinator._pending_imports["req"] = 0

    coordinator.finish_host_import("req", failed=False, restore=False)

    state = states["req"]
    assert state.valid_pages == set()
    assert state.ready_prefix_pages == 0
    assert state.copies_recorded_blocks == 0
    assert plan_calls == []
    assert publish_calls == ["req"]


def test_failed_import_does_not_complete():
    coordinator, states, plan_calls, publish_calls = _make_coordinator()
    coordinator._pending_imports["req"] = 2 * _BLOCK_SIZE

    coordinator.finish_host_import("req", failed=True, restore=False)

    assert "req" not in coordinator._pending_imports
    assert states == {}
    assert plan_calls == []
    assert publish_calls == []


def test_no_resident_managers_returns_before_publication():
    coordinator, states, plan_calls, publish_calls = _make_coordinator(resident=False)
    coordinator._pending_imports["req"] = 2 * _BLOCK_SIZE

    coordinator.finish_host_import("req", failed=False, restore=False)

    assert states == {}
    assert plan_calls == []
    assert publish_calls == []


def test_update_connector_output_derives_restore_from_live_requests():
    scheduler = object.__new__(HiSparseConnectorScheduler)
    scheduler.requests = {"active": object(), "failed-active": object()}
    finish_calls: list[tuple[str, bool, bool]] = []
    scheduler.coordinator = SimpleNamespace(
        finish_host_import=lambda request_id, *, failed, restore: finish_calls.append((request_id, failed, restore))
    )

    output = KVConnectorOutput(
        finished_recving={"active", "cancelled", "failed-active"},
        failed_recving={"failed-active"},
    )
    HiSparseConnectorScheduler.update_connector_output(scheduler, output)

    assert sorted(finish_calls) == [
        ("active", False, True),
        ("cancelled", False, False),
        ("failed-active", True, True),
    ]


def test_update_connector_output_forwards_worker_metadata():
    scheduler = object.__new__(HiSparseConnectorScheduler)
    scheduler.requests = {}
    release_calls: list[tuple[int, ...]] = []
    spill_calls: list[tuple[dict[int, int], dict[int, int]]] = []
    scheduler.coordinator = SimpleNamespace(
        release_completed_host_copies=lambda dst_ids: release_calls.append(dst_ids),
        update_spills=lambda enqueued, completed: spill_calls.append((enqueued, completed)),
    )
    metadata = HiSparseConnectorWorkerMetadata(
        enqueued_transfer_counts={3: 2},
        completed_transfer_counts={3: 1},
        completed_host_copy_dst_ids=(7,),
    )

    output = KVConnectorOutput(kv_connector_worker_meta=metadata)
    HiSparseConnectorScheduler.update_connector_output(scheduler, output)

    assert release_calls == [(7,)]
    assert spill_calls == [({3: 2}, {3: 1})]


def test_patched_methods_are_marked():
    assert getattr(HiSparseCoordinator.finish_host_import, patch._PATCH_MARKER, False)
    assert getattr(HiSparseCoordinator.complete_host_import, patch._PATCH_MARKER, False)
    assert getattr(HiSparseConnectorScheduler.update_connector_output, patch._PATCH_MARKER, False)
