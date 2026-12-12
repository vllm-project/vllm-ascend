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

import vllm_ascend.patch.platform  # noqa: F401
from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(
    not vllm_version_is("0.34.0"),
    reason="the HiSparse restore patch is only installed on vLLM v0.34.0",
)

_BLOCK_SIZE = 16


class _Block:
    def __init__(self, block_id: int, block_hash: bytes | None = None):
        self.block_id = block_id
        self.block_hash = block_hash
        self.is_null = False


class _Pool:
    def touch(self, blocks: list[_Block]) -> None:
        del blocks


class _HostManager:
    block_size = _BLOCK_SIZE

    def __init__(self, blocks: list[_Block]):
        self.req_to_blocks = {"req": blocks}
        self.block_pool = _Pool()
        self.publish_calls: list[tuple[str, int]] = []

    def publish_blocks(
        self,
        request,
        num_tokens: int,
        *,
        retention_interval,
        replay_boundaries,
    ) -> None:
        del retention_interval, replay_boundaries
        self.publish_calls.append((request.request_id, num_tokens))


class _ResidentManager:
    block_size = _BLOCK_SIZE

    def __init__(self, blocks: list[_Block]):
        self.req_to_blocks = {"req": blocks}
        self.block_pool = _Pool()

    def get_resident_page(self, request_id: str, page_idx: int) -> _Block | None:
        blocks = self.req_to_blocks.get(request_id)
        if blocks is None or page_idx >= len(blocks):
            return None
        return blocks[page_idx]


def _make_coordinator() -> HiSparseCoordinator:
    """Build the coordinator state used by publication and copy indexing."""
    coordinator = object.__new__(HiSparseCoordinator)
    coordinator.host_manager = _HostManager([_Block(100, b"h0"), _Block(101, b"h1")])
    coordinator.resident_managers = [_ResidentManager([_Block(200), _Block(201)])]
    coordinator.request_states = {}
    coordinator._pending_imports = {}
    coordinator.pending_spills = {}
    coordinator.spills_to_send = []
    coordinator.next_spill_id = 0
    coordinator.copies = {}
    coordinator._copy_by_block = {}
    coordinator._resident_requests = set()
    coordinator._sized_import = None
    coordinator._import_pages = {}
    return coordinator


@pytest.mark.parametrize(
    ("restore", "failed"),
    [(True, False), (False, False), (False, True)],
)
def test_finish_host_import_active_cancelled_and_failed(restore, failed):
    coordinator = _make_coordinator()
    request = SimpleNamespace(request_id="req")
    coordinator._pending_imports["req"] = 2 * _BLOCK_SIZE
    if not failed:
        coordinator.publish_when_ready(
            request,
            2 * _BLOCK_SIZE,
            retention_interval=None,
            replay_boundaries=(),
        )

    coordinator.finish_host_import("req", failed=failed, restore=restore)

    assert "req" not in coordinator._pending_imports
    if failed:
        assert coordinator.request_states == {}
        assert coordinator.host_manager.publish_calls == []
        assert coordinator.spills_to_send == []
        return

    state = coordinator.request_states["req"]
    assert state.valid_pages == {0, 1}
    assert state.ready_prefix_pages == 2
    assert state.publication is None
    assert state.copies_recorded_blocks == 2
    assert coordinator.host_manager.publish_calls == [("req", 0), ("req", 2 * _BLOCK_SIZE)]

    if restore:
        assert state.pending_pages == {1: 0}
        assert [plan.restore for plan in coordinator.spills_to_send] == [True]
        assert list(coordinator.copies) == [b"h0"]
    else:
        # The host prefix is published, but the cancelled import must not
        # queue a restore or index GPU copies for pages that were never filled.
        assert state.pending_pages == {}
        assert coordinator.spills_to_send == []
        assert coordinator.copies == {}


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


def test_update_connector_output_treats_absent_failed_recving_as_empty():
    scheduler = object.__new__(HiSparseConnectorScheduler)
    scheduler.requests = {}
    finish_calls: list[tuple[str, bool, bool]] = []
    scheduler.coordinator = SimpleNamespace(
        finish_host_import=lambda request_id, *, failed, restore: finish_calls.append((request_id, failed, restore))
    )

    output = KVConnectorOutput(finished_recving={"cancelled"})
    HiSparseConnectorScheduler.update_connector_output(scheduler, output)

    assert finish_calls == [("cancelled", False, False)]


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
