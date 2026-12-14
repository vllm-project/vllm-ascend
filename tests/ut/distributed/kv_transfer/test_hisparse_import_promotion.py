# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for the v0.34.0 HiSparse import backport."""

from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import pytest
import torch

pytest.importorskip("vllm.v1.hisparse.coordinator")
from vllm_ascend.hisparse import connector  # noqa: E402
from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker  # noqa: E402


@pytest.mark.parametrize("native", [False, True])
def test_automatic_import_backport(monkeypatch, native):
    expected = not native
    coordinator = NS()
    if native:
        coordinator._promote_imported_pages = Mock()
    monkeypatch.setattr(connector, "HiSparseCoordinator", coordinator)
    monkeypatch.setattr(connector.CoreHiSparseConnector, "__init__", lambda *args: None)
    monkeypatch.setattr(connector.KVConnectorBase_V1, "__init__", lambda *args: None)
    monkeypatch.setattr(connector.CoreHiSparseConnector, "bind_kv_cache_manager", Mock())
    monkeypatch.setattr(connector, "AscendHiSparseConnectorWorker", lambda *_: NS())
    cache = NS(hisparse_host_num_blocks=4)
    scheduler = connector.HiSparseConnector(NS(), connector.KVConnectorRole.SCHEDULER, cache)
    original = Mock()
    coordinator.complete_host_import = original
    scheduler.connector_scheduler = NS(coordinator=coordinator)
    scheduler.bind_kv_cache_manager(Mock())
    assert (coordinator.complete_host_import is not original) is expected
    worker = connector.HiSparseConnector(NS(), connector.KVConnectorRole.WORKER, cache)
    assert worker.connector_worker._promote_imports is expected


@pytest.mark.parametrize(
    "tokens,free,expected",
    [(0, 10, []), (128, 10, [0]), (129, 10, [1, 0]), (512, 4, [3]), (512, 7, [3, 0]), (512, 10, [3, 0, 1, 2])],
)
def test_import_keeps_tail_first_and_respects_watermark(monkeypatch, tokens, free, expected):
    managers = [
        NS(
            block_size=128,
            req_to_blocks={"r": [None] * 4},
            get_resident_page=Mock(return_value=None),
            adopt_resident_page=Mock(return_value=True),
        )
        for _ in range(2)
    ]
    state = NS(pages_to_adopt=0, pending_pages=set(), synced_pages=4, stale_pages=set())
    coordinator = NS(
        resident_managers=managers,
        host_manager=NS(req_to_blocks={"r": [NS(is_null=False) for _ in range(4)]}),
        gpu_pool=NS(get_num_free_blocks=lambda: free, get_new_blocks=Mock(side_effect=range)),
        transition_watermark=4,
        _get_request_state=lambda _: state,
        _plan_page_transfer=Mock(),
        _publish_host_blocks_if_ready=Mock(),
    )
    instance = connector.HiSparseConnector.__new__(connector.HiSparseConnector)
    instance.connector_scheduler = NS(coordinator=coordinator)
    instance._promote_imports = True
    monkeypatch.setattr(connector.CoreHiSparseConnector, "bind_kv_cache_manager", Mock())
    instance.bind_kv_cache_manager(Mock())
    coordinator.complete_host_import("r", tokens)
    assert coordinator._plan_page_transfer.call_args_list == [call("r", i, restore=True) for i in expected]
    coordinator._publish_host_blocks_if_ready.assert_called_once_with("r")
    assert state.ready_prefix_pages == tokens // 128
    assert state.stale_pages == set(expected[1:])
    for manager in managers:
        assert manager.get_resident_page.call_count == len(expected[1:])
    if len(expected) > 1:
        coordinator.gpu_pool.get_new_blocks.assert_called_once_with(2 * (len(expected) - 1))
    else:
        coordinator.gpu_pool.get_new_blocks.assert_not_called()


def test_skip_pending_null_and_reused_pages():
    manager = NS(
        req_to_blocks={"r": [None] * 4},
        get_resident_page=lambda _, i: 42 if i == 2 else None,
        adopt_resident_page=Mock(return_value=True),
    )
    state = NS(pending_pages={0}, synced_pages=0)
    coordinator = NS(
        resident_managers=[manager],
        host_manager=NS(req_to_blocks={"r": [NS(is_null=i == 1) for i in range(4)]}),
        gpu_pool=NS(get_num_free_blocks=lambda: 4, get_new_blocks=range),
        transition_watermark=0,
        _get_request_state=lambda _: state,
    )
    assert connector._promote_imported_pages(coordinator, "r", 4) == [3]
    manager.adopt_resident_page.assert_called_once_with("r", 3, 0)


def test_batched_restore_addresses_and_completion(monkeypatch):
    worker = AscendHiSparseConnectorWorker.__new__(AscendHiSparseConnectorWorker)
    worker._promote_imports = True
    worker.kernel_block_size = 2
    worker.shared_host_region = NS(base_tensor=NS(_hisparse_registration=object()))
    worker.is_host_writer = False
    worker.backend = NS(host_to_device_dma=Mock(side_effect=lambda _: nullcontext()), swap_blocks_batch=Mock())
    worker.cache_handles = [NS(runtime=NS(resident_source_index=i)) for i in (1, 0)]
    worker.host_caches = [torch.empty(6, 4, dtype=torch.uint8) for _ in range(2)]
    worker.resident_caches = [torch.empty(3, 2, 4, dtype=torch.uint8) for _ in range(2)]
    desc = NS()
    for name in ("src", "dst", "sizes"):
        buf = torch.empty(4, dtype=torch.int64)
        setattr(desc, name, buf)
        setattr(desc, name + "_np", buf.numpy())
    worker._acquire_dma_descriptors = Mock(return_value=desc)
    worker._pending_dma_descriptors = []
    worker._record_transfer_completion = Mock()
    stream, event = object(), Mock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: stream)
    monkeypatch.setattr(torch, "Event", lambda: event)
    transfers = [NS(host_block_id=1, resident_block_ids=(2, 0)), NS(host_block_id=2, resident_block_ids=(0, 1))]
    worker._restore_pages([])
    worker._acquire_dma_descriptors.assert_not_called()
    worker._restore_pages(transfers)
    worker.backend.host_to_device_dma.assert_called_with(worker.shared_host_region.base_tensor._hisparse_registration)
    worker.backend.swap_blocks_batch.assert_called_once()
    src, dst, sizes = worker.backend.swap_blocks_batch.call_args.args
    h0, h1 = (t.data_ptr() for t in worker.host_caches)
    d0, d1 = (t.data_ptr() for t in worker.resident_caches)
    assert src.tolist() == [h0 + 8, h1 + 8, h0 + 16, h1 + 16]
    assert dst.tolist() == [d0, d1 + 16, d0 + 8, d1]
    assert sizes.tolist() == [8] * 4
    event.record.assert_called_once_with(stream)
    assert worker._pending_dma_descriptors == [(event, desc)]
    worker._record_transfer_completion.assert_called_once_with(transfers, stream=stream)
    with pytest.raises(RuntimeError, match="source is out of range"):
        worker._restore_pages([NS(host_block_id=3, resident_block_ids=(0, 0))])
    with pytest.raises(RuntimeError, match="destination is out of range"):
        worker._restore_pages([NS(host_block_id=0, resident_block_ids=(0, -1))])
    worker.backend.swap_blocks_batch.assert_called_once()


def _residency_fixture():
    null = NS(is_null=True)
    pool = NS(null_block=null, touch=Mock(), unpin_blocks=Mock())
    managers = [NS(block_pool=pool, req_to_blocks={"r": [null] * 6}, residency_changes={"r": {}}) for _ in range(2)]
    for manager in managers:
        manager.get_residency_row = lambda rid, m=manager: [
            m.residency_changes[rid].get(i, b) for i, b in enumerate(m.req_to_blocks[rid])
        ]
    blocks = [NS(is_null=False, block_id=i) for i in range(12)]
    state = NS(
        pinned_clean=set(),
        synced_pages=3,
        stale_pages=set(),
        valid_pages=set(range(6)),
        pending_pages={},
        unpinned_pages=set(),
        publication=None,
    )
    coordinator = NS(
        gpu_pool=pool,
        resident_managers=managers,
        copies={i: tuple(blocks[2 * i : 2 * i + 2]) for i in range(6)},
        request_states={"r": state},
        _owners={},
        _on_block_reused=Mock(),
        _resident_requests={"r"},
        _pending_imports={"r": 6},
        _import_pages={"r": 6},
        _set_import_reservation=Mock(),
    )
    connector.bind_residency_batches(coordinator)
    return coordinator, state, blocks


def test_batch_touches_only_new_slots_in_page_order():
    c, state, blocks = _residency_fixture()
    first, second = c.resident_managers
    first.req_to_blocks["r"][0] = blocks[0]
    second.req_to_blocks["r"][1] = blocks[3]
    second.residency_changes["r"][1] = c.gpu_pool.null_block
    second.req_to_blocks["r"].pop()
    hosts = [NS(is_null=False, block_hash=i) for i in range(6)]
    hosts[2].is_null = True
    hosts[3].block_hash = None
    del c.copies[4]
    c._adopt_copies("r", state, hosts)
    c._adopt_copies("r", state, hosts)
    c.gpu_pool.touch.assert_called_once_with([blocks[1], blocks[2], blocks[3], blocks[10]])
    assert first.residency_changes["r"] == {1: blocks[2], 5: blocks[10]}
    assert second.residency_changes["r"] == {0: blocks[1], 1: blocks[3]}
    assert state.pinned_clean == {0, 1, 5}
    assert state.stale_pages == {0, 1}


def test_batch_unpin_then_free_preserves_queue_and_other_owners():
    c, state, blocks = _residency_fixture()
    c._adopt_copies("r", state, [NS(is_null=False, block_hash=i) for i in range(6)])
    state.pending_pages[1] = 99
    state.valid_pages.remove(2)
    c._owners[0] = {("other", 0)}
    c._unpin_clean_pages("r", state)
    unpin = c.gpu_pool.unpin_blocks
    unpin.assert_called_once_with([blocks[6], blocks[7], blocks[0], blocks[1]], c._on_block_reused)
    assert state.pinned_clean == {1, 2, 4, 5}
    assert state.unpinned_pages == {0, 3}
    assert c._owners[0] == {("other", 0), ("r", 0)}
    c.free("r")
    assert unpin.call_args_list[1:] == [
        call([blocks[10], blocks[8]], c._on_block_reused),
        call([blocks[11], blocks[9]], c._on_block_reused),
    ]
    assert c._owners[0] == {("other", 0)}
    assert not c._owners[1] and not c._owners[6] and not c._owners[7]
    assert not c._resident_requests and not c.request_states and not c._pending_imports and not c._import_pages
    c._set_import_reservation.assert_called_once_with("r", 0)
    for manager in c.resident_managers:
        assert [b.is_null for b in manager.get_residency_row("r")] == [True, False, False, True, True, True]


def test_batch_unpin_keeps_incomplete_groups_pinned():
    c, state, _ = _residency_fixture()
    c._adopt_copies("r", state, [NS(is_null=False, block_hash=i) for i in range(2)])
    c.resident_managers[0].residency_changes["r"][0] = c.gpu_pool.null_block
    c.resident_managers[1].req_to_blocks["r"] = [c.gpu_pool.null_block] * 3
    c._unpin_clean_pages("r", state)
    c.gpu_pool.unpin_blocks.assert_not_called()
    assert state.pinned_clean == {0, 1}


def test_pending_publication_and_separate_pools_keep_core_behavior(monkeypatch):
    c, state, _ = _residency_fixture()
    state.publication = NS()
    free = Mock()
    monkeypatch.setattr(connector.HiSparseCoordinator, "free", free)
    c.free("r")
    free.assert_called_once_with(c, "r")
    assert c.request_states["r"] is state
    separate = NS(gpu_pool=c.gpu_pool, resident_managers=[NS(block_pool=NS())])
    connector.bind_residency_batches(separate)
    assert not hasattr(separate, "_adopt_copies")
    assert not hasattr(separate, "_unpin_clean_pages")
    assert not hasattr(separate, "free")
