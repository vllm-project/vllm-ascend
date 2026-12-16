# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for the v0.34.0 HiSparse import backport."""

from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import pytest
import torch

pytest.importorskip("vllm.v1.hisparse.coordinator")
from vllm.v1.core.single_type_kv_cache_manager import HiSparseResidentManager  # noqa: E402

from vllm_ascend.hisparse import connector  # noqa: E402
from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker  # noqa: E402


def test_native_promotion_bypasses_backport(monkeypatch):
    monkeypatch.setattr(connector, "HiSparseCoordinator", NS())
    assert connector._needs_import_backport()
    connector.HiSparseCoordinator._promote_imported_pages = Mock()
    assert not connector._needs_import_backport()


@pytest.fixture
def coordinator():
    c = connector.HiSparseCoordinator(NS(kv_cache_groups=()), (), 0, num_reprefillable_tokens=0)
    c.gpu_pool = Mock(null_block=NS(is_null=True))
    c.gpu_pool.get_new_blocks.side_effect = lambda n: [NS(is_null=False, block_id=i) for i in range(n)]
    c.resident_managers = tuple(
        HiSparseResidentManager(
            NS(block_size=128, dcp_sharded=False),
            block_pool=c.gpu_pool,
            enable_caching=True,
            kv_cache_group_id=i,
            scheduler_block_size=128,
        )
        for i in range(2)
    )
    for manager in c.resident_managers:
        manager.req_to_blocks["r"] = [c.gpu_pool.null_block] * 6
    c.host_manager = NS(req_to_blocks={"r": [NS(is_null=False, block_hash=i) for i in range(6)]})
    c._plan_page_transfer = Mock()
    connector.bind_residency_batches(c)
    return c


@pytest.mark.parametrize(
    "tokens,free,expected",
    [(0, 10, []), (128, 10, [0]), (129, 10, [1, 0]), (512, 4, [3]), (512, 7, [3, 0]), (512, 10, [3, 0, 1, 2])],
)
def test_tail_first_within_budget(coordinator, tokens, free, expected):
    c = coordinator
    c.transition_watermark = 4
    c.gpu_pool.get_num_free_blocks.return_value = free
    state = c._get_request_state("r")
    state.synced_pages = 4
    connector._complete_host_import(c, "r", tokens)
    assert c._plan_page_transfer.call_args_list == [call("r", i, restore=True) for i in expected]
    assert state.ready_prefix_pages == tokens // 128
    assert state.stale_pages == set(expected[1:])
    count = 2 * len(expected[1:])
    assert c.gpu_pool.get_new_blocks.call_args_list == ([call(count)] if count else [])


def test_skip_pending_null_and_reused_pages(coordinator):
    c = coordinator
    state = c._get_request_state("r")
    state.pending_pages[0] = 99
    c.host_manager.req_to_blocks["r"][1].is_null = True
    state.pages_to_adopt = 3
    c.copies[2] = (NS(is_null=False, block_id=6), NS(is_null=False, block_id=7))
    c.gpu_pool.get_num_free_blocks.return_value = 4
    connector._complete_host_import(c, "r", 5 * 128)
    c.gpu_pool.touch.assert_called_once_with(list(c.copies[2]))
    assert c._plan_page_transfer.call_args_list == [call("r", 4, restore=True), call("r", 3, restore=True)]


def test_shared_prefix_reuse_and_release_order(coordinator):
    c = coordinator
    blocks = [NS(is_null=False, block_id=i) for i in range(12)]
    c.copies = {i: (blocks[2 * i], blocks[2 * i + 1]) for i in range(6)}
    state = c._get_request_state("r")
    state.valid_pages = {0, 1, 3, 4, 5}
    state.pending_pages[1] = 99
    c._owners[0] = {("other", 0)}
    hosts = c.host_manager.req_to_blocks["r"]
    c._adopt_copies("r", state, hosts)
    c._adopt_copies("r", state, hosts)
    c.gpu_pool.touch.assert_called_once_with(blocks)
    c._unpin_clean_pages("r", state)
    assert state.unpinned_pages == {0, 3}
    assert c._owners[0] == {("other", 0), ("r", 0)}
    c.free("r")
    assert c.gpu_pool.unpin_blocks.call_args_list == [
        call([blocks[6], blocks[7], blocks[0], blocks[1]], c._on_block_reused),
        call([blocks[10], blocks[8]], c._on_block_reused),
        call([blocks[11], blocks[9]], c._on_block_reused),
    ]
    assert c._owners[0] == {("other", 0)}
    assert "r" not in c.request_states


def test_batched_restore(monkeypatch):
    worker = AscendHiSparseConnectorWorker.__new__(AscendHiSparseConnectorWorker)
    worker._promote_imports = True
    worker.kernel_block_size = 2
    worker.shared_host_region = NS(base_tensor=NS(_hisparse_registration=object()))
    worker.is_host_writer = False
    worker.backend = Mock()
    worker.backend.host_to_device_dma.return_value = nullcontext()
    worker.cache_handles = [NS(runtime=NS(resident_source_index=i)) for i in (1, 0)]
    worker.host_caches = [torch.empty(6, 4, dtype=torch.uint8) for _ in range(2)]
    worker.resident_caches = [torch.empty(3, 2, 4, dtype=torch.uint8) for _ in range(2)]
    worker._dma_free_descriptors = []
    worker._pending_dma_descriptors = []
    worker._record_transfer_completion = Mock()
    stream, event = object(), Mock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: stream)
    monkeypatch.setattr(torch, "Event", lambda: event)
    transfers = [NS(host_block_id=1, resident_block_ids=(2, 0)), NS(host_block_id=2, resident_block_ids=(0, 1))]
    worker._restore_pages([])
    worker._restore_pages(transfers)
    worker.backend.host_to_device_dma.assert_called_with(worker.shared_host_region.base_tensor._hisparse_registration)
    src, dst, sizes = worker.backend.swap_blocks_batch.call_args.args
    h0, h1 = (t.data_ptr() for t in worker.host_caches)
    d0, d1 = (t.data_ptr() for t in worker.resident_caches)
    assert src.tolist() == [h0 + 8, h1 + 8, h0 + 16, h1 + 16]
    assert dst.tolist() == [d0, d1 + 16, d0 + 8, d1]
    assert sizes.tolist() == [8] * 4
    event.record.assert_called_once_with(stream)
    assert worker._pending_dma_descriptors[0][0] is event
    worker._record_transfer_completion.assert_called_once_with(transfers, stream=stream)
    with pytest.raises(RuntimeError, match="source is out of range"):
        worker._restore_pages([NS(host_block_id=3, resident_block_ids=(0, 0))])
    with pytest.raises(RuntimeError, match="destination is out of range"):
        worker._restore_pages([NS(host_block_id=0, resident_block_ids=(0, -1))])
    worker.backend.swap_blocks_batch.assert_called_once()
