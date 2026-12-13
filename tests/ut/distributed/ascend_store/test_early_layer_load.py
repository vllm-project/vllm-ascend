# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import threading
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerRecvingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerBatchReqMeta,
    LayerBlockRange,
    LayerLoadTask,
    LayerTransferTask,
    SharedBlockData,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import GvaDataPlane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker


@pytest.fixture
def worker():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker._early_load_layer_id = None
    worker._step_load_keys = {"leased"}
    worker.cacheable_group_ids = {0}
    worker._reused_layers_by_group = {0: {2}}
    worker.prefetch_layer_map = {}
    worker.use_kvpp = worker.layerwise_offload = worker.block_key_hybrid = False
    worker.use_layerwise_transfer = True
    worker.use_block_key_layerwise = False
    worker.pp_size = 1
    worker._enable_early_tail_save = False
    worker.num_layers = 3
    worker.current_layer = 1
    worker.next_layer_to_submit = 0
    worker.num_prefetch_layers = 0
    worker.layer_load_tasks = [[], [], []]
    worker.layer_load_finished_events = [threading.Event() for _ in range(3)]
    worker.kv_recv_thread = MagicMock(spec=KVCacheStoreLayerRecvingThread)
    worker.external_slot_release_waiter = None
    worker._groups_for_layerwise_transfer = lambda layer: [(0, 1)] if layer >= 1 else []

    def build_load(requests, layer, group, group_layer):
        if requests:
            worker.layer_load_tasks[layer].append(
                LayerTransferTask(
                    layer, [LayerBlockRange(requests[0], 0, 1)], group_id=group, layer_idx_in_group=group_layer
                )
            )

    worker._process_load_for_layer_batch = MagicMock(side_effect=build_load)
    worker.kv_recv_thread.build_shared_data.return_value = SharedBlockData(
        np.array([5]), np.array([200]), ["request"], [False]
    )
    return worker


def test_prepare_enqueues_snapshot_before_save_and_attention_does_not_enqueue_again(worker):
    plane = GvaDataPlane(worker)
    request = SimpleNamespace(req_id="request")
    calls = []
    plane._prepare_load_gvas = MagicMock(side_effect=lambda _: calls.append("lease"))
    scratch = worker.kv_recv_thread.build_shared_data.return_value
    scratch_ids, scratch_gvas = scratch.block_ids_arr, scratch.block_gvas_arr

    def enqueue(task):
        calls.append("enqueue")
        worker.layer_load_finished_events[task.layer_id].set()

    def allocate(_):
        calls.append("save")
        # Simulate a different group selection overwriting the builder scratch.
        scratch_ids[:] = 65
        scratch_gvas[:] = 620

    worker.kv_recv_thread.add_request.side_effect = enqueue
    plane._alloc_gvas_for_save = MagicMock(side_effect=allocate)
    with patch.object(torch, "npu", SimpleNamespace(Event=MagicMock())) as npu:
        plane.prepare_sessions([request])
        task = worker.kv_recv_thread.add_request.call_args.args[0]
        assert task.compute_boundary is npu.Event.return_value
        npu.Event.return_value.record.assert_called_once()
    shared = task.transfer_tasks[0].shared_block_data
    assert calls == ["lease", "enqueue", "save"]
    assert task.layer_id == 1
    assert task.transfer_tasks is worker.layer_load_tasks[1]
    assert shared.block_ids_arr.tolist() == [5] and shared.block_gvas_arr.tolist() == [200]
    worker.wait_for_layer_load()
    worker.kv_recv_thread.add_request.assert_called_once()
    assert worker._early_load_layer_id is None
    assert worker.next_layer_to_submit == 2
    assert not worker.layer_load_finished_events[1].is_set()


@pytest.mark.parametrize("skip_case", ["reuse", "no-lease", "no-rows", "kvpp", "hisparse"])
def test_unsafe_or_empty_first_layer_uses_normal_attention_path(worker, skip_case):
    if skip_case == "reuse":
        worker.prefetch_layer_map[1] = (0,)
    elif skip_case == "no-lease":
        worker._step_load_keys.clear()
    elif skip_case == "kvpp":
        worker.use_kvpp = True
    elif skip_case == "hisparse":
        worker.kv_cache_config = SimpleNamespace(hisparse_host_num_blocks=4)
    requests = [] if skip_case == "no-rows" else [SimpleNamespace(req_id="request")]
    worker._submit_first_layer_load(requests)
    worker.kv_recv_thread.add_request.assert_not_called()
    assert worker.layer_load_tasks == [[], [], []]


def test_early_failure_marks_failed_and_finish_drains_when_step_skips_attention(worker):
    request = SimpleNamespace(req_id="request", can_save=True)
    with patch.object(torch, "npu", SimpleNamespace(Event=MagicMock())):
        worker._submit_first_layer_load([request])
    task = worker.kv_recv_thread.add_request.call_args.args[0]

    # Exercise the real receive dispatch using the failed copy result.
    receiver = KVCacheStoreLayerRecvingThread.__new__(KVCacheStoreLayerRecvingThread)
    receiver._copy_gva_layers = MagicMock(return_value=False)
    receiver._mark_failed_requests = MagicMock()
    receiver.layer_load_finished_events = worker.layer_load_finished_events
    receiver.load_disabled = threading.Event()
    receiver.request_queue = Queue()
    receiver.request_queue.put(task)
    receiver._handle_request(receiver.request_queue.get())
    assert receiver.load_disabled.is_set()
    receiver._mark_failed_requests.assert_called_once_with([request])

    # Draining clears the early load marker and completion event idempotently.
    worker.finish_early_layer_load()
    worker.finish_early_layer_load()
    assert worker._early_load_layer_id is None and not worker.layer_load_finished_events[1].is_set()


def test_one_unbound_group_defers_every_first_layer_group(worker):
    build_shared = worker.kv_recv_thread.build_shared_data
    build_shared.side_effect = [build_shared.return_value, None]
    worker._groups_for_layerwise_transfer = lambda layer: [(0, 1), (1, 0)] if layer == 1 else []
    worker._submit_first_layer_load([SimpleNamespace(req_id="request")])
    assert build_shared.call_count == 2
    assert not worker.layer_load_tasks[1]
    assert worker._early_load_layer_id is None
    worker.kv_recv_thread.add_request.assert_not_called()


def test_clear_connector_metadata_drains_early_load_and_clears_on_error():
    store = AscendStoreConnector.__new__(AscendStoreConnector)
    store.use_layerwise = True
    store._connector_metadata = SimpleNamespace()
    store.connector_worker = SimpleNamespace(finish_early_layer_load=MagicMock(side_effect=RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        store.clear_connector_metadata()

    store.connector_worker.finish_early_layer_load.assert_called_once()
    assert store._connector_metadata is None


def test_build_shared_load_data_reuses_early_layer_snapshot(worker):
    request = SimpleNamespace(req_id="request")
    worker.num_kv_cache_groups = 1
    with patch.object(torch, "npu", SimpleNamespace(Event=MagicMock())):
        worker._submit_first_layer_load([request])
    worker._process_load_for_layer_batch([request], 2, 0, 2)

    worker._build_shared_load_data()

    worker.kv_recv_thread.build_shared_data.assert_called_once()
    early_task = worker.kv_recv_thread.add_request.call_args.args[0]
    early_shared = early_task.transfer_tasks[0].shared_block_data
    assert worker.layer_load_tasks[1][0].shared_block_data is early_shared
    assert worker.layer_load_tasks[2][0].shared_block_data is early_shared


def test_copy_gva_layers_synchronizes_compute_boundary():
    calls = []
    boundary = MagicMock()
    boundary.synchronize.side_effect = lambda: calls.append("sync")

    receiver = KVCacheStoreLayerRecvingThread.__new__(KVCacheStoreLayerRecvingThread)
    receiver.load_disabled = threading.Event()
    receiver.external_slot_release_waiter = None
    receiver.layer_load_finished_events = [threading.Event()]
    receiver.final_layer_id = 1
    receiver.group_builders = None
    receiver.layer_batch_builder = MagicMock()
    receiver.layer_batch_builder.build_addrs.return_value = LayerBatchReqMeta(
        req_ids=["request"],
        layer_id=0,
        is_last_chunks=[False],
        addr_array=np.array([100]),
        size_array=np.array([64]),
        gvas_array=np.array([200]),
    )

    def batch_copy(*_, **__):
        calls.append("copy")
        return 0

    receiver._batch_copy = MagicMock(side_effect=batch_copy)

    shared = SharedBlockData(np.array([5]), np.array([200]), ["request"], [False])
    task = LayerLoadTask(
        wait_for_save_layers=(),
        transfer_tasks=[LayerTransferTask(0, [], shared_block_data=shared)],
        layer_id=0,
        compute_boundary=boundary,
    )

    assert receiver._copy_gva_layers(task) is True
    assert calls == ["sync", "copy"]
